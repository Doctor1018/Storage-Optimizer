import os
import sys
import errno
import stat
import time
import json
from fuse import FUSE, FuseOSError, Operations
from core.chunker import Chunker
from storage.database import DatabaseManager

class SmartDedupFUSE(Operations):
    def __init__(self, mount_point, backend_store, db_path=None):
        self.mount_point = mount_point
        self.backend_store = backend_store
        self.chunk_store = os.path.join(backend_store, "chunks")
        os.makedirs(self.chunk_store, exist_ok=True)
        
        self.db = DatabaseManager(db_path=db_path)
        self.db.connect()
        self.db.init_db()
        
        self.chunker = Chunker()
        self.fd = 100
        self.open_files = {}

    def getattr(self, path, fh=None):
        uid = os.getuid() if hasattr(os, 'getuid') else 0
        gid = os.getgid() if hasattr(os, 'getgid') else 0
        now = time.time()
        
        if path == '/':
            return dict(st_mode=(stat.S_IFDIR | 0o755), st_nlink=2,
                        st_ctime=now, st_mtime=now, st_atime=now,
                        st_uid=uid, st_gid=gid)
                        
        cursor = self.db.conn.execute("SELECT size FROM files WHERE filename=?", (path,))
        row = cursor.fetchone()
        
        if row is None:
            raise FuseOSError(errno.ENOENT)
            
        file_size = row[0]
        return dict(st_mode=(stat.S_IFREG | 0o644), st_nlink=1,
                    st_size=file_size, st_ctime=now, st_mtime=now, st_atime=now,
                    st_uid=uid, st_gid=gid)

    def chmod(self, path, mode):
        return 0

    def chown(self, path, uid, gid):
        return 0

    def utimens(self, path, times=None):
        return 0

    def readdir(self, path, fh):
        dirents = ['.', '..']
        if path == '/':
            cursor = self.db.conn.execute("SELECT filename FROM files")
            for row in cursor.fetchall():
                # Remove leading slash if FUSE path has it
                fname = row[0]
                if fname.startswith('/'):
                    fname = fname[1:]
                dirents.append(fname)
        return dirents

    def create(self, path, mode, fi=None):
        # We need to insert a placeholder name and file_category
        name = os.path.basename(path)
        ext = os.path.splitext(path)[1]
        self.db.conn.execute(
            "INSERT INTO files (filename, name, extension, size, recipe_json, file_category) VALUES (?, ?, ?, ?, ?, ?)",
            (path, name, ext, 0, "[]", "Other")
        )
        self.db.conn.commit()
        self.fd += 1
        return self.fd

    def open(self, path, flags):
        self.fd += 1
        return self.fd

    def read(self, path, size, offset, fh):
        cursor = self.db.conn.execute("SELECT recipe_json FROM files WHERE filename=?", (path,))
        row = cursor.fetchone()
        if not row:
            raise FuseOSError(errno.ENOENT)
            
        recipe = json.loads(row[0])
        buffer = bytearray()
        
        for chunk_hash in recipe:
            chunk_path = os.path.join(self.chunk_store, chunk_hash)
            if os.path.exists(chunk_path):
                with open(chunk_path, 'rb') as f:
                    buffer.extend(f.read())
                    
        return bytes(buffer[offset:offset + size])

    def write(self, path, data, offset, fh):
        if path not in self.open_files:
            self.open_files[path] = bytearray()
            
        buf = self.open_files[path]
        if len(buf) < offset:
            buf.extend(b'\x00' * (offset - len(buf)))
            
        buf[offset:offset+len(data)] = data
        return len(data)

    def truncate(self, path, length, fh=None):
        pass

    def _find_best_parent(self, new_recipe, new_size):
        if new_size == 0 or not new_recipe:
            return None, 1.0
            
        cursor = self.db.conn.execute("SELECT id, recipe_json FROM files")
        all_files = cursor.fetchall()
        
        best_parent_id = None
        lowest_delta = 1.0
        
        new_set = set(new_recipe)
        
        for file_id, recipe_json_str in all_files:
            parent_recipe = json.loads(recipe_json_str)
            if not parent_recipe:
                continue
                
            parent_set = set(parent_recipe)
            new_chunks = new_set - parent_set
            
            delta = len(new_chunks) / len(new_set) if len(new_set) > 0 else 0
            
            if delta < lowest_delta:
                lowest_delta = delta
                best_parent_id = file_id
                
        return best_parent_id, lowest_delta

    def flush(self, path, fh):
        if path in self.open_files:
            data = bytes(self.open_files[path])
            chunks = list(self.chunker.process_buffer(data))
            recipe = []
            
            for chunk_hash, chunk_data in chunks:
                recipe.append(chunk_hash)
                chunk_path = os.path.join(self.chunk_store, chunk_hash)
                
                if not os.path.exists(chunk_path):
                    with open(chunk_path, 'wb') as f:
                        f.write(chunk_data)
                    self.db.conn.execute(
                        "INSERT OR IGNORE INTO chunks (hash_id, reference_count, physical_path) VALUES (?, ?, ?)",
                        (chunk_hash, 1, chunk_path)
                    )
                else:
                    self.db.conn.execute(
                        "UPDATE chunks SET reference_count = reference_count + 1 WHERE hash_id=?", 
                        (chunk_hash,)
                    )
                    
            recipe_json = json.dumps(recipe)
            file_size = len(data)
            
            # Find best parent based on CDC chunks mapping
            parent_id, delta = self._find_best_parent(recipe, file_size)
            
            # Update/Insert File
            cursor = self.db.conn.execute("SELECT id FROM files WHERE filename=?", (path,))
            row = cursor.fetchone()
            
            if row:
                file_id = row[0]
                self.db.conn.execute(
                    "UPDATE files SET size=?, recipe_json=? WHERE id=?",
                    (file_size, recipe_json, file_id)
                )
            else:
                name = os.path.basename(path)
                ext = os.path.splitext(path)[1]
                cursor = self.db.conn.execute(
                    "INSERT INTO files (filename, name, extension, size, recipe_json, file_category) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (path, name, ext, file_size, recipe_json, "Other")
                )
                file_id = cursor.lastrowid
                
            # Genealogy delta linkage (15% boundary)
            if parent_id and file_id and file_id != parent_id and delta < 0.15:
                print(f"[{path}] Linked to parent {parent_id}. Delta: {delta:.2%}")
                self.db.conn.execute(
                    "INSERT OR REPLACE INTO genealogy (parent_id, child_id, delta_percentage) VALUES (?, ?, ?)",
                    (parent_id, file_id, delta)
                )
            else:
                print(f"[{path}] Independent file. Delta: {delta:.2%}")

            self.db.conn.commit()
            del self.open_files[path]
            
        return 0

    def release(self, path, fh):
        return 0

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print('usage: %s <mountpoint> <backend_store>' % sys.argv[0])
        exit(1)

    mount_point = sys.argv[1]
    backend_store = sys.argv[2]
    
    print(f"Mounting FUSE on {mount_point}...")
    fuse = FUSE(SmartDedupFUSE(mount_point, backend_store), mount_point, foreground=True)
