import os
import shutil
import zipfile
import gzip
import json
import subprocess
from typing import Dict, Any
from core.profiler import compute_hash

class RollbackEngine:
    """
    Rollback Engine Subsystem (Phase 8).
    Retrieves execution logs from SQLite and executes inverse transaction operations
    on files to restore original bytes with 100% cryptographic validation.
    """

    @staticmethod
    def rollback_decision(decision_id: int, db_manager) -> bool:
        """
        Roll back a previously executed optimization decision by ID.
        Restores the file to its exact pre-execution state and updates the database.
        """
        # 1. Fetch decision details and rollback data
        cursor = db_manager.conn.execute("""
            SELECT id, filename, action, execution_status, rollback_data
            FROM decisions
            WHERE id = ?
        """, (decision_id,))
        row = cursor.fetchone()
        if not row:
            raise ValueError(f"Decision ID {decision_id} not found in database.")

        filepath = row['filename']
        action = row['action']
        status = row['execution_status']
        rollback_data_str = row['rollback_data']

        if status != 'success':
            raise ValueError(f"Cannot roll back a decision with status '{status}'. Must be 'success'.")

        if not rollback_data_str:
            raise ValueError(f"No rollback recovery vector exists for decision ID {decision_id}.")

        try:
            rollback_data = json.loads(rollback_data_str)
        except Exception as parse_err:
            raise ValueError(f"Failed to parse rollback recovery metadata: {str(parse_err)}")

        method = rollback_data.get("method")
        print(f"[Rollback] Starting rollback for decision {decision_id} ({action}) via method: {method}")

        # Store backup copy/state internally before operations to perform auto-rollback on rollback crash
        backup_path = filepath + ".rollback_backup"
        if os.path.exists(filepath):
            if os.path.isdir(filepath):
                shutil.copytree(filepath, backup_path)
            else:
                shutil.copy2(filepath, backup_path)

        try:
            success = False
            if method == 'ntfs_compact':
                success = RollbackEngine._rollback_ntfs_compact(rollback_data)
            elif method == 'gzip_stub':
                success = RollbackEngine._rollback_gzip_stub(rollback_data)
            elif method == 'archive_to_cold':
                success = RollbackEngine._rollback_archive(rollback_data)
            elif method == 'transcode':
                success = RollbackEngine._rollback_transcode(rollback_data)
            elif method == 'hardlink':
                success = RollbackEngine._rollback_hardlink(rollback_data)
            elif method == 'skip':
                print(f"[Rollback] Skip operation has nothing to roll back.")
                success = True
            else:
                raise ValueError(f"Unsupported rollback method: {method}")

            if success:
                # Update SQLite transaction state
                db_manager.update_decision_execution_status(decision_id, 'rolled_back')
                db_manager.reset_decision_to_pending(decision_id)
                
                # Clean up backup
                if os.path.exists(backup_path):
                    if os.path.isdir(backup_path):
                        shutil.rmtree(backup_path)
                    else:
                        os.remove(backup_path)
                print(f"[Rollback] Decision {decision_id} successfully rolled back.")
                return True
            else:
                raise RuntimeError("Recovery procedure failed to complete successfully.")

        except Exception as e:
            print(f"[Rollback] [CRITICAL] Exception during rollback process: {str(e)}")
            print(f"[Rollback] Reverting filesystem back to post-execution state...")
            try:
                if os.path.exists(backup_path):
                    if os.path.exists(filepath):
                        if os.path.isdir(filepath):
                            shutil.rmtree(filepath)
                        else:
                            os.remove(filepath)
                    shutil.move(backup_path, filepath)
                    print(f"[Rollback] Post-execution state restored successfully.")
            except Exception as rollback_err:
                print(f"[Rollback] [FATAL] Recovery rollback failed: {str(rollback_err)}")
            raise e

    @staticmethod
    def _rollback_ntfs_compact(data: Dict[str, Any]) -> bool:
        """Decompress files compressed transparently using NTFS compact tool."""
        filepath = data["path"]
        pre_hash = data["pre_hash"]
        
        print(f"[Rollback] Decompressing NTFS compressed file: {filepath}")
        res = subprocess.run(["compact", "/u", filepath], capture_output=True, text=True)
        
        # Verify decompression succeeded
        if res.returncode == 0:
            post_hash = compute_hash(filepath)
            if post_hash != pre_hash:
                raise ValueError("Decompressed file hash mismatch (contents corrupted)!")
            return True
        return False

    @staticmethod
    def _rollback_gzip_stub(data: Dict[str, Any]) -> bool:
        """Decompress files from custom gzip stash and replace pointer stubs."""
        filepath = data["path"]
        gz_path = data["compressed_path"]
        pre_hash = data["pre_hash"]
        
        if not os.path.exists(gz_path):
            raise FileNotFoundError(f"Gzip archive missing from storage stash: {gz_path}")
            
        print(f"[Rollback] Restoring file from gzip stash: {gz_path} -> {filepath}")
        
        # Decompress gzip payload into a temporary file
        temp_out = filepath + ".decompressed"
        with gzip.open(gz_path, 'rb') as f_in:
            with open(temp_out, 'wb') as f_out:
                shutil.copyfileobj(f_in, f_out)
                
        # Validate hash before replacing stub
        post_hash = compute_hash(temp_out)
        if post_hash != pre_hash:
            if os.path.exists(temp_out):
                os.remove(temp_out)
            raise ValueError("Restored gzip payload hash mismatch! Aborted restoration.")
            
        # Swap temp file in place of the JSON stub
        if os.path.exists(filepath):
            os.remove(filepath)
        shutil.move(temp_out, filepath)
        
        # Clean up gz archive
        os.remove(gz_path)
        
        # Check if the folder is empty and clean it up
        gz_dir = os.path.dirname(gz_path)
        if os.path.exists(gz_dir) and not os.listdir(gz_dir):
            os.rmdir(gz_dir)
            
        return True

    @staticmethod
    def _rollback_archive(data: Dict[str, Any]) -> bool:
        """Unpack cold ZIP archive containers and replace pointer stubs."""
        filepath = data["path"]
        zip_path = data["zip_path"]
        pre_hash = data["pre_hash"]
        
        if not os.path.exists(zip_path):
            raise FileNotFoundError(f"Cold ZIP archive missing from storage stash: {zip_path}")
            
        print(f"[Rollback] Restoring file from cold archive ZIP: {zip_path} -> {filepath}")
        
        temp_dir = filepath + ".unpack_temp"
        os.makedirs(temp_dir, exist_ok=True)
        
        with zipfile.ZipFile(zip_path, 'r') as zipf:
            zipf.extractall(temp_dir)
            
        # The file will be unpacked inside the temp_dir with its original basename
        filename = os.path.basename(filepath)
        unpacked_file = os.path.join(temp_dir, filename)
        
        if not os.path.exists(unpacked_file):
            shutil.rmtree(temp_dir)
            raise FileNotFoundError("Unpacked file not found inside extraction folder.")
            
        # Cryptographic check
        post_hash = compute_hash(unpacked_file)
        if post_hash != pre_hash:
            shutil.rmtree(temp_dir)
            raise ValueError("Restored cold archive file hash mismatch! Aborted.")
            
        # Replace stub
        if os.path.exists(filepath):
            os.remove(filepath)
        shutil.move(unpacked_file, filepath)
        shutil.rmtree(temp_dir)
        
        # Clean up ZIP container
        os.remove(zip_path)
        
        # Clean up archive directory if empty
        archive_dir = os.path.dirname(zip_path)
        if os.path.exists(archive_dir) and not os.listdir(archive_dir):
            os.rmdir(archive_dir)
            
        return True

    @staticmethod
    def _rollback_transcode(data: Dict[str, Any]) -> bool:
        """Restore original raw high-res video from cold ZIP backup stashes."""
        filepath = data["path"]
        stash_path = data["stash_path"]
        pre_hash = data["pre_hash"]
        
        if not os.path.exists(stash_path):
            raise FileNotFoundError(f"Original video backup ZIP missing from stash: {stash_path}")
            
        print(f"[Rollback] Restoring original video from stash ZIP: {stash_path} -> {filepath}")
        
        temp_dir = filepath + ".unpack_temp"
        os.makedirs(temp_dir, exist_ok=True)
        
        with zipfile.ZipFile(stash_path, 'r') as zipf:
            zipf.extractall(temp_dir)
            
        filename = os.path.basename(filepath)
        unpacked_file = os.path.join(temp_dir, filename)
        
        if not os.path.exists(unpacked_file):
            shutil.rmtree(temp_dir)
            raise FileNotFoundError("Unpacked original video file not found in extraction folder.")
            
        # Hash checks
        post_hash = compute_hash(unpacked_file)
        if post_hash != pre_hash:
            shutil.rmtree(temp_dir)
            raise ValueError("Restored original video hash mismatch! Aborted.")
            
        # Replace transcoded version with original video
        if os.path.exists(filepath):
            os.remove(filepath)
        shutil.move(unpacked_file, filepath)
        shutil.rmtree(temp_dir)
        
        # Clean up ZIP
        os.remove(stash_path)
        
        # Clean up directory if empty
        archive_dir = os.path.dirname(stash_path)
        if os.path.exists(archive_dir) and not os.listdir(archive_dir):
            os.rmdir(archive_dir)
            
        return True

    @staticmethod
    def _rollback_hardlink(data: Dict[str, Any]) -> bool:
        """Break duplicate link connections and copy original bytes back."""
        filepath = data["path"]
        anchor_path = data["anchor_path"]
        pre_hash = data["pre_hash"]
        
        if not os.path.exists(anchor_path):
            raise FileNotFoundError(f"Duplicate anchor file is missing: {anchor_path}. Cannot restore linked copy safely.")
            
        print(f"[Rollback] Breaking hardlink and restoring independent copy: {anchor_path} -> {filepath}")
        
        # Delete the hardlink/symlink
        if os.path.exists(filepath):
            os.remove(filepath)
            
        # Copy original bytes back to break linkage
        shutil.copy2(anchor_path, filepath)
        
        # Verify hash matches
        post_hash = compute_hash(filepath)
        if post_hash != pre_hash:
            os.remove(filepath)
            raise ValueError("Restored duplicate file hash mismatch! Contents corrupted.")
            
        return True
