import os
import sys
# Set environment variables to bypass TensorFlow import errors on Windows
os.environ["USE_TF"] = "0"

# Add parent folder (workspace root) to path before importing storage
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from storage.database import DatabaseManager

class SemanticWorker:
    def __init__(self, db_path=None, faiss_path=None):
        project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        if db_path is None:
            db_path = os.path.join(project_dir, "storage_profiles.db")
        if faiss_path is None:
            faiss_path = os.path.join(project_dir, "semantic_index.faiss")
            
        self.db_path = db_path
        self.faiss_path = faiss_path
        
        print("Loading AI Model (all-MiniLM-L6-v2)...")
        self.text_model = SentenceTransformer('all-MiniLM-L6-v2') 
        self.vector_dimension = 384
        
        # Load or initialize FAISS index
        if os.path.exists(self.faiss_path):
            print(f"Loading existing FAISS index from {self.faiss_path}")
            self.index = faiss.read_index(self.faiss_path)
            if not isinstance(self.index, faiss.IndexIDMap):
                 base_index = faiss.IndexFlatL2(self.vector_dimension)
                 self.index = faiss.IndexIDMap(base_index)
        else:
            print("Initializing new FAISS IndexFlatL2 with IndexIDMap")
            base_index = faiss.IndexFlatL2(self.vector_dimension)
            self.index = faiss.IndexIDMap(base_index)
            faiss.write_index(self.index, self.faiss_path)
            
        self._running = True

    def _extract_text_fallback(self, file_path):
        """Extract first 4096 bytes of text from file for semantic analysis."""
        try:
            if os.path.exists(file_path) and os.path.isfile(file_path):
                file_size = os.path.getsize(file_path)
                if file_size == 0:
                    return ""
                with open(file_path, 'rb') as f:
                    data = f.read(4096)
                text = data.decode('utf-8', errors='ignore')
                return text[:4096]
        except Exception as e:
            print(f"Failed to extract text for {file_path}: {e}")
        return ""

    def process_file(self, db, file_id, filename):
        print(f"[AI Worker] Processing {filename} (ID: {file_id})...")
        ext = os.path.splitext(filename)[1].lower()
        
        # Avoid processing large archives or media directly
        if ext in ['.zip', '.tar', '.gz', '.mp4', '.mp3', '.flac', '.png', '.jpg', '.jpeg']:
            db.conn.execute("UPDATE files SET is_processed_by_ai = 1 WHERE id = ?", (file_id,))
            db.conn.commit()
            print(f"[AI Worker] Skipped media/archive: {filename}")
            return
            
        text_content = self._extract_text_fallback(filename)
        if not text_content.strip():
            db.conn.execute("UPDATE files SET is_processed_by_ai = 1 WHERE id = ?", (file_id,))
            db.conn.commit()
            print(f"[AI Worker] No readable text content: {filename}")
            return
            
        # Generate embedding
        embedding = self.text_model.encode(text_content)
        vector = np.array([embedding]).astype('float32')
        
        # Add to FAISS index mapped to the file's primary key ID
        self.index.add_with_ids(vector, np.array([file_id]))
        faiss.write_index(self.index, self.faiss_path)
        
        # Mark as processed in DB
        db.conn.execute("UPDATE files SET is_processed_by_ai = 1 WHERE id = ?", (file_id,))
        db.conn.commit()
        print(f"[AI Worker] Added semantic vector for {filename}")

    def process_unprocessed(self):
        """Processes all unprocessed files in a single pass."""
        with DatabaseManager(self.db_path) as db:
            cursor = db.conn.execute("SELECT id, filename FROM files WHERE is_processed_by_ai = 0")
            unprocessed = cursor.fetchall()
            
            if not unprocessed:
                print("[AI Worker] No unprocessed files found.")
                return
                
            print(f"[AI Worker] Found {len(unprocessed)} unprocessed files.")
            for file_id, filename in unprocessed:
                self.process_file(db, file_id, filename)
                
            print("[AI Worker] Unprocessed files batch complete.")

    def run(self):
        print("[AI Worker] Started listening for new files...")
        with DatabaseManager(self.db_path) as db:
            while self._running:
                cursor = db.conn.execute("SELECT id, filename FROM files WHERE is_processed_by_ai = 0")
                new_files = cursor.fetchall()
                
                for f_id, f_name in new_files:
                    self.process_file(db, f_id, f_name)
                    
                time.sleep(5)  # Poll database every 5 seconds

def compute_semantic_duplicates(faiss_path: str, threshold: float = 0.5):
    """
    Reconstructs all vectors from the FAISS index and computes pairwise L2 distances.
    Returns a list of tuples (file_id_1, file_id_2, distance) where distance <= threshold.
    """
    if not os.path.exists(faiss_path):
        return []
        
    index = faiss.read_index(faiss_path)
    ntotal = index.ntotal
    if ntotal < 2:
        return []
        
    # Reconstruct vectors and IDs
    ids = faiss.vector_to_array(index.id_map).tolist()
    vectors = index.index.reconstruct_n(0, ntotal)
    
    # Pairwise L2 distances
    dists = np.linalg.norm(vectors[:, None, :] - vectors[None, :, :], axis=-1)
    
    duplicates = []
    for i in range(ntotal):
        for j in range(i + 1, ntotal):
            if dists[i, j] <= threshold:
                duplicates.append((ids[i], ids[j], float(dists[i, j])))
                
    return duplicates

if __name__ == "__main__":
    worker = SemanticWorker()
    if len(sys.argv) > 1 and sys.argv[1] == "--once":
        worker.process_unprocessed()
    else:
        try:
            worker.run()
        except KeyboardInterrupt:
            print("Shutting down AI worker...")
