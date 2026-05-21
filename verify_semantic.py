import os
import sys
from core.ai_worker import compute_semantic_duplicates
from storage.database import DatabaseManager

def main():
    project_dir = os.path.dirname(os.path.abspath(__file__))
    faiss_path = os.path.join(project_dir, "semantic_index.faiss")
    db_path = os.path.join(project_dir, "storage_profiles.db")
    
    print(f"Loading FAISS index from {faiss_path}")
    duplicates = compute_semantic_duplicates(faiss_path, threshold=0.6)
    print(f"Found {len(duplicates)} semantic duplicate pairs:")
    
    with DatabaseManager(db_path) as db:
        for id1, id2, dist in duplicates:
            cursor1 = db.conn.execute("SELECT filename FROM files WHERE id = ?", (id1,))
            row1 = cursor1.fetchone()
            cursor2 = db.conn.execute("SELECT filename FROM files WHERE id = ?", (id2,))
            row2 = cursor2.fetchone()
            
            if row1 is None or row2 is None:
                continue
                
            name1 = row1[0]
            name2 = row2[0]
            print(f"  * {os.path.basename(name1)} <-> {os.path.basename(name2)} (L2 Distance: {dist:.4f})")

if __name__ == "__main__":
    main()
