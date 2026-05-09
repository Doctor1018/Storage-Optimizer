"""Quick verification script to check database contents after a scan."""
import sqlite3
import os

db_path = os.path.join(os.path.dirname(__file__), "storage_profiles.db")
conn = sqlite3.connect(db_path)
conn.row_factory = sqlite3.Row

rows = conn.execute(
    "SELECT name, extension, size, access_tier, entropy_score, blake3_hash, "
    "file_category, already_compressed FROM file_profiles ORDER BY name"
).fetchall()

print("=" * 90)
print("DATABASE VERIFICATION")
print("=" * 90)
print(f"{'Name':25s} | {'Ext':6s} | {'Size':>10s} | {'Tier':4s} | {'Entropy':>8s} | {'Category':8s} | Compressed")
print("-" * 90)

for r in rows:
    print(
        f"{r['name']:25s} | {r['extension']:6s} | {r['size']:>10d} | "
        f"{r['access_tier']:4s} | {r['entropy_score']:>8.4f} | "
        f"{r['file_category']:8s} | {r['already_compressed']}"
    )

print(f"\nTotal profiles: {len(rows)}")

# Check duplicates
dups = conn.execute(
    "SELECT blake3_hash, COUNT(*) as cnt FROM file_profiles "
    "WHERE blake3_hash IS NOT NULL AND blake3_hash != '' "
    "GROUP BY blake3_hash HAVING cnt > 1"
).fetchall()

print(f"Duplicate groups: {len(dups)}")
for d in dups:
    print(f"  Hash {d['blake3_hash'][:16]}... = {d['cnt']} copies")
    copies = conn.execute(
        "SELECT name, path FROM file_profiles WHERE blake3_hash = ?",
        (d['blake3_hash'],)
    ).fetchall()
    for c in copies:
        print(f"    -> {c['name']}")

# Summary stats
stats = conn.execute(
    "SELECT file_category, COUNT(*) as cnt, SUM(size) as total "
    "FROM file_profiles GROUP BY file_category"
).fetchall()
print(f"\nCategory breakdown:")
for s in stats:
    print(f"  {s['file_category']:10s}: {s['cnt']} files, {s['total']} bytes")

conn.close()
print("\n[OK] Database verification complete.")
