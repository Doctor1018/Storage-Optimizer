"""Verify Phase 2 feature extraction results."""
from core.feature_engineer import build_duplicate_map, extract_all_features, summarize_signals
from core.scanner import scan_directory
from core.profiler import enrich_profile

print("Scanning and profiling...")
profiles = [enrich_profile(p) for p in scan_directory("Experiment_File _System")]
print(f"Profiled {len(profiles)} files")

print("Extracting features...")
dup_map = build_duplicate_map(profiles)
features = extract_all_features(profiles, dup_map)
sig = summarize_signals(features)

print(f"\n{'='*70}")
print("PHASE 2 FEATURE EXTRACTION VERIFICATION")
print(f"{'='*70}")
print(f"Total features:       {len(features)}")
print(f"Compressible files:   {sig['compressible_files']}")
print(f"Duplicate files:      {sig['duplicates']}")
print(f"Videos w/ redundancy: {sig['videos_with_redundancy']}")
print(f"Size distribution:    {dict(sig['by_size_category'])}")
print(f"Compress distribution:{dict(sig['by_compressibility'])}")

print(f"\n{'='*70}")
print(f"{'File':35s} | Feature Signal Summary")
print(f"{'-'*35}-+-{'-'*50}")
for fv in sorted(features, key=lambda x: -x.size_bytes)[:20]:
    print(f"{fv.name:35s} | {fv.signal_summary} | delta={fv.delta_percentage:.2%} | sem={fv.semantic_distance}")

print(f"\n[OK] Phase 2 verification complete.")
