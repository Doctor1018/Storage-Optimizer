"""
Verify Phase 1 ML: Dataset Builder.

Builds the complete 3-tier hybrid training dataset from benchmark results
and displays distribution statistics.
"""

from core.scanner import scan_directory
from core.profiler import enrich_profile
from core.compression_benchmarker import benchmark_file, check_dependencies
from ml.dataset_builder import (
    build_full_dataset, export_dataset_csv, summarize_dataset,
)
from ml.synthetic_generator import calculate_target_counts

# ── Check dependencies ──
print("=" * 80)
print("PHASE 1 ML: DATASET BUILDER VERIFICATION")
print("=" * 80)

deps = check_dependencies()
if not all(deps.values()):
    missing = [k for k, v in deps.items() if not v]
    print(f"[ERROR] Missing: {', '.join(missing)}. pip install lz4 zstandard")
    exit(1)

# ── Scan, profile, and benchmark ──
print("\nStep 1: Scanning and profiling test_data/...")
profiles = [enrich_profile(p) for p in scan_directory("test_data")]
print(f"  Found {len(profiles)} files")

print("\nStep 2: Benchmarking files...")
all_benchmarks = []
for p in profiles:
    results = benchmark_file(p)
    all_benchmarks.extend(results)
print(f"  Generated {len(all_benchmarks)} benchmark results")

# ── Build dataset ──
print("\nStep 3: Building 3-tier hybrid dataset...")
dataset = build_full_dataset(all_benchmarks, profiles)
summary = summarize_dataset(dataset)

# ── Display results ──
print(f"\n{'=' * 80}")
print("DATASET SUMMARY")
print(f"{'=' * 80}")
print(f"Total rows:      {summary['total_rows']}")
print(f"\nBy data source:")
for src, count in summary['by_data_source'].items():
    pct = count / summary['total_rows'] * 100 if summary['total_rows'] > 0 else 0
    print(f"  {src:12s}: {count:4d} ({pct:.1f}%)")

print(f"\nBy strategy label:")
for strat, count in sorted(summary['by_strategy'].items()):
    print(f"  {strat:24s}: {count}")

print(f"\nBy file type:")
for ft, count in sorted(summary['by_file_type'].items()):
    print(f"  {ft:12s}: {count}")

print(f"\nRatio check (target: 60/25/15):")
print(f"  Real:      {summary['ratios']['real_pct']}%")
print(f"  Synthetic: {summary['ratios']['synthetic_pct']}%")
print(f"  Augmented: {summary['ratios']['augmented_pct']}%")

# ── Export CSV ──
csv_path = "training_dataset_verify.csv"
export_dataset_csv(dataset, csv_path)
print(f"\nExported to: {csv_path}")

# ── Show sample rows ──
print(f"\n{'=' * 80}")
print("SAMPLE ROWS (first 10)")
print(f"{'=' * 80}")
print(f"{'Type':10s} | {'Size':>10s} | {'Entropy':>8s} | {'Access':5s} | {'Delta':>6s} | {'Strategy':24s} | {'Score':>8s} | {'Source':10s}")
print("-" * 100)
for row in dataset[:10]:
    print(
        f"{row.file_type:10s} | {row.size_bytes:>10,} | "
        f"{row.entropy_score:>8.4f} | {row.access_frequency:5s} | "
        f"{row.compressibility_delta:>6.3f} | {row.best_strategy:24s} | "
        f"{row.best_score:>8.2f} | {row.data_source:10s}"
    )

print(f"\n[OK] Dataset verification complete.")
