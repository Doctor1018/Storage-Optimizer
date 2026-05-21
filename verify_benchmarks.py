"""
Verify Phase 1 ML: Compression Benchmarker.

Benchmarks all files in test_data/ with multi-point sampling and
displays results per file per strategy.
"""

from core.scanner import scan_directory
from core.profiler import enrich_profile
from core.compression_benchmarker import benchmark_file, check_dependencies
import config

# ── Check dependencies ──
print("=" * 80)
print("PHASE 1 ML: COMPRESSION BENCHMARK VERIFICATION")
print("=" * 80)

deps = check_dependencies()
print(f"LZ4 available:       {deps['lz4']}")
print(f"Zstandard available: {deps['zstandard']}")

if not all(deps.values()):
    missing = [k for k, v in deps.items() if not v]
    print(f"\n[ERROR] Missing libraries: {', '.join(missing)}")
    print("Install with: pip install lz4 zstandard")
    exit(1)

# ── Scan and profile ──
print("\nScanning and profiling Experiment_File _System...")
profiles = [enrich_profile(p) for p in scan_directory("Experiment_File _System")]
print(f"Found {len(profiles)} files")

# ── Benchmark each file ──
print(f"\n{'File':30s} | {'Strategy':10s} | {'Original':>10s} | {'Compressed':>10s} | {'Ratio':>7s} | {'Comp ms':>8s} | {'Decomp ms':>9s} | {'Saved':>10s}")
print("-" * 120)

total_results = 0
for profile in profiles:
    results = benchmark_file(profile)
    if not results:
        print(f"{profile.name:30s} | {'SKIP':10s} | {'< 1KB or error':>10s} |")
        continue

    for r in results:
        total_results += 1
        ratio_str = f"{r.compression_ratio:.4f}"
        saved_str = f"{r.space_saved_bytes:,}" if r.space_saved_bytes > 0 else "0"
        print(
            f"{profile.name:30s} | {r.strategy:10s} | "
            f"{r.original_size:>10,} | {r.compressed_size:>10,} | "
            f"{ratio_str:>7s} | {r.compression_time_ms:>8.2f} | "
            f"{r.decompression_time_ms:>9.2f} | {saved_str:>10s}"
        )

print(f"\n{'=' * 80}")
print(f"Total files: {len(profiles)}, Total benchmark results: {total_results}")
print(f"Strategies tested per file: {list(config.BENCHMARK_STRATEGIES.keys())}")

# ── Sampling info ──
print(f"\nSampling: Multi-point (3 chunks × {config.BENCHMARK_CHUNK_SIZE // 1024}KB)")
print(f"Already-compressed threshold: entropy > {config.ALREADY_COMPRESSED_ENTROPY}")
print(f"\n[OK] Benchmark verification complete.")
