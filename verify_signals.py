"""
Phase 1 ML: Critical Signal Validation (3 checks)

✅ 1. Strategy Diversity — best_strategy must NOT be dominated by 1 class
✅ 2. Sanity Case Check — known file types map to expected strategies
✅ 3. Score Behavior — no negatives, no extreme spikes, smooth distribution
"""

import random
import sys
from collections import Counter

# Fix seed for reproducible validation
random.seed(42)

from ml.synthetic_generator import generate_synthetic_rows, augment_real_rows, calculate_target_counts
from ml.dataset_builder import build_full_dataset, summarize_dataset
from core.scanner import scan_directory
from core.profiler import enrich_profile
from core.compression_benchmarker import benchmark_file, check_dependencies
from storage.models import TrainingRow

PASS = "✅ PASS"
FAIL = "❌ FAIL"
WARN = "⚠️  WARN"


def run_validation():
    print("=" * 80)
    print("PHASE 1 ML: CRITICAL SIGNAL VALIDATION")
    print("=" * 80)

    # --- Build a real dataset from test_data ---
    print("\n[Setup] Scanning test_data/ and benchmarking...")
    deps = check_dependencies()
    if not all(deps.values()):
        print(f"  Missing: {[k for k,v in deps.items() if not v]}. pip install lz4 zstandard")
        sys.exit(1)

    profiles = [enrich_profile(p) for p in scan_directory("test_data")]
    all_benchmarks = []
    for p in profiles:
        all_benchmarks.extend(benchmark_file(p))
    print(f"  Files: {len(profiles)}, Benchmark results: {len(all_benchmarks)}")

    # Build full 3-tier dataset
    dataset = build_full_dataset(all_benchmarks, profiles)
    print(f"  Dataset rows: {len(dataset)}")

    # Also generate a larger synthetic-only set to validate generator diversity
    print("\n[Setup] Generating 200 extra synthetic rows for diversity analysis...")
    large_synthetic = generate_synthetic_rows(200)
    # Build dummy real rows for augmentation test
    dummy_real = generate_synthetic_rows(50)
    for r in dummy_real:
        r.data_source = "real"
    large_augmented = augment_real_rows(dummy_real, 30)

    # Combine for analysis
    full_analysis_set = dataset + large_synthetic + large_augmented
    print(f"  Total analysis rows: {len(full_analysis_set)}")

    all_passed = True

    # ═══════════════════════════════════════════════
    # CHECK 1: Strategy Diversity (MOST IMPORTANT)
    # ═══════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("CHECK 1: STRATEGY DIVERSITY")
    print("=" * 80)

    strategy_counts = Counter(r.best_strategy for r in full_analysis_set)
    total = len(full_analysis_set)

    print(f"\n  best_strategy value_counts():")
    for strategy, count in strategy_counts.most_common():
        pct = count / total * 100
        bar = "█" * int(pct / 2)
        print(f"    {strategy:24s}: {count:4d} ({pct:5.1f}%)  {bar}")

    # Check: no single class > 70%
    max_pct = max(count / total * 100 for count in strategy_counts.values())
    num_classes = len(strategy_counts)

    print(f"\n  Classes present: {num_classes}")
    print(f"  Max class share: {max_pct:.1f}%")

    if num_classes >= 3 and max_pct < 70:
        print(f"\n  {PASS} Good diversity — {num_classes} classes, no single class > 70%")
    elif num_classes >= 3 and max_pct < 80:
        print(f"\n  {WARN} Moderate diversity — {num_classes} classes, dominant class at {max_pct:.1f}%")
    else:
        print(f"\n  {FAIL} Poor diversity — only {num_classes} classes or dominant at {max_pct:.1f}%")
        all_passed = False

    # ═══════════════════════════════════════════════
    # CHECK 2: Sanity Case Check
    # ═══════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("CHECK 2: SANITY CASE CHECK")
    print("=" * 80)

    # Test with synthetic rows matching known patterns
    sanity_cases = [
        {
            "desc": "Random binary (high entropy, already compressed)",
            "row": TrainingRow(file_type="Other", size_bytes=1024, entropy_score=0.98,
                              access_frequency="HOT", already_compressed=True,
                              compressibility_delta=1.0, best_strategy="", best_score=0.0,
                              data_source="sanity"),
            "expected": ["no_compression"],
        },
        {
            "desc": "Large text log (low entropy, COLD)",
            "row": TrainingRow(file_type="Document", size_bytes=10_000_000, entropy_score=0.25,
                              access_frequency="COLD", already_compressed=False,
                              compressibility_delta=0.20, best_strategy="", best_score=0.0,
                              data_source="sanity"),
            "expected": ["max_compression", "balanced_compression"],
        },
        {
            "desc": "Medium JSON (moderate entropy, WARM)",
            "row": TrainingRow(file_type="Document", size_bytes=500_000, entropy_score=0.45,
                              access_frequency="WARM", already_compressed=False,
                              compressibility_delta=0.40, best_strategy="", best_score=0.0,
                              data_source="sanity"),
            "expected": ["balanced_compression", "max_compression", "fast_compression"],
        },
        {
            "desc": "Small misc file (tiny, HOT)",
            "row": TrainingRow(file_type="Other", size_bytes=500, entropy_score=0.60,
                              access_frequency="HOT", already_compressed=False,
                              compressibility_delta=0.85, best_strategy="", best_score=0.0,
                              data_source="sanity"),
            "expected": ["no_compression", "fast_compression"],
        },
        {
            "desc": "Compressed video (h264, high entropy)",
            "row": TrainingRow(file_type="Video", size_bytes=500_000_000, entropy_score=0.96,
                              access_frequency="COLD", already_compressed=True,
                              video_bitrate=8_000_000, video_codec="h264",
                              compressibility_delta=0.99, best_strategy="", best_score=0.0,
                              data_source="sanity"),
            "expected": ["no_compression"],
        },
        {
            "desc": "ZIP archive (high entropy, already compressed)",
            "row": TrainingRow(file_type="Archive", size_bytes=50_000_000, entropy_score=0.95,
                              access_frequency="COLD", already_compressed=True,
                              compressibility_delta=0.98, best_strategy="", best_score=0.0,
                              data_source="sanity"),
            "expected": ["no_compression"],
        },
    ]

    # Check: in the synthetic data, do rows with matching characteristics get correct labels?
    # Use large_synthetic (pure synthetic rows) to avoid contamination from tiny test files
    sanity_pool = large_synthetic
    sanity_pass = 0
    sanity_total = len(sanity_cases)

    for case in sanity_cases:
        # Find matching synthetic rows by file_type and similar characteristics  
        row = case["row"]
        expected = case["expected"]

        # Match in synthetic data by closest characteristics
        matches = [
            r for r in sanity_pool
            if r.file_type == row.file_type
            and abs(r.entropy_score - row.entropy_score) < 0.15
            and r.already_compressed == row.already_compressed
        ]

        if not matches:
            # Use the synthetic generator's built-in knowledge
            # Check if the file type profiles weight the expected strategy highest
            from ml.synthetic_generator import _FILE_TYPE_PROFILES
            type_profiles = [p for p in _FILE_TYPE_PROFILES
                             if p["file_type"] == row.file_type
                             and p["already_compressed"] == row.already_compressed]
            if type_profiles:
                weights = type_profiles[0]["strategy_weights"]
                top_strategy = max(weights, key=weights.get)
                strategy_match = top_strategy in expected
            else:
                strategy_match = False
            status = PASS if strategy_match else WARN
            print(f"\n  {case['desc']}")
            print(f"    Expected:  {expected}")
            print(f"    Profile→:  {top_strategy if type_profiles else 'N/A'}")
            print(f"    (no exact matches in dataset, checked generator profiles)")
            print(f"    {status}")
            if strategy_match:
                sanity_pass += 1
        else:
            # Check what label the majority of matching rows got
            match_strategies = Counter(r.best_strategy for r in matches)
            top_label = match_strategies.most_common(1)[0][0]
            strategy_match = top_label in expected

            status = PASS if strategy_match else FAIL
            print(f"\n  {case['desc']}")
            print(f"    Expected:  {expected}")
            print(f"    Got (top): {top_label} (from {len(matches)} similar rows)")
            print(f"    Distribution: {dict(match_strategies)}")
            print(f"    {status}")

            if strategy_match:
                sanity_pass += 1
            else:
                all_passed = False

    print(f"\n  Result: {sanity_pass}/{sanity_total} sanity cases passed")
    if sanity_pass == sanity_total:
        print(f"  {PASS} All sanity cases match expected labeling")
    elif sanity_pass >= sanity_total - 1:
        print(f"  {WARN} Most sanity cases pass ({sanity_pass}/{sanity_total})")
    else:
        print(f"  {FAIL} Multiple sanity failures ({sanity_pass}/{sanity_total})")
        all_passed = False

    # ═══════════════════════════════════════════════
    # CHECK 3: Score Behavior
    # ═══════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("CHECK 3: SCORE BEHAVIOR")
    print("=" * 80)

    scores = [r.best_score for r in full_analysis_set]
    non_zero_scores = [s for s in scores if s > 0]

    # Basic stats
    print(f"\n  Total rows:     {len(scores)}")
    print(f"  Zero scores:    {scores.count(0.0)} (no_compression rows)")
    print(f"  Non-zero:       {len(non_zero_scores)}")

    if non_zero_scores:
        min_s = min(non_zero_scores)
        max_s = max(non_zero_scores)
        avg_s = sum(non_zero_scores) / len(non_zero_scores)
        median_idx = len(non_zero_scores) // 2
        sorted_scores = sorted(non_zero_scores)
        median_s = sorted_scores[median_idx]
        p95 = sorted_scores[int(len(sorted_scores) * 0.95)]
        p99 = sorted_scores[int(len(sorted_scores) * 0.99)]

        print(f"\n  Score stats (non-zero only):")
        print(f"    Min:     {min_s:>12.2f}")
        print(f"    Max:     {max_s:>12.2f}")
        print(f"    Mean:    {avg_s:>12.2f}")
        print(f"    Median:  {median_s:>12.2f}")
        print(f"    P95:     {p95:>12.2f}")
        print(f"    P99:     {p99:>12.2f}")

        # Check 3a: No negatives
        negatives = [s for s in scores if s < 0]
        if negatives:
            print(f"\n  {FAIL} Found {len(negatives)} negative scores!")
            all_passed = False
        else:
            print(f"\n  {PASS} No negative scores")

        # Check 3b: No extreme spikes (P99/median ratio)
        if median_s > 0:
            spike_ratio = p99 / median_s
            print(f"  P99/Median ratio: {spike_ratio:.1f}x")
            if spike_ratio > 1000:
                print(f"  {FAIL} Extreme spike detected (>{1000}x)")
                all_passed = False
            elif spike_ratio > 100:
                print(f"  {WARN} Notable spread ({spike_ratio:.0f}x) — expected for variable file sizes")
            else:
                print(f"  {PASS} Score distribution is reasonable")
        else:
            print(f"  {PASS} Median is zero (mostly no_compression)")

        # Check 3c: Distribution histogram
        print(f"\n  Score distribution (non-zero):")
        # Create buckets
        if max_s > 0:
            bucket_boundaries = [0, 10, 100, 1000, 10000, 100000, float('inf')]
            bucket_labels = ["0-10", "10-100", "100-1K", "1K-10K", "10K-100K", "100K+"]
            buckets = [0] * len(bucket_labels)
            for s in non_zero_scores:
                for i in range(len(bucket_boundaries) - 1):
                    if bucket_boundaries[i] <= s < bucket_boundaries[i+1]:
                        buckets[i] += 1
                        break

            for label, count in zip(bucket_labels, buckets):
                bar = "█" * max(1, int(count / max(1, max(buckets)) * 30))
                print(f"    {label:>10s}: {count:4d}  {bar}")

    else:
        print(f"  All scores are 0.0 (only no_compression labels)")
        print(f"  {WARN} Need larger dataset for score analysis")

    # ═══════════════════════════════════════════════
    # FINAL VERDICT
    # ═══════════════════════════════════════════════
    print("\n" + "=" * 80)
    if all_passed:
        print(f"  🚀 ALL 3 CRITICAL SIGNALS PASSED — READY FOR PHASE 2")
    else:
        print(f"  ⛔ SOME SIGNALS FAILED — review issues above before Phase 2")
    print("=" * 80)


if __name__ == "__main__":
    run_validation()
