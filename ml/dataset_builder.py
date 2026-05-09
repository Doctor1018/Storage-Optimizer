"""
Dataset Builder — Phase 1 ML: Training Data Pipeline.

Combines real benchmark data with synthetic and augmented rows into
a labeled ML training dataset. Applies the stabilized scoring formula
and maps internal strategies to model-level labels.

Pipeline:
    1. Load real benchmark results + file profiles from DB
    2. Score each strategy per file using stabilized formula
    3. Label best_strategy = argmax(score) per file
    4. Generate synthetic rows to fill coverage gaps
    5. Augment real data with noise for robustness
    6. Export combined dataset as CSV with data_source column

Scoring formula (stabilized):
    score = space_saved / (1 + comp_time + decomp_time * DECOMP_WEIGHT + access_penalty)
"""

import csv
import os
from typing import List, Dict, Optional
from collections import defaultdict

import config
from storage.models import BenchmarkResult, TrainingRow, FileProfile
from ml.synthetic_generator import (
    generate_synthetic_rows,
    augment_real_rows,
    calculate_target_counts,
)


# ─────────────────────────────────────────────
# Scoring Formula
# ─────────────────────────────────────────────

def compute_strategy_score(
    benchmark: BenchmarkResult,
    access_tier: str,
) -> float:
    """
    Compute stabilized score for a compression strategy.
    
    Formula:
        score = space_saved / (1 + comp_time + decomp_time * weight + penalty)
    
    The "1 +" prevents division explosion for very fast compressions.
    
    Args:
        benchmark: BenchmarkResult with timing and size data
        access_tier: HOT, WARM, or COLD
    
    Returns:
        Score value (higher = better strategy for this file)
    """
    penalty = config.ACCESS_PENALTY.get(access_tier, 1.0)
    decomp_cost = benchmark.decompression_time_ms * config.DECOMPRESSION_WEIGHT

    denominator = 1.0 + benchmark.compression_time_ms + decomp_cost + penalty
    score = benchmark.space_saved_bytes / denominator

    return round(score, 4)


# ─────────────────────────────────────────────
# Label Assignment
# ─────────────────────────────────────────────

def _map_to_model_label(strategy: str) -> str:
    """
    Map internal benchmark strategy name to model-level label.
    
    Internal → Model Label:
        lz4     → fast_compression
        zstd_1  → fast_compression  
        zstd_3  → balanced_compression
        zstd_19 → max_compression
        none    → no_compression
    """
    if strategy == "none":
        return "no_compression"
    return config.STRATEGY_LABEL_MAP.get(strategy, "no_compression")


def _find_best_strategy(
    benchmarks: List[BenchmarkResult],
    access_tier: str,
) -> tuple:
    """
    Find the best compression strategy for a file.
    
    Scores all strategies and picks the one with highest score.
    If no strategy beats "no compression" threshold, returns no_compression.
    
    Returns:
        (model_label, best_score, best_benchmark)
    """
    if not benchmarks:
        return "no_compression", 0.0, None

    # Check if all results are "none" (already compressed)
    if len(benchmarks) == 1 and benchmarks[0].strategy == "none":
        return "no_compression", 0.0, benchmarks[0]

    best_score = 0.0
    best_strategy = "none"
    best_result = benchmarks[0]

    for bm in benchmarks:
        if bm.strategy == "none":
            continue

        score = compute_strategy_score(bm, access_tier)
        if score > best_score:
            best_score = score
            best_strategy = bm.strategy
            best_result = bm

    # Check if compression is actually worth it
    # If best score is negligible, label as no_compression
    if best_score < 0.1:
        return "no_compression", 0.0, best_result

    label = _map_to_model_label(best_strategy)
    return label, best_score, best_result


# ─────────────────────────────────────────────
# Training Row Construction
# ─────────────────────────────────────────────

def build_training_rows(
    benchmarks_by_file: Dict[str, List[BenchmarkResult]],
    profiles_by_path: Dict[str, FileProfile],
) -> List[TrainingRow]:
    """
    Convert benchmark results + file profiles into labeled TrainingRows.
    
    For each file:
    1. Score all strategies
    2. Pick best_strategy = argmax(score)
    3. Compute compressibility_delta from best result
    4. Map to model-level label
    
    Args:
        benchmarks_by_file: {file_path: [BenchmarkResult, ...]}
        profiles_by_path: {file_path: FileProfile}
    
    Returns:
        List of TrainingRow with data_source="real"
    """
    rows = []

    for path, benchmarks in benchmarks_by_file.items():
        profile = profiles_by_path.get(path)
        if not profile:
            continue

        # Find best strategy
        label, score, best_bm = _find_best_strategy(benchmarks, profile.access_tier)

        # Compute compressibility delta
        delta = 1.0
        if best_bm and best_bm.original_size > 0:
            delta = best_bm.compressed_size / best_bm.original_size

        rows.append(TrainingRow(
            file_type=profile.file_category,
            size_bytes=profile.size,
            entropy_score=profile.entropy_score,
            access_frequency=profile.access_tier,
            already_compressed=profile.already_compressed,
            video_bitrate=(profile.video_metadata.bitrate
                           if profile.video_metadata else 0),
            video_codec=(profile.video_metadata.codec
                         if profile.video_metadata else ""),
            compressibility_delta=round(delta, 4),
            best_strategy=label,
            best_score=score,
            data_source="real",
        ))

    return rows


def build_full_dataset(
    benchmarks: List[BenchmarkResult],
    profiles: List[FileProfile],
) -> List[TrainingRow]:
    """
    Build the complete 3-tier hybrid training dataset.
    
    1. Convert real benchmarks to labeled rows
    2. Calculate target counts for 60:25:15 ratio
    3. Generate synthetic rows
    4. Augment real rows with noise
    5. Combine all tiers
    
    Args:
        benchmarks: All BenchmarkResults from DB
        profiles: All FileProfiles
    
    Returns:
        Combined List[TrainingRow] with proper data_source labels
    """
    # Group benchmarks by file path
    benchmarks_by_file = defaultdict(list)
    for bm in benchmarks:
        benchmarks_by_file[bm.path].append(bm)

    # Build profile lookup
    profiles_by_path = {p.path: p for p in profiles}

    # Tier 1: Real data
    real_rows = build_training_rows(benchmarks_by_file, profiles_by_path)

    # Calculate counts for ratio enforcement
    synthetic_count, augmented_count = calculate_target_counts(len(real_rows))

    # Tier 2: Synthetic data
    synthetic_rows = generate_synthetic_rows(synthetic_count)

    # Tier 3: Augmented copies of real data
    augmented_rows = augment_real_rows(real_rows, augmented_count)

    # Combine all tiers
    all_rows = real_rows + synthetic_rows + augmented_rows
    return all_rows


# ─────────────────────────────────────────────
# Dataset Export
# ─────────────────────────────────────────────

def export_dataset_csv(rows: List[TrainingRow], output_path: str) -> str:
    """
    Export training dataset as CSV file.
    
    Includes all features, labels, and data_source metadata.
    
    Args:
        rows: List of TrainingRow objects
        output_path: Path for the CSV file
    
    Returns:
        Absolute path of written file
    """
    if not rows:
        return output_path

    fieldnames = [
        "file_type", "size_bytes", "entropy_score", "access_frequency",
        "already_compressed", "video_bitrate", "video_codec",
        "compressibility_delta", "best_strategy", "best_score", "data_source",
    ]

    output_path = os.path.abspath(output_path)

    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.to_dict())

    return output_path


def summarize_dataset(rows: List[TrainingRow]) -> Dict:
    """
    Generate summary statistics for the training dataset.
    
    Returns dict with counts, distributions, and ratio checks.
    """
    from collections import Counter

    total = len(rows)
    by_source = Counter(r.data_source for r in rows)
    by_strategy = Counter(r.best_strategy for r in rows)
    by_file_type = Counter(r.file_type for r in rows)

    # Actual ratios
    real_pct = by_source.get("real", 0) / total * 100 if total > 0 else 0
    syn_pct = by_source.get("synthetic", 0) / total * 100 if total > 0 else 0
    aug_pct = by_source.get("augmented", 0) / total * 100 if total > 0 else 0

    return {
        "total_rows": total,
        "by_data_source": dict(by_source),
        "by_strategy": dict(by_strategy),
        "by_file_type": dict(by_file_type),
        "ratios": {
            "real_pct": round(real_pct, 1),
            "synthetic_pct": round(syn_pct, 1),
            "augmented_pct": round(aug_pct, 1),
        },
    }
