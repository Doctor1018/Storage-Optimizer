"""
Synthetic Data Generator — Phase 1 ML: Hybrid Training Data.

Generates realistic synthetic TrainingRow objects to fill coverage gaps
in real benchmark data. Uses known compression behavior patterns to
create rule-derived rows and noise-augmented copies of real data.

3-tier data approach (enforced ratios):
    Tier 1 (60%): Real benchmark data (ground truth)
    Tier 2 (25%): Rule-derived synthetic rows (fills gaps)
    Tier 3 (15%): Noise-augmented copies of real rows (robustness)
"""

import random
import math
from typing import List

import config
from storage.models import TrainingRow


# ─────────────────────────────────────────────
# File Type Knowledge Base
# ─────────────────────────────────────────────
# Realistic distributions for synthetic data generation.
# Each entry: (file_type, entropy_range, size_range_bytes, typical_best_strategy,
#              already_compressed, compressibility_delta_range)

_FILE_TYPE_PROFILES = [
    # Text-like files: low entropy, high compressibility
    {
        "file_type": "Document",
        "entropy_range": (0.15, 0.50),
        "size_range": (1024, 50 * 1024 * 1024),       # 1KB - 50MB
        "strategy_weights": {"max_compression": 0.5, "balanced_compression": 0.35,
                             "fast_compression": 0.1, "no_compression": 0.05},
        "already_compressed": False,
        "delta_range": (0.15, 0.55),
    },
    {
        "file_type": "Code",
        "entropy_range": (0.20, 0.55),
        "size_range": (100, 5 * 1024 * 1024),          # 100B - 5MB
        "strategy_weights": {"max_compression": 0.4, "balanced_compression": 0.4,
                             "fast_compression": 0.15, "no_compression": 0.05},
        "already_compressed": False,
        "delta_range": (0.12, 0.50),
    },
    # Archives: already compressed, high entropy
    {
        "file_type": "Archive",
        "entropy_range": (0.90, 0.99),
        "size_range": (10 * 1024, 2 * 1024 * 1024 * 1024),  # 10KB - 2GB
        "strategy_weights": {"no_compression": 0.95, "fast_compression": 0.05},
        "already_compressed": True,
        "delta_range": (0.95, 1.02),    # may even grow slightly
    },
    # Images: mostly compressed (JPEG, PNG), some raw
    {
        "file_type": "Image",
        "entropy_range": (0.80, 0.98),
        "size_range": (50 * 1024, 100 * 1024 * 1024),  # 50KB - 100MB
        "strategy_weights": {"no_compression": 0.85, "fast_compression": 0.10,
                             "balanced_compression": 0.05},
        "already_compressed": True,
        "delta_range": (0.92, 1.01),
    },
    # Raw images (TIFF, BMP, RAW)
    {
        "file_type": "Image",
        "entropy_range": (0.50, 0.80),
        "size_range": (1 * 1024 * 1024, 500 * 1024 * 1024),  # 1MB - 500MB
        "strategy_weights": {"balanced_compression": 0.4, "max_compression": 0.35,
                             "fast_compression": 0.2, "no_compression": 0.05},
        "already_compressed": False,
        "delta_range": (0.30, 0.70),
    },
    # Video: compressed codecs
    {
        "file_type": "Video",
        "entropy_range": (0.88, 0.99),
        "size_range": (5 * 1024 * 1024, 10 * 1024 * 1024 * 1024),  # 5MB - 10GB
        "strategy_weights": {"no_compression": 0.90, "fast_compression": 0.08,
                             "balanced_compression": 0.02},
        "already_compressed": True,
        "delta_range": (0.95, 1.01),
    },
    # Audio: compressed formats
    {
        "file_type": "Audio",
        "entropy_range": (0.85, 0.98),
        "size_range": (500 * 1024, 200 * 1024 * 1024),  # 500KB - 200MB
        "strategy_weights": {"no_compression": 0.88, "fast_compression": 0.10,
                             "balanced_compression": 0.02},
        "already_compressed": True,
        "delta_range": (0.94, 1.01),
    },
    # Generic / Other: mixed
    {
        "file_type": "Other",
        "entropy_range": (0.30, 0.85),
        "size_range": (512, 100 * 1024 * 1024),         # 512B - 100MB
        "strategy_weights": {"balanced_compression": 0.35, "fast_compression": 0.25,
                             "max_compression": 0.20, "no_compression": 0.20},
        "already_compressed": False,
        "delta_range": (0.35, 0.85),
    },
]

# Video codec/bitrate correlations for video-type rows
_VIDEO_CODECS = [
    {"codec": "h264",    "bitrate_range": (500_000, 50_000_000)},
    {"codec": "hevc",    "bitrate_range": (300_000, 30_000_000)},
    {"codec": "vp9",     "bitrate_range": (400_000, 25_000_000)},
    {"codec": "av1",     "bitrate_range": (200_000, 20_000_000)},
    {"codec": "mpeg4",   "bitrate_range": (800_000, 40_000_000)},
    {"codec": "rawvideo","bitrate_range": (100_000_000, 800_000_000)},
]


# ─────────────────────────────────────────────
# Ratio Calculator
# ─────────────────────────────────────────────

def calculate_target_counts(real_count: int) -> tuple:
    """
    Calculate how many synthetic and augmented rows to generate
    to enforce the 60:25:15 ratio.
    
    Args:
        real_count: Number of real data rows
    
    Returns:
        (synthetic_count, augmented_count)
    """
    synthetic = int(real_count * (config.DATA_RATIO_SYNTHETIC / config.DATA_RATIO_REAL))
    augmented = int(real_count * (config.DATA_RATIO_AUGMENTED / config.DATA_RATIO_REAL))
    return max(1, synthetic), max(1, augmented)


# ─────────────────────────────────────────────
# Large-Scale Training Corpus Generator
# ─────────────────────────────────────────────

# Map each strategy to file profiles that naturally produce it
_STRATEGY_TO_PROFILES = {
    "no_compression": [
        p for p in _FILE_TYPE_PROFILES if p["already_compressed"]
    ] + [
        # Also include uncompressed types with high entropy / HOT access
        p for p in _FILE_TYPE_PROFILES
        if not p["already_compressed"] and p["entropy_range"][0] > 0.50
    ],
    "fast_compression": [
        p for p in _FILE_TYPE_PROFILES
        if "fast_compression" in p["strategy_weights"]
        and p["strategy_weights"].get("fast_compression", 0) >= 0.05
    ],
    "balanced_compression": [
        p for p in _FILE_TYPE_PROFILES
        if "balanced_compression" in p["strategy_weights"]
        and p["strategy_weights"].get("balanced_compression", 0) >= 0.05
    ],
    "max_compression": [
        p for p in _FILE_TYPE_PROFILES
        if "max_compression" in p["strategy_weights"]
        and p["strategy_weights"].get("max_compression", 0) >= 0.05
    ],
}


def generate_training_corpus(target_rows: int = 2000) -> List[TrainingRow]:
    """
    Generate a large, strategy-balanced training corpus.
    
    Unlike generate_synthetic_rows() which mirrors real-world distribution,
    this function produces roughly equal numbers of rows per strategy class
    to give the classifier balanced training examples.
    
    Approach:
        For each strategy, pick file type profiles that naturally produce it
        and generate rows with features consistent with that strategy choice.
    
    Args:
        target_rows: Total number of rows to generate (default 2000)
    
    Returns:
        List of TrainingRow with data_source="synthetic"
    """
    rows = []
    strategies = ["no_compression", "fast_compression",
                  "balanced_compression", "max_compression"]
    rows_per_strategy = target_rows // len(strategies)
    access_tiers = ["HOT", "WARM", "COLD"]

    for strategy in strategies:
        candidate_profiles = _STRATEGY_TO_PROFILES.get(strategy, _FILE_TYPE_PROFILES)
        if not candidate_profiles:
            candidate_profiles = _FILE_TYPE_PROFILES

        for i in range(rows_per_strategy):
            profile = random.choice(candidate_profiles)

            # Features from profile
            entropy = _random_in_range(*profile["entropy_range"])
            size = _random_int_log(*profile["size_range"])
            compressed = profile["already_compressed"]
            delta = _random_in_range(*profile["delta_range"])

            # Access tier — weighted for strategy context
            if strategy == "no_compression":
                # HOT files more likely for no_compression
                access = random.choices(access_tiers, weights=[0.40, 0.30, 0.30], k=1)[0]
            elif strategy == "max_compression":
                # COLD files more likely for max_compression
                access = random.choices(access_tiers, weights=[0.10, 0.20, 0.70], k=1)[0]
            else:
                access = random.choice(access_tiers)

            # Video features
            video_bitrate = 0
            video_codec = ""
            if profile["file_type"] == "Video":
                vid = random.choice(_VIDEO_CODECS)
                video_codec = vid["codec"]
                video_bitrate = random.randint(*vid["bitrate_range"])

            # Adjust delta to be consistent with strategy
            if strategy == "no_compression":
                # 15% edge cases: medium entropy/slightly reducible but we still skip compression
                if random.random() < 0.15:
                    delta = _random_in_range(0.65, 0.85)
                else:
                    delta = max(delta, _random_in_range(0.85, 1.05))
            elif strategy == "max_compression":
                delta = min(delta, _random_in_range(0.10, 0.40))
            elif strategy == "balanced_compression":
                delta = min(delta, _random_in_range(0.30, 0.60))
            elif strategy == "fast_compression":
                # 15% edge cases: poorly compressible but fast compression still wins 
                if random.random() < 0.15:
                    delta = _random_in_range(0.80, 0.95)
                else:
                    delta = min(delta, _random_in_range(0.50, 0.80))

            # CDC delta_percentage (15% chance of being highly duplicate incremental copy)
            if random.random() < 0.15:
                delta_percentage = _random_in_range(0.01, 0.8)
            else:
                delta_percentage = 1.0

            # Semantic Distance (10% chance of being conceptual duplicate)
            rand_val = random.random()
            if rand_val < 0.10:
                semantic_distance = _random_in_range(0.0, 1.5)
            elif rand_val < 0.80:
                semantic_distance = _random_in_range(1.5, 15.0)
            else:
                semantic_distance = -1.0

            # Score computation
            if strategy == "no_compression":
                score = 0.0
            else:
                space_saved = max(0, size * (1.0 - delta))
                score = space_saved / (
                    1.0 + random.uniform(1, 50) +
                    random.uniform(0.5, 20) * config.DECOMPRESSION_WEIGHT +
                    config.ACCESS_PENALTY.get(access, 1.0)
                )

            rows.append(TrainingRow(
                file_type=profile["file_type"],
                size_bytes=size,
                entropy_score=round(entropy, 4),
                access_frequency=access,
                already_compressed=compressed,
                video_bitrate=video_bitrate,
                video_codec=video_codec,
                compressibility_delta=round(delta, 4),
                delta_percentage=round(delta_percentage, 4),
                semantic_distance=round(semantic_distance, 4),
                best_strategy=strategy,
                best_score=round(score, 4),
                data_source="synthetic",
            ))

    random.shuffle(rows)
    return rows


# ─────────────────────────────────────────────
# Tier 2: Rule-Derived Synthetic Generation
# ─────────────────────────────────────────────

def _weighted_choice(weights: dict) -> str:
    """Choose a strategy label based on probability weights."""
    strategies = list(weights.keys())
    probs = list(weights.values())
    return random.choices(strategies, weights=probs, k=1)[0]


def _random_in_range(low: float, high: float) -> float:
    """Generate a random float in [low, high]."""
    return random.uniform(low, high)


def _random_int_log(low: int, high: int) -> int:
    """Generate a random int with log-uniform distribution (favours smaller values)."""
    if low <= 0:
        low = 1
    log_low = math.log(low)
    log_high = math.log(high)
    return int(math.exp(random.uniform(log_low, log_high)))


def generate_synthetic_rows(count: int) -> List[TrainingRow]:
    """
    Generate synthetic training rows using known compression behavior.
    
    Each row is created by:
    1. Randomly picking a file type profile
    2. Sampling features from that profile's distributions
    3. Assigning a label based on weighted strategy probabilities
    
    Args:
        count: Number of synthetic rows to generate
    
    Returns:
        List of TrainingRow objects with data_source="synthetic"
    """
    rows = []
    access_tiers = ["HOT", "WARM", "COLD"]
    access_weights = [0.15, 0.25, 0.60]  # most files are COLD in reality

    for _ in range(count):
        # Pick a random file type profile
        profile = random.choice(_FILE_TYPE_PROFILES)

        # Generate features
        entropy = _random_in_range(*profile["entropy_range"])
        size = _random_int_log(*profile["size_range"])
        access = random.choices(access_tiers, weights=access_weights, k=1)[0]
        compressed = profile["already_compressed"]
        delta = _random_in_range(*profile["delta_range"])

        # Video-specific features
        video_bitrate = 0
        video_codec = ""
        if profile["file_type"] == "Video":
            vid = random.choice(_VIDEO_CODECS)
            video_codec = vid["codec"]
            video_bitrate = random.randint(*vid["bitrate_range"])

        # Assign label (strategy)
        strategy = _weighted_choice(profile["strategy_weights"])

        # Adjust label based on access tier
        # HOT files should lean towards no_compression regardless
        if access == "HOT" and strategy != "no_compression":
            if random.random() < 0.60:
                strategy = "no_compression"

        # Small files (<10KB) → no compression is usually best
        if size < 10 * 1024 and strategy != "no_compression":
            if random.random() < 0.70:
                strategy = "no_compression"
                delta = _random_in_range(0.90, 1.05)

        # CDC delta_percentage
        if random.random() < 0.15:
            delta_percentage = _random_in_range(0.01, 0.8)
        else:
            delta_percentage = 1.0

        # Semantic Distance
        rand_val = random.random()
        if rand_val < 0.10:
            semantic_distance = _random_in_range(0.0, 1.5)
        elif rand_val < 0.80:
            semantic_distance = _random_in_range(1.5, 15.0)
        else:
            semantic_distance = -1.0

        # Compute a synthetic score (not perfectly accurate but realistic)
        if strategy == "no_compression":
            score = 0.0
        else:
            space_saved = max(0, size * (1.0 - delta))
            score = space_saved / (1.0 + random.uniform(1, 50) + 
                                   random.uniform(0.5, 20) * config.DECOMPRESSION_WEIGHT +
                                   config.ACCESS_PENALTY.get(access, 1.0))

        rows.append(TrainingRow(
            file_type=profile["file_type"],
            size_bytes=size,
            entropy_score=round(entropy, 4),
            access_frequency=access,
            already_compressed=compressed,
            video_bitrate=video_bitrate,
            video_codec=video_codec,
            compressibility_delta=round(delta, 4),
            delta_percentage=round(delta_percentage, 4),
            semantic_distance=round(semantic_distance, 4),
            best_strategy=strategy,
            best_score=round(score, 4),
            data_source="synthetic",
        ))

    return rows


# ─────────────────────────────────────────────
# Tier 3: Noise-Augmented Real Data
# ─────────────────────────────────────────────

def augment_real_rows(real_rows: List[TrainingRow], count: int) -> List[TrainingRow]:
    """
    Create augmented copies of real data with slight perturbations.
    
    Perturbations:
    - Entropy: ±10% (clamped to [0, 1])
    - Size: ±20%
    - Compressibility delta: ±5%
    - Access tier: 10% chance of shift
    - Label: UNCHANGED (same strategy)
    
    This teaches the model that decision boundaries aren't razor-sharp.
    
    Args:
        real_rows: Original real training rows to augment
        count: Number of augmented rows to generate
    
    Returns:
        List of TrainingRow objects with data_source="augmented"
    """
    if not real_rows:
        return []

    rows = []
    for _ in range(count):
        # Pick a random real row to augment
        source = random.choice(real_rows)

        # Perturb entropy ±10%
        entropy = source.entropy_score * random.uniform(0.90, 1.10)
        entropy = round(max(0.0, min(1.0, entropy)), 4)

        # Perturb size ±20%
        size = int(source.size_bytes * random.uniform(0.80, 1.20))
        size = max(1, size)

        # Perturb compressibility delta ±5%
        delta = source.compressibility_delta * random.uniform(0.95, 1.05)
        delta = round(max(0.01, min(1.5, delta)), 4)

        # Perturb delta_percentage ±5%
        src_delta_pct = getattr(source, "delta_percentage", 1.0)
        delta_pct = src_delta_pct * random.uniform(0.95, 1.05)
        delta_pct = round(max(0.0, min(1.0, delta_pct)), 4)

        # Perturb semantic_distance ±10% if it is not -1.0
        src_sem_dst = getattr(source, "semantic_distance", -1.0)
        if src_sem_dst >= 0:
            sem_dst = src_sem_dst * random.uniform(0.90, 1.10)
            sem_dst = round(max(0.0, sem_dst), 4)
        else:
            sem_dst = -1.0

        # Slight chance of access tier shift
        access = source.access_frequency
        if random.random() < 0.10:
            tiers = ["HOT", "WARM", "COLD"]
            access = random.choice(tiers)

        # Recompute score with perturbed values
        if source.best_strategy == "no_compression":
            score = 0.0
        else:
            space_saved = max(0, size * (1.0 - delta))
            score = space_saved / (1.0 + random.uniform(1, 50) +
                                   random.uniform(0.5, 20) * config.DECOMPRESSION_WEIGHT +
                                   config.ACCESS_PENALTY.get(access, 1.0))

        rows.append(TrainingRow(
            file_type=source.file_type,
            size_bytes=size,
            entropy_score=entropy,
            access_frequency=access,
            already_compressed=source.already_compressed,
            video_bitrate=source.video_bitrate,
            video_codec=source.video_codec,
            compressibility_delta=delta,
            delta_percentage=delta_pct,
            semantic_distance=sem_dst,
            best_strategy=source.best_strategy,  # SAME label
            best_score=round(score, 4),
            data_source="augmented",
        ))

    return rows
