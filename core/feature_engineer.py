"""
Feature Engineer — converts raw FileProfile data into structured,
decision-ready feature vectors.

Phase 2: Every raw metric (entropy, timestamps, hashes, bitrate) is
transformed into a categorical signal that the decision engine can
consume directly without further normalization.
"""

from datetime import datetime
from typing import List, Dict, Set
from collections import Counter

from storage.models import FileProfile, FeatureVector


# ─────────────────────────────────────────────
# Signal Extraction Functions
# ─────────────────────────────────────────────

def _classify_compressibility(profile: FileProfile) -> str:
    """
    Convert entropy score into a compressibility signal.
    
    LOW entropy  = HIGH compressibility (many patterns to exploit)
    HIGH entropy = LOW compressibility (already random/compressed)
    """
    if profile.already_compressed:
        return "NONE"
    
    entropy = profile.entropy_score
    if entropy < 0:
        return "NONE"  # could not compute
    elif entropy < 0.4:
        return "HIGH"
    elif entropy < 0.7:
        return "MEDIUM"
    elif entropy < 0.85:
        return "LOW"
    else:
        return "NONE"  # too random, not worth compressing


def _classify_size(size_bytes: int) -> str:
    """
    Classify file size into categories.
    Helps the decision engine prioritize — optimizing a 100KB file
    yields less than a 1GB file.
    """
    if size_bytes < 1024:                      # < 1 KB
        return "TINY"
    elif size_bytes < 1024 * 1024:             # < 1 MB
        return "SMALL"
    elif size_bytes < 100 * 1024 * 1024:       # < 100 MB
        return "MEDIUM"
    elif size_bytes < 1024 * 1024 * 1024:      # < 1 GB
        return "LARGE"
    else:                                       # >= 1 GB
        return "HUGE"


def _classify_video_redundancy(profile: FileProfile) -> str:
    """
    Estimate remaining redundancy in a video file.
    
    HIGH = raw/uncompressed codec or very high bitrate (lots of room to optimize)
    MEDIUM = moderate bitrate, some optimization possible
    LOW = already efficiently compressed
    NONE = not a video
    """
    if not profile.is_video or not profile.video_metadata:
        return "NONE"

    vm = profile.video_metadata

    # Raw/uncompressed codecs have maximum redundancy
    if vm.is_raw:
        return "HIGH"

    # Bitrate-based classification (bits per second)
    if vm.bitrate <= 0:
        return "LOW"  # can't determine, assume efficient

    # Normalize bitrate by resolution for fair comparison
    pixels = vm.width * vm.height if vm.width and vm.height else 1920 * 1080
    bits_per_pixel = vm.bitrate / (pixels * 30)  # assume 30fps baseline

    if bits_per_pixel > 1.0:
        return "HIGH"      # very high bitrate relative to resolution
    elif bits_per_pixel > 0.3:
        return "MEDIUM"    # moderate — some optimization possible
    else:
        return "LOW"       # efficiently compressed


def _compute_age_days(created_time: datetime) -> int:
    """Days since file was created."""
    if created_time is None:
        return 0
    delta = datetime.now() - created_time
    return max(0, delta.days)


def _compute_days_since_access(accessed_time: datetime) -> int:
    """Days since file was last accessed."""
    if accessed_time is None:
        return 0
    delta = datetime.now() - accessed_time
    return max(0, delta.days)


# ─────────────────────────────────────────────
# Main Feature Extraction
# ─────────────────────────────────────────────

def build_duplicate_map(profiles: List[FileProfile]) -> Dict[str, int]:
    """
    Build a hash → count map for duplicate detection.
    
    Returns:
        Dict mapping BLAKE3 hash to number of files sharing that hash.
    """
    hash_counts = Counter(
        p.blake3_hash for p in profiles
        if p.blake3_hash  # skip empty hashes
    )
    return dict(hash_counts)


def extract_features(
    profile: FileProfile,
    duplicate_map: Dict[str, int],
) -> FeatureVector:
    """
    Convert a single FileProfile into a decision-ready FeatureVector.
    
    This is the core Phase 2 operation: every raw measurement becomes
    a categorical signal.
    
    Args:
        profile: Raw file profile from Phase 1
        duplicate_map: hash → count mapping for duplicate detection
    
    Returns:
        FeatureVector with all signals populated
    """
    # Duplicate detection
    dup_count = duplicate_map.get(profile.blake3_hash, 1) if profile.blake3_hash else 1
    is_dup = dup_count > 1

    # Video-specific signals
    video_bitrate = 0
    video_codec = ""
    if profile.video_metadata:
        video_bitrate = profile.video_metadata.bitrate
        video_codec = profile.video_metadata.codec

    return FeatureVector(
        # Identity
        path=profile.path,
        name=profile.name,
        # Decision signals
        file_type=profile.file_category,
        compressibility=_classify_compressibility(profile),
        access_frequency=profile.access_tier,
        age_days=_compute_age_days(profile.created_time),
        days_since_access=_compute_days_since_access(profile.accessed_time),
        is_duplicate=is_dup,
        duplicate_count=dup_count,
        size_category=_classify_size(profile.size),
        video_redundancy=_classify_video_redundancy(profile),
        already_compressed=profile.already_compressed,
        # Raw values
        size_bytes=profile.size,
        entropy_score=profile.entropy_score,
        video_bitrate=video_bitrate,
        video_codec=video_codec,
    )


def extract_all_features(
    profiles: List[FileProfile],
    duplicate_map: Dict[str, int] = None,
) -> List[FeatureVector]:
    """
    Batch-convert all FileProfiles into FeatureVectors.
    
    Args:
        profiles: List of raw file profiles from Phase 1
        duplicate_map: Optional pre-built duplicate map (computed if not provided)
    
    Returns:
        List of FeatureVectors, one per file
    """
    if duplicate_map is None:
        duplicate_map = build_duplicate_map(profiles)

    return [extract_features(p, duplicate_map) for p in profiles]


# ─────────────────────────────────────────────
# Signal Distribution Summary
# ─────────────────────────────────────────────

def summarize_signals(features: List[FeatureVector]) -> Dict:
    """
    Aggregate signal distributions across all feature vectors.
    Useful for the CLI summary display.
    """
    summary = {
        "total": len(features),
        "by_compressibility": Counter(f.compressibility for f in features),
        "by_access": Counter(f.access_frequency for f in features),
        "by_size_category": Counter(f.size_category for f in features),
        "by_file_type": Counter(f.file_type for f in features),
        "duplicates": sum(1 for f in features if f.is_duplicate),
        "videos_with_redundancy": sum(
            1 for f in features if f.video_redundancy in ("HIGH", "MEDIUM")
        ),
        "compressible_files": sum(
            1 for f in features if f.compressibility in ("HIGH", "MEDIUM")
        ),
    }
    return summary
