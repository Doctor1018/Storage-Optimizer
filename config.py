"""
Centralized configuration for AI-Driven Smart Storage Optimization Engine.
All thresholds and settings are defined here for easy tuning.
"""

import os

# ─────────────────────────────────────────────
# ML Configuration
# ─────────────────────────────────────────────
MODEL_VERSION = "v3"

# ─────────────────────────────────────────────
# Entropy Sampling
# ─────────────────────────────────────────────
ENTROPY_SAMPLE_SIZE = 4096  # 4KB per sample
ENTROPY_NUM_SAMPLES = 3     # first, middle, last

# Entropy thresholds (normalized 0.0 - 1.0)
ENTROPY_HIGH = 0.85    # >= this → already compressed / random (low compressibility)
ENTROPY_MEDIUM = 0.5   # >= this → moderate compressibility
# < ENTROPY_MEDIUM  → high compressibility

# ─────────────────────────────────────────────
# Access Tier Thresholds (in days)
# ─────────────────────────────────────────────
ACCESS_TIER_HOT_DAYS = 7       # accessed within last 7 days
ACCESS_TIER_WARM_DAYS = 30     # accessed within last 30 days
# > WARM_DAYS → COLD

# ─────────────────────────────────────────────
# File Type Categories
# ─────────────────────────────────────────────
VIDEO_EXTENSIONS = {
    '.mp4', '.mkv', '.avi', '.mov', '.wmv', '.flv', '.webm',
    '.m4v', '.mpg', '.mpeg', '.3gp', '.ts', '.vob', '.ogv',
}

IMAGE_EXTENSIONS = {
    '.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.tif',
    '.webp', '.svg', '.ico', '.heic', '.heif', '.raw', '.cr2',
    '.nef', '.arw', '.dng',
}

AUDIO_EXTENSIONS = {
    '.mp3', '.flac', '.wav', '.aac', '.ogg', '.wma', '.m4a',
    '.opus', '.aiff',
}

ARCHIVE_EXTENSIONS = {
    '.zip', '.rar', '.7z', '.tar', '.gz', '.bz2', '.xz',
    '.lz', '.zst', '.cab',
}

DOCUMENT_EXTENSIONS = {
    '.pdf', '.doc', '.docx', '.xls', '.xlsx', '.ppt', '.pptx',
    '.odt', '.ods', '.odp', '.txt', '.rtf', '.csv', '.md',
    '.json', '.xml', '.yaml', '.yml', '.html', '.htm',
}

CODE_EXTENSIONS = {
    '.py', '.js', '.ts', '.java', '.c', '.cpp', '.h', '.hpp',
    '.cs', '.go', '.rs', '.rb', '.php', '.swift', '.kt',
    '.sh', '.bat', '.ps1', '.sql', '.r', '.m', '.lua',
}

# ─────────────────────────────────────────────
# Video Analysis
# ─────────────────────────────────────────────
RAW_VIDEO_CODECS = {
    'rawvideo', 'huffyuv', 'ffvhuff', 'prores',
    'dnxhd', 'v210', 'v410', 'r210', 'ayuv',
}

# ─────────────────────────────────────────────
# Database
# ─────────────────────────────────────────────
DB_FILENAME = "storage_profiles.db"

# ─────────────────────────────────────────────
# Scanner
# ─────────────────────────────────────────────
# Skip files smaller than this (in bytes) for entropy/hash analysis
MIN_FILE_SIZE_FOR_ANALYSIS = 0

# Skip these directories during scanning
SKIP_DIRECTORIES = {
    '__pycache__', '.git', '.svn', 'node_modules',
    '.venv', 'venv', '.env', '$RECYCLE.BIN',
    'System Volume Information',
}

# Maximum file size for full hashing (500MB) — larger files use chunked hashing
MAX_HASH_FILE_SIZE = 500 * 1024 * 1024


def get_file_category(extension: str) -> str:
    """Classify a file extension into a human-readable category."""
    ext = extension.lower()
    if ext in VIDEO_EXTENSIONS:
        return "Video"
    elif ext in IMAGE_EXTENSIONS:
        return "Image"
    elif ext in AUDIO_EXTENSIONS:
        return "Audio"
    elif ext in ARCHIVE_EXTENSIONS:
        return "Archive"
    elif ext in DOCUMENT_EXTENSIONS:
        return "Document"
    elif ext in CODE_EXTENSIONS:
        return "Code"
    else:
        return "Other"


# ─────────────────────────────────────────────
# Compression Benchmarking (Phase 1 ML)
# ─────────────────────────────────────────────

# Internal benchmark strategies (tool-level names)
BENCHMARK_STRATEGIES = {
    "lz4":     {"lib": "lz4",       "level": 0},
    "zstd_1":  {"lib": "zstandard", "level": 1},
    "zstd_3":  {"lib": "zstandard", "level": 3},
    "zstd_19": {"lib": "zstandard", "level": 19},
}

# Strategy → model-level label mapping
STRATEGY_LABEL_MAP = {
    "lz4":     "fast_compression",
    "zstd_1":  "fast_compression",
    "zstd_3":  "balanced_compression",
    "zstd_19": "max_compression",
}

# Multi-point sampling: 3 chunks (beginning, middle, end)
BENCHMARK_CHUNK_SIZE = 512 * 1024            # 512KB per chunk
BENCHMARK_TOTAL_SAMPLE = 3 * BENCHMARK_CHUNK_SIZE  # ~1.5MB total

# Minimum file size worth benchmarking
MIN_BENCHMARK_SIZE = 1024                    # 1KB

# Entropy threshold for already-compressed detection
ALREADY_COMPRESSED_ENTROPY = 0.9375          # 7.5 / 8.0

# ─────────────────────────────────────────────
# Scoring Formula (Phase 1 ML)
# ─────────────────────────────────────────────

# score = space_saved / (1 + comp_time + decomp_time * DECOMP_WEIGHT + access_penalty)
DECOMPRESSION_WEIGHT = 1.5                   # decomp matters more in real use

ACCESS_PENALTY = {
    "HOT":  2.0,     # high penalty — don't compress active files
    "WARM": 1.0,
    "COLD": 0.1,     # minimal penalty — safe to compress
}

# ─────────────────────────────────────────────
# Training Data Ratios (Phase 1 ML)
# ─────────────────────────────────────────────

DATA_RATIO_REAL = 0.50
DATA_RATIO_SYNTHETIC = 0.35
DATA_RATIO_AUGMENTED = 0.15
