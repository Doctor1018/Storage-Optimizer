"""
Data models for file profiles.
Each scanned file is represented as a FileProfile dataclass.
"""

from dataclasses import dataclass, field
from typing import Optional, List
from datetime import datetime


@dataclass
class VideoMetadata:
    """Video-specific metadata extracted via ffprobe."""
    codec: str = ""
    resolution: str = ""         # e.g., "1920x1080"
    width: int = 0
    height: int = 0
    bitrate: int = 0             # in bits per second
    duration: float = 0.0        # in seconds
    is_raw: bool = False         # uncompressed codec detected


@dataclass
class FileProfile:
    """
    Complete profile of a single file.
    Built progressively: scanner fills metadata, profiler adds entropy/hash,
    video_analyzer adds video_metadata if applicable.
    """
    # ── Identity ──
    path: str = ""
    name: str = ""
    extension: str = ""
    mime_type: str = ""

    # ── Metadata ──
    size: int = 0                          # bytes
    created_time: Optional[datetime] = None
    modified_time: Optional[datetime] = None
    accessed_time: Optional[datetime] = None

    # ── Access Classification ──
    access_tier: str = "COLD"              # HOT | WARM | COLD

    # ── Content Analysis ──
    entropy_score: float = -1.0            # 0.0 (ordered) to 1.0 (random), -1 = not computed
    blake3_hash: str = ""

    # ── Category ──
    file_category: str = "Other"           # Video, Image, Audio, Archive, Document, Code, Other

    # ── Flags ──
    is_video: bool = False
    already_compressed: bool = False        # true for archives, most media formats

    # ── Video-Specific ──
    video_metadata: Optional[VideoMetadata] = None

    # ── Unified Model & FUSE extensions ──
    recipe_json: str = "[]"
    last_action: str = ""
    is_processed_by_ai: bool = False
    last_scan_timestamp: str = ""

    @property
    def size_mb(self) -> float:
        """File size in megabytes."""
        return self.size / (1024 * 1024)

    @property
    def size_human(self) -> str:
        """Human-readable file size."""
        if self.size < 1024:
            return f"{self.size} B"
        elif self.size < 1024 * 1024:
            return f"{self.size / 1024:.1f} KB"
        elif self.size < 1024 * 1024 * 1024:
            return f"{self.size / (1024 * 1024):.1f} MB"
        else:
            return f"{self.size / (1024 * 1024 * 1024):.2f} GB"

    @property
    def compressibility(self) -> str:
        """Human-readable compressibility level based on entropy."""
        if self.entropy_score < 0:
            return "Unknown"
        elif self.entropy_score < 0.5:
            return "High"
        elif self.entropy_score < 0.85:
            return "Medium"
        else:
            return "Low"


@dataclass
class FeatureVector:
    """
    Structured, decision-ready feature vector for a single file.
    Derived from FileProfile data — this is what the decision engine consumes.
    
    Phase 2 output: every raw metric is converted into a categorical signal
    that can drive action selection without further transformation.
    """
    # ── File Identity (for reference) ──
    path: str = ""
    name: str = ""

    # ── Decision Signals ──
    file_type: str = "Other"                  # Video, Image, Audio, Archive, Document, Code, Other
    compressibility: str = "NONE"             # HIGH, MEDIUM, LOW, NONE
    access_frequency: str = "COLD"            # HOT, WARM, COLD
    age_days: int = 0                         # days since file creation
    days_since_access: int = 0                # days since last access
    is_duplicate: bool = False                # has identical copies
    duplicate_count: int = 1                  # total copies (including self)
    size_category: str = "TINY"               # TINY, SMALL, MEDIUM, LARGE, HUGE
    video_redundancy: str = "NONE"            # HIGH, MEDIUM, LOW, NONE (video-only signal)
    already_compressed: bool = False          # file format is pre-compressed

    # ── Raw Values (for reference/debugging) ──
    size_bytes: int = 0
    entropy_score: float = -1.0
    video_bitrate: int = 0
    video_codec: str = ""
    delta_percentage: float = 1.0            # CDC chunk delta compared to parent
    semantic_distance: float = -1.0           # FAISS semantic duplicate L2 distance

    def to_dict(self) -> dict:
        """Serialize to dictionary for storage or JSON export."""
        return {
            "path": self.path,
            "name": self.name,
            "file_type": self.file_type,
            "compressibility": self.compressibility,
            "access_frequency": self.access_frequency,
            "age_days": self.age_days,
            "days_since_access": self.days_since_access,
            "is_duplicate": self.is_duplicate,
            "duplicate_count": self.duplicate_count,
            "size_category": self.size_category,
            "video_redundancy": self.video_redundancy,
            "already_compressed": self.already_compressed,
            "size_bytes": self.size_bytes,
            "entropy_score": self.entropy_score,
            "video_bitrate": self.video_bitrate,
            "video_codec": self.video_codec,
            "delta_percentage": self.delta_percentage,
            "semantic_distance": self.semantic_distance,
        }

    @property
    def signal_summary(self) -> str:
        """One-line summary of key signals for quick display."""
        signals = [
            f"type={self.file_type}",
            f"compress={self.compressibility}",
            f"access={self.access_frequency}",
            f"size={self.size_category}",
        ]
        if self.is_duplicate:
            signals.append(f"dup={self.duplicate_count}x")
        if self.video_redundancy != "NONE":
            signals.append(f"vid_redund={self.video_redundancy}")
        return " | ".join(signals)


@dataclass
class Decision:
    """
    Output of the rule-based decision engine (Phase 3).
    Every decision is fully explainable with reasoning and rule tracing.
    """
    # ── File Reference ──
    path: str = ""
    name: str = ""

    # ── Decision Output ──
    action: str = "KEEP_HOT"           # COMPRESS, ARCHIVE, DEDUPLICATE, KEEP_HOT, RECOMMEND_OPTIMIZE
    confidence: float = 0.0            # 0.0 - 1.0
    confidence_band: str = ""          # HIGH, MEDIUM, LOW
    decision_source: str = "RULE"      # RULE or ML
    is_ml_predicted: bool = False      # True if output is from Phase 2 Classifier
    predicted_strategy: str = ""       # e.g., "fast_compression"
    decision_trace: dict = field(default_factory=dict) # JSON dictionary of exact routing logic
    reasoning: str = ""                # Human-readable explanation
    priority: str = "LOW"              # HIGH, MEDIUM, LOW
    estimated_savings: int = 0         # Bytes potentially recoverable
    rules_triggered: List[str] = field(default_factory=list)

    @property
    def savings_human(self) -> str:
        """Human-readable estimated savings."""
        s = self.estimated_savings
        if s < 1024:
            return f"{s} B"
        elif s < 1024 * 1024:
            return f"{s / 1024:.1f} KB"
        elif s < 1024 * 1024 * 1024:
            return f"{s / (1024 * 1024):.1f} MB"
        else:
            return f"{s / (1024 * 1024 * 1024):.2f} GB"

    def to_dict(self) -> dict:
        """Serialize for export."""
        return {
            "path": self.path,
            "name": self.name,
            "action": self.action,
            "confidence": self.confidence,
            "confidence_band": self.confidence_band,
            "decision_source": self.decision_source,
            "is_ml_predicted": self.is_ml_predicted,
            "predicted_strategy": self.predicted_strategy,
            "decision_trace": self.decision_trace,
            "reasoning": self.reasoning,
            "priority": self.priority,
            "estimated_savings": self.estimated_savings,
            "rules_triggered": self.rules_triggered,
        }


@dataclass
class Insight:
    """
    Human-readable explanation of a decision (Phase 4).
    Transforms raw decisions into presentation-ready,
    auditable insight cards that build user trust.
    """
    # ── File Reference ──
    path: str = ""
    name: str = ""

    # ── Insight Content ──
    headline: str = ""                         # One-line summary
    detail: str = ""                           # 2-3 sentence narrative
    evidence: List[str] = field(default_factory=list)  # Supporting facts
    recommendation: str = ""                   # What user should do
    icon: str = "[*]"                          # Visual category indicator

    # ── Context (from Decision) ──
    action: str = ""
    priority: str = "LOW"
    confidence: float = 0.0
    estimated_savings: int = 0
    rules_triggered: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Serialize for JSON export."""
        return {
            "path": self.path,
            "name": self.name,
            "headline": self.headline,
            "detail": self.detail,
            "evidence": self.evidence,
            "recommendation": self.recommendation,
            "action": self.action,
            "priority": self.priority,
            "confidence": self.confidence,
            "estimated_savings": self.estimated_savings,
            "rules_triggered": self.rules_triggered,
        }


@dataclass
class BenchmarkResult:
    """
    Result of benchmarking one compression strategy on one file.
    
    Phase 1 ML: Multiple BenchmarkResults per file (one per strategy)
    are used to determine the optimal compression approach.
    """
    path: str = ""
    strategy: str = ""              # internal: lz4, zstd_1, zstd_3, zstd_19
    original_size: int = 0          # bytes (of multi-point sample)
    compressed_size: int = 0        # bytes after compression
    compression_ratio: float = 1.0  # compressed / original (lower = better compression)
    compression_time_ms: float = 0.0
    decompression_time_ms: float = 0.0
    space_saved_bytes: int = 0      # original - compressed
    chunk_compression_ratio: float = 1.0  # average CDC chunk compression ratio

    def to_dict(self) -> dict:
        """Serialize for storage."""
        return {
            "path": self.path,
            "strategy": self.strategy,
            "original_size": self.original_size,
            "compressed_size": self.compressed_size,
            "compression_ratio": self.compression_ratio,
            "compression_time_ms": self.compression_time_ms,
            "decompression_time_ms": self.decompression_time_ms,
            "space_saved_bytes": self.space_saved_bytes,
            "chunk_compression_ratio": self.chunk_compression_ratio,
        }


@dataclass
class TrainingRow:
    """
    One row in the ML training dataset.
    
    Phase 1 ML: Combines file features with labeled best compression
    strategy. Includes data_source tracking for the 3-tier hybrid
    data approach (real / synthetic / augmented).
    """
    # ── Features ──
    file_type: str = "Other"
    size_bytes: int = 0
    entropy_score: float = 0.0
    access_frequency: str = "COLD"
    already_compressed: bool = False
    video_bitrate: int = 0
    video_codec: str = ""
    compressibility_delta: float = 1.0  # best compressed/original ratio
    delta_percentage: float = 1.0       # CDC parent similarities
    semantic_distance: float = -1.0     # FAISS semantic duplicate L2 distance

    # ── Label ──
    best_strategy: str = "no_compression"   # model-level label
    best_score: float = 0.0

    # ── Metadata ──
    data_source: str = "real"               # real, synthetic, augmented

    def to_dict(self) -> dict:
        """Serialize for storage / CSV export."""
        return {
            "file_type": self.file_type,
            "size_bytes": self.size_bytes,
            "entropy_score": self.entropy_score,
            "access_frequency": self.access_frequency,
            "already_compressed": self.already_compressed,
            "video_bitrate": self.video_bitrate,
            "video_codec": self.video_codec,
            "compressibility_delta": self.compressibility_delta,
            "delta_percentage": self.delta_percentage,
            "semantic_distance": self.semantic_distance,
            "best_strategy": self.best_strategy,
            "best_score": self.best_score,
            "data_source": self.data_source,
        }
