"""
Compression Benchmarker — Phase 1 ML: Data Collection.

Benchmarks multiple compression strategies on file samples to generate
ground-truth training data. Uses multi-point sampling (beginning, middle,
end) for representative compression estimates.

Strategies tested:
    - LZ4:     Fast compression (level 0)
    - zstd_1:  Zstandard fast (level 1)
    - zstd_3:  Zstandard balanced (level 3)
    - zstd_19: Zstandard maximum (level 19)

Each file produces 4 BenchmarkResult objects (one per strategy).
Files flagged as already-compressed are skipped with a "none" result.
"""

import os
import time
from typing import List, Optional

import config
from storage.models import FileProfile, BenchmarkResult

# ─────────────────────────────────────────────
# Compression Library Imports (graceful fallback)
# ─────────────────────────────────────────────

try:
    import lz4.frame
    _LZ4_AVAILABLE = True
except ImportError:
    _LZ4_AVAILABLE = False

try:
    import zstandard
    _ZSTD_AVAILABLE = True
except ImportError:
    _ZSTD_AVAILABLE = False


def check_dependencies() -> dict:
    """Check which compression libraries are available."""
    return {
        "lz4": _LZ4_AVAILABLE,
        "zstandard": _ZSTD_AVAILABLE,
    }


# ─────────────────────────────────────────────
# Multi-Point File Sampling
# ─────────────────────────────────────────────

def _sample_file(filepath: str) -> bytes:
    """
    Read 3 representative chunks from a file: beginning, middle, end.
    
    This avoids the naive first-N-bytes approach which can be misleading:
    - Log files: headers differ from body
    - Videos: metadata headers vs actual frames
    - Archives: manifest differs from compressed payload
    
    Returns combined sample bytes.
    """
    try:
        file_size = os.path.getsize(filepath)
        if file_size == 0:
            return b""

        chunk_size = config.BENCHMARK_CHUNK_SIZE
        samples = bytearray()

        with open(filepath, 'rb') as f:
            # Chunk 1: Beginning
            samples.extend(f.read(chunk_size))

            if file_size > chunk_size * 2:
                # Chunk 2: Middle
                mid_offset = max(0, (file_size // 2) - (chunk_size // 2))
                f.seek(mid_offset)
                samples.extend(f.read(chunk_size))

                # Chunk 3: End
                end_offset = max(0, file_size - chunk_size)
                f.seek(end_offset)
                samples.extend(f.read(chunk_size))

        return bytes(samples)

    except (OSError, PermissionError):
        return b""


# ─────────────────────────────────────────────
# Already-Compressed Detection (Dual Check)
# ─────────────────────────────────────────────

def _is_already_compressed(profile: FileProfile) -> bool:
    """
    Dual check for pre-compressed files:
    1. Extension-based (from existing scanner logic via profile.already_compressed)
    2. Entropy-based (normalized entropy > 0.9375 = raw entropy > 7.5/8)
    
    Files passing either check skip benchmarking entirely.
    """
    # Check 1: Extension-based flag from scanner
    if profile.already_compressed:
        return True

    # Check 2: High entropy indicates already-compressed/random data
    if profile.entropy_score >= config.ALREADY_COMPRESSED_ENTROPY:
        return True

    return False


# ─────────────────────────────────────────────
# Individual Strategy Benchmarks
# ─────────────────────────────────────────────

def _benchmark_lz4(data: bytes) -> tuple:
    """
    Compress with LZ4 frame format.
    Returns (compressed_bytes, comp_time_ms, decomp_time_ms).
    """
    if not _LZ4_AVAILABLE:
        return None, 0.0, 0.0

    # Compress
    start = time.perf_counter()
    compressed = lz4.frame.compress(data)
    comp_time = (time.perf_counter() - start) * 1000

    # Decompress (verify + measure)
    start = time.perf_counter()
    lz4.frame.decompress(compressed)
    decomp_time = (time.perf_counter() - start) * 1000

    return compressed, comp_time, decomp_time


def _benchmark_zstd(data: bytes, level: int) -> tuple:
    """
    Compress with Zstandard at specified level.
    Returns (compressed_bytes, comp_time_ms, decomp_time_ms).
    """
    if not _ZSTD_AVAILABLE:
        return None, 0.0, 0.0

    compressor = zstandard.ZstdCompressor(level=level)
    decompressor = zstandard.ZstdDecompressor()

    # Compress
    start = time.perf_counter()
    compressed = compressor.compress(data)
    comp_time = (time.perf_counter() - start) * 1000

    # Decompress (verify + measure)
    start = time.perf_counter()
    decompressor.decompress(compressed)
    decomp_time = (time.perf_counter() - start) * 1000

    return compressed, comp_time, decomp_time


from core.chunker import Chunker


def _run_chunk_benchmark(data: bytes, lib: str, level: int) -> float:
    """
    Split data into CDC chunks and return the average chunk compression ratio.
    """
    chunker = Chunker()
    chunks = list(chunker.process_buffer(data))
    if not chunks:
        return 1.0
    
    total_original_size = sum(len(block) for _, block in chunks)
    if total_original_size == 0:
        return 1.0
        
    total_compressed_size = 0
    for _, block in chunks:
        if lib == "lz4":
            compressed, _, _ = _benchmark_lz4(block)
        elif lib == "zstandard":
            compressed, _, _ = _benchmark_zstd(block, level)
        else:
            compressed = None
            
        if compressed is not None:
            total_compressed_size += len(compressed)
        else:
            total_compressed_size += len(block)
            
    return total_compressed_size / total_original_size


def _run_single_benchmark(
    data: bytes,
    strategy: str,
    params: dict,
    filepath: str,
) -> Optional[BenchmarkResult]:
    """
    Run a single compression strategy on data sample.
    Returns BenchmarkResult or None if library unavailable.
    """
    lib = params["lib"]
    level = params["level"]
    original_size = len(data)

    if lib == "lz4":
        compressed, comp_time, decomp_time = _benchmark_lz4(data)
    elif lib == "zstandard":
        compressed, comp_time, decomp_time = _benchmark_zstd(data, level)
    else:
        return None

    if compressed is None:
        return None

    compressed_size = len(compressed)
    space_saved = original_size - compressed_size

    # Benchmark CDC chunks
    chunk_ratio = _run_chunk_benchmark(data, lib, level)

    return BenchmarkResult(
        path=filepath,
        strategy=strategy,
        original_size=original_size,
        compressed_size=compressed_size,
        compression_ratio=compressed_size / original_size if original_size > 0 else 1.0,
        compression_time_ms=round(comp_time, 4),
        decompression_time_ms=round(decomp_time, 4),
        space_saved_bytes=max(0, space_saved),
        chunk_compression_ratio=round(chunk_ratio, 4),
    )


# ─────────────────────────────────────────────
# Main Benchmark Entry Point
# ─────────────────────────────────────────────

def benchmark_file(profile: FileProfile) -> List[BenchmarkResult]:
    """
    Benchmark all compression strategies on a single file.
    
    Pipeline:
    1. Check if file is worth benchmarking (size, already-compressed)
    2. Sample file with multi-point strategy (beginning, middle, end)
    3. Run each compression strategy on the sample
    4. Return list of BenchmarkResult objects
    
    Args:
        profile: FileProfile with entropy_score and already_compressed set
    
    Returns:
        List of BenchmarkResult (one per strategy), or a single
        "none" result for already-compressed files.
    """
    # Skip tiny files
    if profile.size < config.MIN_BENCHMARK_SIZE:
        return []

    # Skip already-compressed files (dual check)
    if _is_already_compressed(profile):
        return [BenchmarkResult(
            path=profile.path,
            strategy="none",
            original_size=profile.size,
            compressed_size=profile.size,
            compression_ratio=1.0,
            compression_time_ms=0.0,
            decompression_time_ms=0.0,
            space_saved_bytes=0,
            chunk_compression_ratio=1.0,
        )]

    # Multi-point sampling
    sample = _sample_file(profile.path)
    if not sample:
        return []

    # Benchmark each strategy
    results = []
    for strategy, params in config.BENCHMARK_STRATEGIES.items():
        result = _run_single_benchmark(sample, strategy, params, profile.path)
        if result:
            results.append(result)

    return results


def benchmark_batch(
    profiles: List[FileProfile],
    progress_callback=None,
) -> List[BenchmarkResult]:
    """
    Benchmark all files in a batch.
    
    Args:
        profiles: List of FileProfiles (must be enriched with entropy)
        progress_callback: Optional callable(index, total) for progress updates
    
    Returns:
        Flat list of all BenchmarkResults across all files
    """
    all_results = []
    total = len(profiles)

    for i, profile in enumerate(profiles):
        results = benchmark_file(profile)
        all_results.extend(results)

        if progress_callback:
            progress_callback(i + 1, total)

    return all_results
