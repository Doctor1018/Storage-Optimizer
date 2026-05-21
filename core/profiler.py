import os
import math
import json
from collections import Counter
from typing import Optional

import blake3

from storage.models import FileProfile
from core.chunker import Chunker
import config


def compute_entropy(filepath: str) -> float:
    """
    Compute Shannon entropy of a file using sampled byte blocks.
    
    Instead of reading the entire file (which could be GBs), we sample
    3 blocks: beginning, middle, and end of the file. This gives a
    reliable entropy estimate with minimal I/O.
    
    Returns:
        Normalized entropy score between 0.0 (highly ordered/compressible)
        and 1.0 (random/incompressible). Returns -1.0 on error.
    """
    try:
        file_size = os.path.getsize(filepath)
        if file_size == 0:
            return 0.0

        sample_size = config.ENTROPY_SAMPLE_SIZE
        samples = bytearray()

        with open(filepath, 'rb') as f:
            # Sample 1: Beginning of file
            samples.extend(f.read(sample_size))

            if file_size > sample_size * 2:
                # Sample 2: Middle of file
                mid_offset = max(0, (file_size // 2) - (sample_size // 2))
                f.seek(mid_offset)
                samples.extend(f.read(sample_size))

                # Sample 3: End of file
                end_offset = max(0, file_size - sample_size)
                f.seek(end_offset)
                samples.extend(f.read(sample_size))

        if not samples:
            return 0.0

        # Shannon entropy calculation
        byte_counts = Counter(samples)
        total = len(samples)
        entropy = 0.0

        for count in byte_counts.values():
            if count > 0:
                probability = count / total
                entropy -= probability * math.log2(probability)

        # Normalize to 0.0 - 1.0 (max entropy for bytes = 8 bits)
        normalized_entropy = entropy / 8.0
        return round(min(normalized_entropy, 1.0), 4)

    except (OSError, PermissionError):
        return -1.0


def compute_hash(filepath: str) -> str:
    """
    Compute BLAKE3 hash of a file for exact duplicate detection.
    
    BLAKE3 is ~3x faster than SHA-256 while being cryptographically secure.
    For very large files, reads in 64KB chunks to avoid memory issues.
    
    Returns:
        Hex-encoded BLAKE3 hash string, or empty string on error.
    """
    try:
        file_size = os.path.getsize(filepath)
        if file_size == 0:
            return blake3.blake3(b"").hexdigest()

        hasher = blake3.blake3()
        chunk_size = 65536  # 64KB chunks

        with open(filepath, 'rb') as f:
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                hasher.update(chunk)

        return hasher.hexdigest()

    except (OSError, PermissionError):
        return ""


def enrich_profile(profile: FileProfile) -> FileProfile:
    """
    Take a partially-filled FileProfile (from scanner) and add
    entropy score, BLAKE3 hash, and CDC chunk recipe.
    
    Args:
        profile: FileProfile with metadata already filled
    
    Returns:
        The same profile object, now enriched with entropy, hash, and CDC recipe
    """
    # Compute entropy
    profile.entropy_score = compute_entropy(profile.path)

    # Compute hash
    profile.blake3_hash = compute_hash(profile.path)

    # Compute CDC chunk recipe if empty
    if not getattr(profile, 'recipe_json', '') or profile.recipe_json == '[]':
        try:
            file_size = os.path.getsize(profile.path)
            if file_size > 0:
                with open(profile.path, 'rb') as f:
                    data = f.read()
                chunker = Chunker()
                chunks = [c[0] for c in chunker.process_buffer(data)]
                profile.recipe_json = json.dumps(chunks)
        except Exception:
            pass

    return profile
