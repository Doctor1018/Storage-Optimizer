import os
import time
import json
from datetime import datetime, timezone
from typing import Generator, Set

from storage.models import FileProfile
from core.chunker import Chunker
import config

# Try to import magic for MIME type detection
try:
    import magic
    _MAGIC_AVAILABLE = True
except ImportError:
    _MAGIC_AVAILABLE = False


def _get_mime_type(filepath: str) -> str:
    """Detect MIME type of a file."""
    if _MAGIC_AVAILABLE:
        try:
            return magic.from_file(filepath, mime=True)
        except Exception:
            pass
    # Fallback: guess from extension
    import mimetypes
    mime, _ = mimetypes.guess_type(filepath)
    return mime or "application/octet-stream"


def _classify_access_tier(last_accessed: datetime) -> str:
    """
    Classify a file's access tier based on when it was last accessed.
    HOT  = accessed within last N days (default 7)
    WARM = accessed within last N days (default 30)
    COLD = not accessed in 30+ days
    """
    now = datetime.now()
    delta = (now - last_accessed).days

    if delta <= config.ACCESS_TIER_HOT_DAYS:
        return "HOT"
    elif delta <= config.ACCESS_TIER_WARM_DAYS:
        return "WARM"
    else:
        return "COLD"


def _is_already_compressed(extension: str, mime_type: str) -> bool:
    """
    Determine if a file is likely already compressed
    (archives, most media formats).
    """
    ext = extension.lower()

    # Archives are always compressed
    if ext in config.ARCHIVE_EXTENSIONS:
        return True

    # Most video/audio/image formats use compression
    compressed_media = {
        '.mp4', '.mkv', '.avi', '.mov', '.wmv', '.flv', '.webm', '.m4v',
        '.mp3', '.aac', '.ogg', '.wma', '.m4a', '.opus', '.flac',
        '.jpg', '.jpeg', '.png', '.gif', '.webp', '.heic', '.heif',
    }
    if ext in compressed_media:
        return True

    # Check MIME type as fallback
    if mime_type.startswith(('video/', 'audio/')):
        return True
    if mime_type in ('image/jpeg', 'image/png', 'image/gif', 'image/webp'):
        return True

    return False


def scan_directory(
    target_path: str,
    skip_dirs: Set[str] = None,
) -> Generator[FileProfile, None, None]:
    """
    Walk a directory tree and yield a FileProfile for each file found.
    
    The profiles at this stage contain:
    - Identity (path, name, extension, MIME type)
    - Metadata (size, timestamps)
    - Access tier classification
    - Category and compression flags
    - CDC chunk recipe (recipe_json)
    
    Entropy and hash are NOT computed here (done by profiler).
    
    Args:
        target_path: Root directory to scan
        skip_dirs: Directory names to skip (uses config default if None)
    
    Yields:
        Partially-filled FileProfile objects
    """
    if skip_dirs is None:
        skip_dirs = config.SKIP_DIRECTORIES

    target_path = os.path.abspath(target_path)

    if not os.path.isdir(target_path):
        raise ValueError(f"Target path is not a directory: {target_path}")

    chunker = Chunker()

    for dirpath, dirnames, filenames in os.walk(target_path):
        # Filter out skip directories (modifying dirnames in-place)
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]

        for filename in filenames:
            filepath = os.path.join(dirpath, filename)

            try:
                stat = os.stat(filepath)
            except (OSError, PermissionError):
                # Skip files we can't access
                continue

            # Skip if not a regular file
            if not os.path.isfile(filepath):
                continue

            # Extract basic info
            name = filename
            extension = os.path.splitext(filename)[1].lower()
            size = stat.st_size

            # Timestamps
            created_time = datetime.fromtimestamp(stat.st_ctime)
            modified_time = datetime.fromtimestamp(stat.st_mtime)
            accessed_time = datetime.fromtimestamp(stat.st_atime)

            # MIME type detection
            mime_type = _get_mime_type(filepath)

            # Classification
            access_tier = _classify_access_tier(accessed_time)
            file_category = config.get_file_category(extension)
            is_video = extension in config.VIDEO_EXTENSIONS
            already_compressed = _is_already_compressed(extension, mime_type)

            # Run CDC chunker to get chunk recipe
            recipe_json = "[]"
            if size > 0:
                try:
                    with open(filepath, 'rb') as f:
                        data = f.read()
                    chunks = [c[0] for c in chunker.process_buffer(data)]
                    recipe_json = json.dumps(chunks)
                except Exception:
                    pass

            yield FileProfile(
                path=filepath,
                name=name,
                extension=extension,
                mime_type=mime_type,
                size=size,
                created_time=created_time,
                modified_time=modified_time,
                accessed_time=accessed_time,
                access_tier=access_tier,
                file_category=file_category,
                is_video=is_video,
                already_compressed=already_compressed,
                recipe_json=recipe_json,
            )

