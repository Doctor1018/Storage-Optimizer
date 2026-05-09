"""
Video analyzer — extracts video-specific metadata using ffprobe.
Gracefully handles missing ffprobe installation.
"""

import subprocess
import json
import shutil
from typing import Optional

from storage.models import FileProfile, VideoMetadata
import config


def _is_ffprobe_available() -> bool:
    """Check if ffprobe is available on the system PATH."""
    return shutil.which("ffprobe") is not None


def analyze_video(filepath: str) -> Optional[VideoMetadata]:
    """
    Extract video metadata using ffprobe.
    
    Runs ffprobe in JSON mode on the file and parses codec, resolution,
    bitrate, and duration from the output.
    
    Args:
        filepath: Path to the video file
    
    Returns:
        VideoMetadata object, or None if ffprobe is unavailable / fails
    """
    if not _is_ffprobe_available():
        return None

    try:
        cmd = [
            'ffprobe',
            '-v', 'quiet',
            '-print_format', 'json',
            '-show_format',
            '-show_streams',
            filepath
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,
            creationflags=subprocess.CREATE_NO_WINDOW if hasattr(subprocess, 'CREATE_NO_WINDOW') else 0,
        )

        if result.returncode != 0:
            return None

        data = json.loads(result.stdout)

        # Find the video stream
        video_stream = None
        for stream in data.get('streams', []):
            if stream.get('codec_type') == 'video':
                video_stream = stream
                break

        if video_stream is None:
            return None

        # Extract metadata
        codec = video_stream.get('codec_name', 'unknown')
        width = int(video_stream.get('width', 0))
        height = int(video_stream.get('height', 0))
        resolution = f"{width}x{height}" if width and height else "unknown"

        # Bitrate: try stream level first, then format level
        bitrate = int(video_stream.get('bit_rate', 0))
        if not bitrate:
            format_info = data.get('format', {})
            bitrate = int(format_info.get('bit_rate', 0))

        # Duration: try stream level first, then format level
        duration = float(video_stream.get('duration', 0))
        if not duration:
            format_info = data.get('format', {})
            duration = float(format_info.get('duration', 0))

        # Check if this is a raw/uncompressed codec
        is_raw = codec.lower() in config.RAW_VIDEO_CODECS

        return VideoMetadata(
            codec=codec,
            resolution=resolution,
            width=width,
            height=height,
            bitrate=bitrate,
            duration=duration,
            is_raw=is_raw,
        )

    except (subprocess.TimeoutExpired, json.JSONDecodeError, ValueError, OSError):
        return None


def enrich_video_profile(profile: FileProfile) -> FileProfile:
    """
    If the profile is a video file, add video-specific metadata.
    
    Args:
        profile: FileProfile that may or may not be a video
    
    Returns:
        The same profile, enriched with video metadata if applicable
    """
    if not profile.is_video:
        return profile

    video_meta = analyze_video(profile.path)
    if video_meta:
        profile.video_metadata = video_meta

    return profile
