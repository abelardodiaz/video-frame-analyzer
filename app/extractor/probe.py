"""ffprobe wrapper for video metadata extraction."""

import json
import subprocess
from pathlib import Path

from app.models.types import VideoMetadata


def _parse_fps(rate_str: str) -> float:
    """Parse a fractional frame rate string like '30/1' or '30000/1001'."""
    if not rate_str:
        return 0.0
    parts = rate_str.split("/")
    if len(parts) == 2:
        num, den = int(parts[0]), int(parts[1])
        return num / den if den != 0 else 0.0
    try:
        return float(rate_str)
    except (ValueError, TypeError):
        return 0.0


def probe_video(video_path: Path) -> VideoMetadata:
    """Extract video metadata using ffprobe.

    Returns VideoMetadata with parsed fields.
    """
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-select_streams", "v:0",
        "-show_entries",
        "format=duration:stream=codec_name,width,height,avg_frame_rate,r_frame_rate,duration:stream_side_data=rotation",
        str(video_path),
    ]

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=30, check=True
        )
    except FileNotFoundError:
        raise RuntimeError(
            "ffprobe not found. Install FFmpeg: sudo apt install ffmpeg"
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError("ffprobe timed out (>30s)")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffprobe failed: {e.stderr}")

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        raise RuntimeError("ffprobe returned invalid JSON")

    streams = data.get("streams", [])
    fmt = data.get("format", {})

    if not streams:
        raise RuntimeError("No video stream found in file")

    stream = streams[0]

    # FPS: prefer avg_frame_rate, fallback to r_frame_rate
    fps = _parse_fps(stream.get("avg_frame_rate", ""))
    if fps == 0.0:
        fps = _parse_fps(stream.get("r_frame_rate", ""))

    # Duration: stream first, then format
    duration = 0.0
    for src in [stream.get("duration"), fmt.get("duration")]:
        if src is not None:
            try:
                duration = float(src)
                break
            except (ValueError, TypeError):
                continue

    # Rotation from side_data_list
    rotation = 0
    for side_data in stream.get("side_data_list", []):
        if "rotation" in side_data:
            try:
                rotation = int(side_data["rotation"])
            except (ValueError, TypeError):
                pass
            break

    # File size from filesystem
    file_size = video_path.stat().st_size

    return VideoMetadata(
        path=video_path,
        duration=duration,
        width=stream.get("width", 0),
        height=stream.get("height", 0),
        fps=round(fps, 3),
        codec=stream.get("codec_name", "unknown"),
        file_size=file_size,
        rotation=rotation,
    )
