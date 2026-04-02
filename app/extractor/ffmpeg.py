"""FFmpeg scene detection and frame extraction."""

import re
import subprocess
from pathlib import Path

from app.models.types import FrameInfo

pts_pattern = re.compile(r'pts_time:([0-9.]+)')

RETRY_THRESHOLDS = [0.1, 0.05]
MIN_THRESHOLD = 0.05


def extract_frames(
    video_path: Path,
    output_dir: Path,
    threshold: float = 0.2,
    scale_width: int = 768,
    duration: float = 0.0,
) -> list[FrameInfo]:
    """Extract frames from video using FFmpeg scene detection.

    Returns list of FrameInfo with path, timestamp, and index.
    """
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    timeout = max(duration * 4, 120) if duration > 0 else 120

    # Try with given threshold, retry with lower if 0 frames
    thresholds_to_try = [threshold]
    for t in RETRY_THRESHOLDS:
        if t < threshold:
            thresholds_to_try.append(t)

    for current_threshold in thresholds_to_try:
        # Clean output dir before each attempt
        for old_frame in output_dir.glob("frame_*.jpg"):
            old_frame.unlink()

        frames = _run_ffmpeg(
            video_path, output_dir, current_threshold, scale_width, timeout
        )

        if frames:
            return frames

    return []


def _run_ffmpeg(
    video_path: Path,
    output_dir: Path,
    threshold: float,
    scale_width: int,
    timeout: float,
) -> list[FrameInfo]:
    """Run ffmpeg and parse output to build FrameInfo list."""
    vf = (
        f"select='gt(scene,{threshold})',"
        f"showinfo,"
        f"scale={scale_width}:-1"
    )
    cmd = [
        "ffmpeg",
        "-i", str(video_path),
        "-vf", vf,
        "-fps_mode", "vfr",
        "-q:v", "2",
        str(output_dir / "frame_%04d.jpg"),
    ]

    try:
        process = subprocess.Popen(
            cmd,
            stderr=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            text=True,
        )
    except FileNotFoundError:
        raise RuntimeError(
            "ffmpeg not found. Install it: sudo apt install ffmpeg"
        )

    timestamps = []
    try:
        for line in process.stderr:
            match = pts_pattern.search(line)
            if match:
                timestamps.append(float(match.group(1)))

        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        raise RuntimeError(
            f"ffmpeg timed out after {timeout:.0f}s"
        )

    if process.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed with return code {process.returncode}"
        )

    # Build FrameInfo list: frame_0001.jpg matches timestamps[0], etc.
    frames = []
    for i, ts in enumerate(timestamps):
        frame_path = output_dir / f"frame_{i + 1:04d}.jpg"
        if frame_path.is_file():
            frames.append(FrameInfo(
                path=frame_path,
                timestamp=ts,
                index=i,
            ))

    return frames
