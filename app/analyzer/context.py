"""Content type detection using Gemini Flash."""

import json
import subprocess
from pathlib import Path

from google import genai
from google.genai import types
from google.genai.errors import APIError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.config import settings
from app.models.types import VideoContext

CLASSIFICATION_PROMPT = """Analyze these 3 frames sampled from a video (beginning, middle, end).
Determine:
1. content_type: one of [gameplay, movie, tutorial, vlog, presentation, sports, other]
2. description: specific context (game name, software shown, topic, etc.)
3. confidence: 0.0 to 1.0"""


def _extract_sample_frame(video_path: Path, timestamp: float) -> bytes:
    """Extract a single frame at given timestamp to memory as JPEG bytes."""
    cmd = [
        "ffmpeg",
        "-ss", str(timestamp),
        "-i", str(video_path),
        "-vframes", "1",
        "-vf", "scale=768:-1",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-q:v", "2",
        "-",
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, check=True, timeout=30,
        )
    except FileNotFoundError:
        raise RuntimeError("ffmpeg not found. Install it: sudo apt install ffmpeg")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg failed extracting sample frame: {e.stderr[:200]}")
    except subprocess.TimeoutExpired:
        raise RuntimeError("ffmpeg timed out extracting sample frame")

    if not result.stdout:
        raise RuntimeError(
            f"ffmpeg produced no output for frame at {timestamp:.1f}s"
        )
    return result.stdout


def _is_transient(exception):
    """Check if a Gemini API error is transient (worth retrying)."""
    if isinstance(exception, APIError):
        return exception.code == 429 or exception.code >= 500
    return False


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(min=2, max=10),
    retry=retry_if_exception(_is_transient),
)
def _call_gemini(client, parts, config):
    """Call Gemini API with retry for transient errors."""
    return client.models.generate_content(
        model="gemini-2.0-flash",
        contents=parts,
        config=config,
    )


def detect_context(video_path: Path, duration: float) -> VideoContext:
    """Detect video content type by analyzing 3 sample frames with Gemini Flash.

    Samples frames at 10%, 50%, and 90% of video duration.
    Returns content classification (gameplay, tutorial, movie, etc.).
    """
    if not settings.gemini_api_key:
        raise RuntimeError(
            "GEMINI_API_KEY not configured. Set it in .env file."
        )

    # Extract 3 sample frames at 10%, 50%, 90% of duration
    percentages = [0.10, 0.50, 0.90]
    timestamps = [duration * p for p in percentages]
    labels = [
        "Frame 1 (beginning of video, 10%):",
        "Frame 2 (middle of video, 50%):",
        "Frame 3 (end of video, 90%):",
    ]

    frames_bytes = []
    for ts in timestamps:
        frames_bytes.append(_extract_sample_frame(video_path, ts))

    # Build multimodal parts: interleave text labels with frame images
    parts = []
    for label, frame_data in zip(labels, frames_bytes):
        parts.append(types.Part.from_text(text=label))
        parts.append(types.Part.from_bytes(data=frame_data, mime_type="image/jpeg"))
    parts.append(types.Part.from_text(text=CLASSIFICATION_PROMPT))

    # Configure structured output
    config = types.GenerateContentConfig(
        temperature=0.2,
        response_mime_type="application/json",
        response_schema=VideoContext,
    )

    client = genai.Client(api_key=settings.gemini_api_key)
    response = _call_gemini(client, parts, config)

    # Try parsed first, fallback to manual JSON parsing
    if response.parsed is not None:
        return response.parsed

    # Fallback: parse response.text manually
    try:
        data = json.loads(response.text)
        return VideoContext(**data)
    except (json.JSONDecodeError, TypeError, ValueError) as e:
        raise RuntimeError(
            f"Failed to parse Gemini response: {e}. Raw: {response.text[:200]}"
        )
