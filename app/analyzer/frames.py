"""Batch frame analysis with Gemini Flash."""

import json
import logging
from itertools import islice

from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.config import settings
from app.models.types import FrameAnalysis, FrameInfo, VideoContext

logger = logging.getLogger(__name__)


class FrameDescription(BaseModel):
    """Internal model for Gemini structured output."""
    frame_index: int
    description: str
    key_elements: list[str] = []


class BatchResponse(BaseModel):
    """Wrapper for Gemini batch response."""
    frames: list[FrameDescription]


ANALYSIS_PROMPT = """You are an expert video analyst. I am providing you a sequential batch of {batch_size} frames from a {content_type} video.
Overall video context: {description}.

For each frame provided, analyze the image and return a structured response containing:
1. The exact 'frame_index' as labeled in the prompt.
2. A concise 'description' of what is happening in this specific frame. Pay attention to changes or movements compared to previous frames.
3. A list of 'key_elements' (objects, text, characters, or UI elements visible).

Ensure your output exactly matches the requested JSON schema and contains exactly {batch_size} items."""


def _chunk(iterable, size):
    """Split an iterable into chunks of given size."""
    it = iter(iterable)
    while True:
        batch = list(islice(it, size))
        if not batch:
            break
        yield batch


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


def _build_batch_parts(
    batch: list[FrameInfo], context: VideoContext,
) -> tuple[list[FrameInfo], list]:
    """Build multimodal parts interleaving text labels with frame images.

    Returns (valid_frames, parts). Skips frames that cannot be read.
    """
    valid_frames = []
    parts = []
    for frame in batch:
        try:
            frame_bytes = frame.path.read_bytes()
        except (OSError, IOError):
            logger.warning("Could not read frame %s, skipping", frame.path)
            continue
        parts.append(
            types.Part.from_text(
                text=f"Frame Index: {len(valid_frames)} (Timestamp: {frame.timestamp:.1f}s)",
            ),
        )
        parts.append(types.Part.from_bytes(data=frame_bytes, mime_type="image/jpeg"))
        valid_frames.append(frame)
    return valid_frames, parts


def _parse_response(
    response, valid_frames: list[FrameInfo],
) -> list[FrameDescription]:
    """Parse Gemini response, with fallback to manual JSON parsing."""
    expected = len(valid_frames)

    # Try parsed first
    if response.parsed is not None:
        descriptions = response.parsed.frames
        if len(descriptions) == expected:
            return descriptions
        logger.warning(
            "Gemini returned %d items, expected %d. Using available items.",
            len(descriptions), expected,
        )
        return descriptions[:expected]

    # Fallback: manual JSON parsing
    try:
        data = json.loads(response.text)
        if isinstance(data, dict) and "frames" in data:
            items = data["frames"]
        elif isinstance(data, list):
            items = data
        else:
            items = [data]

        descriptions = [FrameDescription(**item) for item in items]
        if len(descriptions) != expected:
            logger.warning(
                "Parsed %d items from text, expected %d.",
                len(descriptions), expected,
            )
        return descriptions[:expected]
    except (json.JSONDecodeError, TypeError, ValueError) as e:
        logger.error("Failed to parse Gemini response: %s", e)
        return []


def analyze_frames(
    frames: list[FrameInfo],
    context: VideoContext,
    batch_size: int = 8,
) -> list[FrameAnalysis]:
    """Analyze frames in batches using Gemini Flash.

    Sends frames in batches with context-aware prompts.
    Returns list of frame analysis results.
    """
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY not configured. Set it in .env file.")

    client = genai.Client(api_key=settings.gemini_api_key)
    config = types.GenerateContentConfig(
        temperature=0.2,
        response_mime_type="application/json",
        response_schema=BatchResponse,
    )

    all_analyses = []
    batches = list(_chunk(frames, batch_size))

    for batch_num, batch in enumerate(batches, 1):
        valid_frames, parts = _build_batch_parts(batch, context)
        if not valid_frames:
            logger.warning("Batch %d: no readable frames, skipping", batch_num)
            continue

        prompt = ANALYSIS_PROMPT.format(
            batch_size=len(valid_frames),
            content_type=context.content_type,
            description=context.description,
        )
        parts.append(types.Part.from_text(text=prompt))

        try:
            response = _call_gemini(client, parts, config)
        except Exception:
            logger.error("Batch %d: API call failed, skipping", batch_num)
            continue

        parsed = _parse_response(response, valid_frames)

        for frame, desc in zip(valid_frames, parsed):
            all_analyses.append(FrameAnalysis(
                frame=frame,
                description=desc.description,
                key_elements=desc.key_elements,
            ))

    return all_analyses
