"""Narrative generation with Gemini."""

import logging

from google import genai
from google.genai import types
from google.genai.errors import APIError
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from app.config import settings
from app.models.types import FrameAnalysis, VideoContext, VideoMetadata

logger = logging.getLogger(__name__)

NARRATIVE_PROMPT = """You are an expert video analyst tasked with writing a detailed, chronological narrative summary of a video based on frame-by-frame analyses.

<video_metadata>
- Content type: {content_type}
- Context/Description: {description}
- Duration: {duration}
- Resolution: {width}x{height}
- Total frames analyzed: {frame_count}
</video_metadata>

<frame_analyses>
{frame_analyses}
</frame_analyses>

Based EXCLUSIVELY on the <frame_analyses> provided above, write a coherent markdown narrative.

Follow these guidelines:
1. Summarize the video's progression from start to end.
2. Group related frames into logical sections or scenes.
3. Highlight key moments, transitions, and notable elements.
4. Use descriptive language appropriate for a '{content_type}' video.
5. Include timestamps (e.g., [0:15]) when referencing specific moments.
6. DO NOT hallucinate or invent events not explicitly mentioned in the frame descriptions.
7. Use transitional phrases (e.g., "Subsequently", "Later in the video") between scenes.

Output format: Use Markdown with headers (##) for major sections. Do NOT include a main title header (#)."""


def _format_analyses(analyses: list[FrameAnalysis]) -> str:
    """Format frame analyses into text for the prompt."""
    parts = []
    for i, a in enumerate(analyses):
        elements = ", ".join(a.key_elements) if a.key_elements else "none identified"
        parts.append(
            f"Frame {i+1} (timestamp: {a.frame.timestamp:.1f}s):\n"
            f"  Description: {a.description}\n"
            f"  Key elements: {elements}"
        )
    return "\n\n".join(parts)


def _is_transient(exception):
    """Check if a Gemini API error is transient (worth retrying)."""
    if isinstance(exception, APIError):
        return exception.code == 429 or exception.code >= 500
    return False


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(min=2, max=10),
    retry=retry_if_exception(_is_transient),
    before_sleep=before_sleep_log(logger, logging.WARNING),
)
def _call_gemini(client, prompt: str) -> str:
    """Call Gemini API with retry for transient errors."""
    response = client.models.generate_content(
        model="gemini-3.1-pro-preview",
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.7,
            max_output_tokens=4096,
        ),
    )
    return response.text


def generate_narrative(
    metadata: VideoMetadata,
    context: VideoContext,
    analyses: list[FrameAnalysis],
) -> str:
    """Generate coherent markdown narrative from frame analyses using Gemini.

    Combines metadata, context, and frame descriptions into a narrative.
    Returns markdown string.
    """
    if not analyses:
        return "No frames were analyzed. Narrative generation skipped."

    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY not configured. Set it in .env file.")

    client = genai.Client(api_key=settings.gemini_api_key)

    frame_analyses_text = _format_analyses(analyses)

    prompt = NARRATIVE_PROMPT.format(
        content_type=context.content_type,
        description=context.description,
        duration=f"{metadata.duration:.1f}s",
        width=metadata.width,
        height=metadata.height,
        frame_count=len(analyses),
        frame_analyses=frame_analyses_text,
    )

    return _call_gemini(client, prompt)
