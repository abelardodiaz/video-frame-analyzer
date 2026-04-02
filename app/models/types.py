"""Pydantic models for the video frame analyzer."""

from pathlib import Path
from pydantic import BaseModel


class VideoMetadata(BaseModel):
    """Metadata extracted from video via ffprobe."""
    path: Path
    duration: float
    width: int
    height: int
    fps: float
    codec: str
    file_size: int
    rotation: int = 0


class VideoContext(BaseModel):
    """Content type classification from sample frames."""
    content_type: str  # gameplay, tutorial, movie, etc.
    description: str
    confidence: float


class FrameInfo(BaseModel):
    """Information about an extracted frame."""
    path: Path
    timestamp: float
    index: int


class FrameAnalysis(BaseModel):
    """Analysis result for a single frame."""
    frame: FrameInfo
    description: str
    key_elements: list[str] = []


class PipelineResult(BaseModel):
    """Result of a pipeline run."""
    output_path: Path
    frames_analyzed: int
    estimated_cost: float
