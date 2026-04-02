"""Tests for pipeline output helpers."""

from pathlib import Path

from app.models.types import FrameAnalysis, FrameInfo, VideoContext, VideoMetadata
from app.pipeline import _build_markdown, _format_duration


class TestBuildMarkdown:
    """Tests for _build_markdown function."""

    def _make_fixtures(self, rotation=0):
        metadata = VideoMetadata(
            path=Path("/tmp/test.mp4"),
            duration=238.0,
            width=1920,
            height=1080,
            fps=30.0,
            codec="h264",
            file_size=50_000_000,
            rotation=rotation,
        )
        context = VideoContext(
            content_type="gameplay",
            description="Clash Royale",
            confidence=0.95,
        )
        analyses = [
            FrameAnalysis(
                frame=FrameInfo(path=Path("/tmp/f1.jpg"), timestamp=5.0, index=0),
                description="Battle start",
                key_elements=["player"],
            ),
        ]
        return metadata, context, analyses

    def test_markdown_contains_metadata(self):
        """Output includes metadata section with all fields."""
        metadata, context, analyses = self._make_fixtures()
        narrative = "## Summary\n\nThe video shows a battle."
        input_path = Path("test.mp4")

        result = _build_markdown(metadata, context, analyses, narrative, input_path)

        assert "# Video Analysis: test.mp4" in result
        assert "## Metadata" in result
        assert "3:58" in result  # 238s
        assert "1920x1080" in result
        assert "30.0" in result
        assert "h264" in result
        assert "gameplay" in result
        assert "Clash Royale" in result
        assert "1" in result  # frames analyzed
        assert "## Summary" in result

    def test_rotation_swaps_dimensions(self):
        """Rotation of 90 degrees swaps width and height."""
        metadata, context, analyses = self._make_fixtures(rotation=90)
        narrative = "narrative"

        result = _build_markdown(metadata, context, analyses, narrative, Path("v.mp4"))

        assert "1080x1920" in result

    def test_no_rotation(self):
        """No rotation keeps original dimensions."""
        metadata, context, analyses = self._make_fixtures(rotation=0)
        narrative = "narrative"

        result = _build_markdown(metadata, context, analyses, narrative, Path("v.mp4"))

        assert "1920x1080" in result

    def test_ends_with_newline(self):
        """Output ends with newline."""
        metadata, context, analyses = self._make_fixtures()
        result = _build_markdown(metadata, context, analyses, "text", Path("v.mp4"))
        assert result.endswith("\n")


class TestFormatDuration:
    """Tests for _format_duration helper."""

    def test_minutes_seconds(self):
        assert _format_duration(238.0) == "3:58"

    def test_hours(self):
        assert _format_duration(3661.0) == "1:01:01"

    def test_zero(self):
        assert _format_duration(0) == "0:00"
