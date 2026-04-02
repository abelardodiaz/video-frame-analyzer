"""Integration tests for pipeline - dry run, fallback, caching, cost, prerequisites."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.models.types import (
    FrameAnalysis,
    FrameInfo,
    PipelineResult,
    VideoContext,
    VideoMetadata,
)
from app.pipeline import run_pipeline, _build_markdown, _estimate_cost, _check_prerequisites


def _make_metadata(tmp_path):
    video = tmp_path / "test.mp4"
    video.write_bytes(b"\x00" * 1024)
    return VideoMetadata(
        path=video,
        duration=60.0,
        width=1920,
        height=1080,
        fps=30.0,
        codec="h264",
        file_size=1024,
    )


def _make_context():
    return VideoContext(
        content_type="gameplay",
        description="Test game",
        confidence=0.9,
    )


def _make_frames(tmp_path):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir(exist_ok=True)
    f1 = frames_dir / "frame_0001.jpg"
    f1.write_bytes(b"\xff\xd8")
    return [FrameInfo(path=f1, timestamp=5.0, index=0)]


def _make_analyses(tmp_path):
    frames = _make_frames(tmp_path)
    return [
        FrameAnalysis(
            frame=frames[0],
            description="A battle scene",
            key_elements=["player", "arena"],
        )
    ]


# All pipeline tests need to mock _check_prerequisites
PREREQ_PATCH = patch("app.pipeline._check_prerequisites")


class TestPrerequisites:
    """Tests for prerequisite checks."""

    @patch("app.pipeline.shutil.which")
    def test_ffmpeg_missing(self, mock_which):
        """Missing ffmpeg raises RuntimeError."""
        mock_which.side_effect = lambda cmd: None if cmd == "ffmpeg" else "/usr/bin/ffprobe"
        with pytest.raises(RuntimeError, match="ffmpeg not found"):
            _check_prerequisites()

    @patch("app.pipeline.shutil.which")
    def test_ffprobe_missing(self, mock_which):
        """Missing ffprobe raises RuntimeError."""
        mock_which.side_effect = lambda cmd: "/usr/bin/ffmpeg" if cmd == "ffmpeg" else None
        with pytest.raises(RuntimeError, match="ffprobe not found"):
            _check_prerequisites()

    @patch("app.pipeline.shutil.which", return_value="/usr/bin/mock")
    def test_both_present(self, mock_which):
        """Both present does not raise."""
        _check_prerequisites()  # no exception


class TestDryRun:
    """Tests for --dry-run mode."""

    @PREREQ_PATCH
    @patch("app.pipeline.generate_narrative")
    @patch("app.pipeline.analyze_frames")
    @patch("app.pipeline.extract_frames")
    @patch("app.pipeline.detect_context")
    @patch("app.pipeline.probe_video")
    def test_dry_run_skips_ai(
        self, mock_probe, mock_context, mock_extract,
        mock_analyze, mock_narrative, mock_prereq, tmp_path,
    ):
        """Dry run executes Steps 1-3 but skips Steps 4-6."""
        video = tmp_path / "test.mp4"
        video.write_bytes(b"\x00" * 1024)

        mock_probe.return_value = _make_metadata(tmp_path)
        mock_context.return_value = _make_context()
        mock_extract.return_value = _make_frames(tmp_path)

        result = run_pipeline(input_path=video, dry_run=True)

        mock_probe.assert_called_once()
        mock_context.assert_called_once()
        mock_extract.assert_called_once()
        mock_analyze.assert_not_called()
        mock_narrative.assert_not_called()
        assert result is None


class TestNarrativeFallback:
    """Tests for narrative generation fallback."""

    @PREREQ_PATCH
    @patch("app.pipeline.generate_narrative")
    @patch("app.pipeline.analyze_frames")
    @patch("app.pipeline.extract_frames")
    @patch("app.pipeline.detect_context")
    @patch("app.pipeline.probe_video")
    def test_fallback_on_narrative_failure(
        self, mock_probe, mock_context, mock_extract,
        mock_analyze, mock_narrative, mock_prereq, tmp_path,
    ):
        """If narrative fails, output is still generated with fallback text."""
        video = tmp_path / "test.mp4"
        video.write_bytes(b"\x00" * 1024)

        mock_probe.return_value = _make_metadata(tmp_path)
        mock_context.return_value = _make_context()
        mock_extract.return_value = _make_frames(tmp_path)
        mock_analyze.return_value = _make_analyses(tmp_path)
        mock_narrative.side_effect = RuntimeError("API key invalid")

        output_path = tmp_path / "output.md"
        result = run_pipeline(input_path=video, output_path=output_path)

        assert output_path.exists()
        content = output_path.read_text(encoding="utf-8")
        assert "Narrative generation failed" in content
        assert "A battle scene" in content
        assert isinstance(result, PipelineResult)

    @PREREQ_PATCH
    @patch("app.pipeline.generate_narrative")
    @patch("app.pipeline.analyze_frames")
    @patch("app.pipeline.extract_frames")
    @patch("app.pipeline.detect_context")
    @patch("app.pipeline.probe_video")
    def test_normal_pipeline_generates_output(
        self, mock_probe, mock_context, mock_extract,
        mock_analyze, mock_narrative, mock_prereq, tmp_path,
    ):
        """Normal pipeline generates output with narrative."""
        video = tmp_path / "test.mp4"
        video.write_bytes(b"\x00" * 1024)

        mock_probe.return_value = _make_metadata(tmp_path)
        mock_context.return_value = _make_context()
        mock_extract.return_value = _make_frames(tmp_path)
        mock_analyze.return_value = _make_analyses(tmp_path)
        mock_narrative.return_value = "## Summary\n\nA great battle."

        output_path = tmp_path / "output.md"
        result = run_pipeline(input_path=video, output_path=output_path)

        assert output_path.exists()
        content = output_path.read_text(encoding="utf-8")
        assert "A great battle" in content
        assert "# Video Analysis" in content
        assert isinstance(result, PipelineResult)
        assert result.output_path == output_path
        assert result.frames_analyzed == 1
        assert result.estimated_cost > 0


class TestMaxFrames:
    """Tests for --max-frames limiting."""

    @PREREQ_PATCH
    @patch("app.pipeline.generate_narrative")
    @patch("app.pipeline.analyze_frames")
    @patch("app.pipeline.extract_frames")
    @patch("app.pipeline.detect_context")
    @patch("app.pipeline.probe_video")
    def test_max_frames_limits(
        self, mock_probe, mock_context, mock_extract,
        mock_analyze, mock_narrative, mock_prereq, tmp_path,
    ):
        """max_frames truncates frames before analysis."""
        video = tmp_path / "test.mp4"
        video.write_bytes(b"\x00" * 1024)

        mock_probe.return_value = _make_metadata(tmp_path)
        mock_context.return_value = _make_context()

        # Simulate 10 extracted frames
        frames_dir = tmp_path / "many_frames"
        frames_dir.mkdir()
        many_frames = []
        for i in range(10):
            f = frames_dir / f"frame_{i+1:04d}.jpg"
            f.write_bytes(b"\xff\xd8")
            many_frames.append(FrameInfo(path=f, timestamp=float(i), index=i))
        mock_extract.return_value = many_frames

        mock_analyze.return_value = []
        mock_narrative.return_value = "narrative"

        output_path = tmp_path / "output.md"
        run_pipeline(input_path=video, output_path=output_path, max_frames=3)

        # analyze_frames should receive only 3 frames
        call_args = mock_analyze.call_args[0]
        assert len(call_args[0]) == 3


class TestCostEstimation:
    """Tests for cost estimation."""

    def test_estimate_cost_basic(self):
        """Cost estimation returns positive value."""
        cost = _estimate_cost(frame_count=6, batch_size=8)
        assert cost > 0

    def test_estimate_cost_scales_with_frames(self):
        """More frames = higher cost."""
        cost_small = _estimate_cost(frame_count=5, batch_size=8)
        cost_large = _estimate_cost(frame_count=50, batch_size=8)
        assert cost_large > cost_small

    def test_estimate_cost_realistic(self):
        """Cost for 20 frames should be under $0.05."""
        cost = _estimate_cost(frame_count=20, batch_size=8)
        assert cost < 0.05


class TestFrameCaching:
    """Tests for frame caching."""

    @PREREQ_PATCH
    @patch("app.pipeline.generate_narrative")
    @patch("app.pipeline.analyze_frames")
    @patch("app.pipeline.extract_frames")
    @patch("app.pipeline.detect_context")
    @patch("app.pipeline.probe_video")
    def test_uses_cached_frames(
        self, mock_probe, mock_context, mock_extract,
        mock_analyze, mock_narrative, mock_prereq, tmp_path, monkeypatch,
    ):
        """Pipeline uses cached frames instead of re-extracting."""
        video = tmp_path / "test.mp4"
        video.write_bytes(b"\x00" * 1024)

        mock_probe.return_value = _make_metadata(tmp_path)
        mock_context.return_value = _make_context()
        mock_analyze.return_value = []
        mock_narrative.return_value = "narrative"

        # Create cached frames directory
        frames_dir = tmp_path / "output" / f"frames_{video.stem}"
        frames_dir.mkdir(parents=True)
        (frames_dir / "frame_0001.jpg").write_bytes(b"\xff\xd8")
        (frames_dir / "frame_0002.jpg").write_bytes(b"\xff\xd8")

        # Monkeypatch the output path base
        monkeypatch.chdir(tmp_path)

        output_path = tmp_path / "output.md"
        run_pipeline(input_path=video, output_path=output_path)

        # extract_frames should NOT be called (cached)
        mock_extract.assert_not_called()
