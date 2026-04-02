"""Tests for ffprobe video metadata extraction."""

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.extractor.probe import probe_video


def _make_ffprobe_output(
    width=1920,
    height=1080,
    codec="h264",
    avg_frame_rate="30/1",
    r_frame_rate="30/1",
    stream_duration="120.5",
    format_duration="120.5",
    side_data_list=None,
):
    """Build a fake ffprobe JSON output."""
    stream = {
        "codec_name": codec,
        "width": width,
        "height": height,
        "avg_frame_rate": avg_frame_rate,
        "r_frame_rate": r_frame_rate,
        "duration": stream_duration,
    }
    if side_data_list is not None:
        stream["side_data_list"] = side_data_list
    return json.dumps({
        "streams": [stream],
        "format": {"duration": format_duration},
    })


@pytest.fixture
def fake_video(tmp_path):
    """Create a fake video file for path validation."""
    f = tmp_path / "test.mp4"
    f.write_bytes(b"\x00" * 1024)
    return f


class TestProbeVideo:
    """Tests for probe_video function."""

    @patch("app.extractor.probe.subprocess.run")
    def test_normal_video(self, mock_run, fake_video):
        mock_run.return_value = MagicMock(
            stdout=_make_ffprobe_output(),
            returncode=0,
        )
        meta = probe_video(fake_video)

        assert meta.width == 1920
        assert meta.height == 1080
        assert meta.fps == 30.0
        assert meta.codec == "h264"
        assert meta.duration == 120.5
        assert meta.rotation == 0
        assert meta.file_size == 1024
        assert meta.path == fake_video

    @patch("app.extractor.probe.subprocess.run")
    def test_video_with_rotation(self, mock_run, fake_video):
        mock_run.return_value = MagicMock(
            stdout=_make_ffprobe_output(
                width=1080,
                height=1920,
                side_data_list=[{"rotation": 90}],
            ),
            returncode=0,
        )
        meta = probe_video(fake_video)

        assert meta.rotation == 90
        assert meta.width == 1080
        assert meta.height == 1920

    @patch("app.extractor.probe.subprocess.run")
    def test_fps_zero_fallback(self, mock_run, fake_video):
        mock_run.return_value = MagicMock(
            stdout=_make_ffprobe_output(
                avg_frame_rate="0/0",
                r_frame_rate="24000/1001",
            ),
            returncode=0,
        )
        meta = probe_video(fake_video)

        assert abs(meta.fps - 23.976) < 0.01

    @patch("app.extractor.probe.subprocess.run")
    def test_fps_both_zero(self, mock_run, fake_video):
        mock_run.return_value = MagicMock(
            stdout=_make_ffprobe_output(
                avg_frame_rate="0/0",
                r_frame_rate="0/0",
            ),
            returncode=0,
        )
        meta = probe_video(fake_video)

        assert meta.fps == 0.0

    def test_file_not_found(self, tmp_path):
        nonexistent = tmp_path / "nonexistent.mp4"
        with pytest.raises(FileNotFoundError, match="Video file not found"):
            probe_video(nonexistent)

    @patch("app.extractor.probe.subprocess.run")
    def test_ffprobe_not_installed(self, mock_run, fake_video):
        mock_run.side_effect = FileNotFoundError()
        with pytest.raises(RuntimeError, match="ffprobe not found"):
            probe_video(fake_video)

    @patch("app.extractor.probe.subprocess.run")
    def test_ffprobe_timeout(self, mock_run, fake_video):
        mock_run.side_effect = subprocess.TimeoutExpired(cmd="ffprobe", timeout=30)
        with pytest.raises(RuntimeError, match="timed out"):
            probe_video(fake_video)

    @patch("app.extractor.probe.subprocess.run")
    def test_ffprobe_error(self, mock_run, fake_video):
        mock_run.side_effect = subprocess.CalledProcessError(
            returncode=1, cmd="ffprobe", stderr="Invalid data"
        )
        with pytest.raises(RuntimeError, match="ffprobe failed"):
            probe_video(fake_video)

    @patch("app.extractor.probe.subprocess.run")
    def test_duration_fallback_to_format(self, mock_run, fake_video):
        mock_run.return_value = MagicMock(
            stdout=_make_ffprobe_output(
                stream_duration=None,
                format_duration="300.0",
            ),
            returncode=0,
        )
        meta = probe_video(fake_video)

        assert meta.duration == 300.0
