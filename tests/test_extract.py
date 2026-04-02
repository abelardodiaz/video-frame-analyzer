"""Tests for FFmpeg frame extraction."""

import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

from app.extractor.ffmpeg import extract_frames


def _make_showinfo_lines(timestamps):
    """Build fake stderr lines with pts_time entries."""
    lines = []
    for i, ts in enumerate(timestamps):
        lines.append(
            f"[Parsed_showinfo_1 @ 0x1234] n:{i:4d} pts:{int(ts*1000):8d} "
            f"pts_time:{ts:.6f} fmt:yuv420p sar:1/1\n"
        )
    return lines


def _create_fake_frames(output_dir, count):
    """Create fake frame_NNNN.jpg files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for i in range(1, count + 1):
        (output_dir / f"frame_{i:04d}.jpg").write_bytes(b"\xff\xd8\xff")


@pytest.fixture
def fake_video(tmp_path):
    """Create a fake video file for path validation."""
    f = tmp_path / "test.mp4"
    f.write_bytes(b"\x00" * 1024)
    return f


class TestExtractFrames:
    """Tests for extract_frames function."""

    @patch("app.extractor.ffmpeg.subprocess.Popen")
    def test_normal_extraction(self, mock_popen, fake_video, tmp_path):
        timestamps = [1.5, 5.2, 12.8]
        output_dir = tmp_path / "frames"

        def popen_side_effect(*args, **kwargs):
            # Create fake frames when "ffmpeg" runs (after cleanup)
            _create_fake_frames(output_dir, len(timestamps))
            mock_proc = MagicMock()
            mock_proc.stderr = iter(_make_showinfo_lines(timestamps))
            mock_proc.returncode = 0
            mock_proc.wait.return_value = None
            return mock_proc

        mock_popen.side_effect = popen_side_effect

        frames = extract_frames(fake_video, output_dir, threshold=0.2)

        assert len(frames) == 3
        assert frames[0].timestamp == pytest.approx(1.5)
        assert frames[1].timestamp == pytest.approx(5.2)
        assert frames[2].timestamp == pytest.approx(12.8)
        assert frames[0].index == 0
        assert frames[1].index == 1
        assert frames[2].index == 2
        assert frames[0].path == output_dir / "frame_0001.jpg"
        assert frames[2].path == output_dir / "frame_0003.jpg"

    @patch("app.extractor.ffmpeg.subprocess.Popen")
    def test_retry_lower_threshold(self, mock_popen, fake_video, tmp_path):
        """0 frames at 0.2 -> retry at 0.1 -> gets frames."""
        output_dir = tmp_path / "frames"
        timestamps = [3.0, 7.0]

        call_count = 0

        def popen_side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            mock_proc = MagicMock()
            if call_count == 1:
                # First call: 0 frames
                mock_proc.stderr = iter([])
                mock_proc.returncode = 0
            else:
                # Second call: frames found
                _create_fake_frames(output_dir, len(timestamps))
                mock_proc.stderr = iter(_make_showinfo_lines(timestamps))
                mock_proc.returncode = 0
            mock_proc.wait.return_value = None
            return mock_proc

        mock_popen.side_effect = popen_side_effect

        frames = extract_frames(fake_video, output_dir, threshold=0.2)

        assert len(frames) == 2
        assert call_count == 2
        # Verify second call used lower threshold
        second_call_args = mock_popen.call_args_list[1][0][0]
        vf_arg = second_call_args[second_call_args.index("-vf") + 1]
        assert "0.1" in vf_arg

    @patch("app.extractor.ffmpeg.subprocess.Popen")
    def test_ffmpeg_not_installed(self, mock_popen, fake_video, tmp_path):
        mock_popen.side_effect = FileNotFoundError()
        output_dir = tmp_path / "frames"

        with pytest.raises(RuntimeError, match="ffmpeg not found"):
            extract_frames(fake_video, output_dir)

    @patch("app.extractor.ffmpeg.subprocess.Popen")
    def test_timeout(self, mock_popen, fake_video, tmp_path):
        output_dir = tmp_path / "frames"

        mock_proc = MagicMock()
        mock_proc.stderr = iter([])
        # First wait(timeout=...) raises, second wait() after kill succeeds
        mock_proc.wait.side_effect = [
            subprocess.TimeoutExpired(cmd="ffmpeg", timeout=120),
            None,
        ]
        mock_proc.kill.return_value = None
        mock_popen.return_value = mock_proc

        with pytest.raises(RuntimeError, match="timed out"):
            extract_frames(fake_video, output_dir)

    @patch("app.extractor.ffmpeg.subprocess.Popen")
    def test_ffmpeg_error_returncode(self, mock_popen, fake_video, tmp_path):
        output_dir = tmp_path / "frames"

        mock_proc = MagicMock()
        mock_proc.stderr = iter([])
        mock_proc.returncode = 1
        mock_proc.wait.return_value = None
        mock_popen.return_value = mock_proc

        with pytest.raises(RuntimeError, match="ffmpeg failed"):
            extract_frames(fake_video, output_dir)

    def test_file_not_found(self, tmp_path):
        nonexistent = tmp_path / "nonexistent.mp4"
        output_dir = tmp_path / "frames"

        with pytest.raises(FileNotFoundError, match="Video file not found"):
            extract_frames(nonexistent, output_dir)

    @patch("app.extractor.ffmpeg.subprocess.Popen")
    def test_frame_timestamp_mapping(self, mock_popen, fake_video, tmp_path):
        """Verify correct mapping: frame_0001.jpg <-> first pts_time."""
        output_dir = tmp_path / "frames"
        timestamps = [0.0, 10.5, 25.333, 60.0, 120.75]

        def popen_side_effect(*args, **kwargs):
            _create_fake_frames(output_dir, len(timestamps))
            mock_proc = MagicMock()
            mock_proc.stderr = iter(_make_showinfo_lines(timestamps))
            mock_proc.returncode = 0
            mock_proc.wait.return_value = None
            return mock_proc

        mock_popen.side_effect = popen_side_effect

        frames = extract_frames(fake_video, output_dir)

        assert len(frames) == 5
        for i, frame in enumerate(frames):
            assert frame.path.name == f"frame_{i + 1:04d}.jpg"
            assert frame.timestamp == pytest.approx(timestamps[i])
            assert frame.index == i
