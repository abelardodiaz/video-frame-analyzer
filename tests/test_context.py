"""Tests for context detection with Gemini Flash."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.analyzer.context import detect_context, _extract_sample_frame
from app.models.types import VideoContext


FAKE_JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 100


@pytest.fixture
def fake_video(tmp_path):
    """Create a fake video file."""
    f = tmp_path / "test.mp4"
    f.write_bytes(b"\x00" * 1024)
    return f


def _mock_subprocess_run(cmd, **kwargs):
    """Mock subprocess.run returning fake JPEG bytes."""
    mock_result = MagicMock()
    mock_result.stdout = FAKE_JPEG
    mock_result.stderr = b""
    mock_result.returncode = 0
    return mock_result


class TestDetectContext:
    """Tests for detect_context function."""

    @patch("app.analyzer.context.settings")
    @patch("app.analyzer.context.genai")
    @patch("app.analyzer.context.subprocess.run", side_effect=_mock_subprocess_run)
    def test_normal_detection(self, mock_run, mock_genai, mock_settings, fake_video):
        """Normal flow: Gemini returns parsed VideoContext."""
        mock_settings.gemini_api_key = "test-key"

        expected = VideoContext(
            content_type="gameplay",
            description="Clash Royale mobile game",
            confidence=0.95,
        )

        mock_response = MagicMock()
        mock_response.parsed = expected
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_genai.Client.return_value = mock_client

        result = detect_context(fake_video, duration=238.0)

        assert result.content_type == "gameplay"
        assert result.description == "Clash Royale mobile game"
        assert result.confidence == 0.95
        mock_genai.Client.assert_called_once_with(api_key="test-key")

    @patch("app.analyzer.context.settings")
    def test_api_key_empty(self, mock_settings, fake_video):
        """Empty API key raises RuntimeError."""
        mock_settings.gemini_api_key = ""

        with pytest.raises(RuntimeError, match="GEMINI_API_KEY not configured"):
            detect_context(fake_video, duration=100.0)

    @patch("app.analyzer.context.settings")
    @patch("app.analyzer.context.subprocess.run")
    def test_ffmpeg_fails(self, mock_run, mock_settings, fake_video):
        """ffmpeg failure raises RuntimeError."""
        mock_settings.gemini_api_key = "test-key"
        mock_run.side_effect = FileNotFoundError()

        with pytest.raises(RuntimeError, match="ffmpeg not found"):
            detect_context(fake_video, duration=100.0)

    @patch("app.analyzer.context.settings")
    @patch("app.analyzer.context.subprocess.run", side_effect=_mock_subprocess_run)
    def test_timestamps_correct(self, mock_run, mock_settings, fake_video):
        """Verify frames extracted at 10%, 50%, 90% of duration."""
        mock_settings.gemini_api_key = "test-key"

        # Will fail at Gemini call, but we can check subprocess calls
        with patch("app.analyzer.context.genai") as mock_genai:
            mock_response = MagicMock()
            mock_response.parsed = VideoContext(
                content_type="other", description="test", confidence=0.5,
            )
            mock_client = MagicMock()
            mock_client.models.generate_content.return_value = mock_response
            mock_genai.Client.return_value = mock_client

            detect_context(fake_video, duration=100.0)

        # 3 calls to subprocess.run for 3 frames
        assert mock_run.call_count == 3

        # Extract -ss values from each call
        ss_values = []
        for call in mock_run.call_args_list:
            cmd = call[0][0]
            ss_idx = cmd.index("-ss")
            ss_values.append(float(cmd[ss_idx + 1]))

        assert ss_values[0] == pytest.approx(10.0)   # 10%
        assert ss_values[1] == pytest.approx(50.0)   # 50%
        assert ss_values[2] == pytest.approx(90.0)   # 90%

    @patch("app.analyzer.context.settings")
    @patch("app.analyzer.context.genai")
    @patch("app.analyzer.context.subprocess.run", side_effect=_mock_subprocess_run)
    def test_fallback_parse_text(self, mock_run, mock_genai, mock_settings, fake_video):
        """When response.parsed is None, falls back to parsing response.text."""
        mock_settings.gemini_api_key = "test-key"

        mock_response = MagicMock()
        mock_response.parsed = None
        mock_response.text = json.dumps({
            "content_type": "tutorial",
            "description": "Python programming tutorial",
            "confidence": 0.85,
        })
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_genai.Client.return_value = mock_client

        result = detect_context(fake_video, duration=60.0)

        assert result.content_type == "tutorial"
        assert result.description == "Python programming tutorial"
        assert result.confidence == 0.85

    @patch("app.analyzer.context.settings")
    @patch("app.analyzer.context.genai")
    @patch("app.analyzer.context.subprocess.run", side_effect=_mock_subprocess_run)
    def test_no_retry_on_400(self, mock_run, mock_genai, mock_settings, fake_video):
        """400 errors should NOT be retried."""
        from google.genai.errors import APIError

        mock_settings.gemini_api_key = "test-key"

        mock_client = MagicMock()
        error = APIError(400, {"error": {"message": "Bad request"}})
        mock_client.models.generate_content.side_effect = error
        mock_genai.Client.return_value = mock_client

        with pytest.raises(APIError):
            detect_context(fake_video, duration=100.0)

        # Should only be called once (no retry)
        assert mock_client.models.generate_content.call_count == 1


class TestExtractSampleFrame:
    """Tests for _extract_sample_frame helper."""

    @patch("app.analyzer.context.subprocess.run")
    def test_empty_output_raises(self, mock_run, fake_video):
        """Empty stdout from ffmpeg raises RuntimeError."""
        mock_result = MagicMock()
        mock_result.stdout = b""
        mock_result.returncode = 0
        mock_run.return_value = mock_result

        with pytest.raises(RuntimeError, match="no output"):
            _extract_sample_frame(fake_video, 5.0)
