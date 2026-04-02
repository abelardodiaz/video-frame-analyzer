"""Tests for narrative generation with Gemini."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from google.genai.errors import APIError

from app.analyzer.narrative import generate_narrative, _format_analyses
from app.models.types import FrameAnalysis, FrameInfo, VideoContext, VideoMetadata


@pytest.fixture
def metadata():
    return VideoMetadata(
        path=Path("/tmp/test.mp4"),
        duration=238.0,
        width=1920,
        height=1080,
        fps=30.0,
        codec="h264",
        file_size=50_000_000,
    )


@pytest.fixture
def context():
    return VideoContext(
        content_type="gameplay",
        description="Clash Royale mobile game",
        confidence=0.95,
    )


@pytest.fixture
def analyses():
    return [
        FrameAnalysis(
            frame=FrameInfo(path=Path("/tmp/f1.jpg"), timestamp=5.0, index=0),
            description="Player starts a battle",
            key_elements=["player", "arena", "cards"],
        ),
        FrameAnalysis(
            frame=FrameInfo(path=Path("/tmp/f2.jpg"), timestamp=30.0, index=1),
            description="Tower is attacked",
            key_elements=["tower", "troops"],
        ),
        FrameAnalysis(
            frame=FrameInfo(path=Path("/tmp/f3.jpg"), timestamp=120.5, index=2),
            description="Victory screen appears",
            key_elements=["victory", "crowns"],
        ),
    ]


class TestGenerateNarrative:
    """Tests for generate_narrative function."""

    @patch("app.analyzer.narrative.settings")
    @patch("app.analyzer.narrative.genai")
    def test_normal_generation(self, mock_genai, mock_settings, metadata, context, analyses):
        """Normal flow: Gemini returns narrative text."""
        mock_settings.gemini_api_key = "test-key"

        mock_response = MagicMock()
        mock_response.text = "## Battle Summary\n\nThe video shows..."
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_genai.Client.return_value = mock_client

        result = generate_narrative(metadata, context, analyses)

        assert "Battle Summary" in result
        mock_genai.Client.assert_called_once_with(api_key="test-key")
        mock_client.models.generate_content.assert_called_once()

    @patch("app.analyzer.narrative.settings")
    def test_api_key_empty(self, mock_settings, metadata, context, analyses):
        """Empty API key raises RuntimeError."""
        mock_settings.gemini_api_key = ""

        with pytest.raises(RuntimeError, match="GEMINI_API_KEY not configured"):
            generate_narrative(metadata, context, analyses)

    def test_empty_analyses(self, metadata, context):
        """0 analyses returns default text without calling API."""
        result = generate_narrative(metadata, context, [])

        assert "No frames were analyzed" in result

    @patch("app.analyzer.narrative.settings")
    @patch("app.analyzer.narrative.genai")
    def test_prompt_includes_context(self, mock_genai, mock_settings, metadata, context, analyses):
        """Prompt includes content_type and description in XML tags."""
        mock_settings.gemini_api_key = "test-key"

        mock_response = MagicMock()
        mock_response.text = "narrative"
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_genai.Client.return_value = mock_client

        generate_narrative(metadata, context, analyses)

        call_args = mock_client.models.generate_content.call_args
        prompt = call_args[1]["contents"]
        assert "gameplay" in prompt
        assert "Clash Royale" in prompt
        assert "<video_metadata>" in prompt
        assert "<frame_analyses>" in prompt

    @patch("app.analyzer.narrative.settings")
    @patch("app.analyzer.narrative.genai")
    def test_uses_gemini_pro(self, mock_genai, mock_settings, metadata, context, analyses):
        """Uses gemini-3.1-pro-preview model."""
        mock_settings.gemini_api_key = "test-key"

        mock_response = MagicMock()
        mock_response.text = "text"
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_genai.Client.return_value = mock_client

        generate_narrative(metadata, context, analyses)

        call_args = mock_client.models.generate_content.call_args
        assert call_args[1]["model"] == "gemini-3.1-pro-preview"

    @patch("app.analyzer.narrative.settings")
    @patch("app.analyzer.narrative.genai")
    def test_no_retry_on_400(self, mock_genai, mock_settings, metadata, context, analyses):
        """400 errors should NOT be retried."""
        mock_settings.gemini_api_key = "test-key"

        mock_client = MagicMock()
        error = APIError(400, {"error": {"message": "Bad request"}})
        mock_client.models.generate_content.side_effect = error
        mock_genai.Client.return_value = mock_client

        with pytest.raises(APIError):
            generate_narrative(metadata, context, analyses)

        assert mock_client.models.generate_content.call_count == 1


class TestFormatAnalyses:
    """Tests for _format_analyses helper."""

    def test_format_with_elements(self, analyses):
        """Formats analyses with timestamps and key elements."""
        result = _format_analyses(analyses)

        assert "Frame 1 (timestamp: 5.0s)" in result
        assert "Frame 2 (timestamp: 30.0s)" in result
        assert "Frame 3 (timestamp: 120.5s)" in result
        assert "Player starts a battle" in result
        assert "player, arena, cards" in result

    def test_format_no_elements(self):
        """Frame with no key_elements shows 'none identified'."""
        analyses = [
            FrameAnalysis(
                frame=FrameInfo(path=Path("/tmp/f1.jpg"), timestamp=1.0, index=0),
                description="A blank screen",
                key_elements=[],
            ),
        ]
        result = _format_analyses(analyses)

        assert "none identified" in result
