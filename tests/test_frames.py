"""Tests for batch frame analysis with Gemini Flash."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.analyzer.frames import (
    BatchResponse,
    FrameDescription,
    analyze_frames,
    _build_batch_parts,
    _parse_response,
)
from app.models.types import FrameAnalysis, FrameInfo, VideoContext


FAKE_JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 100


@pytest.fixture
def context():
    """Sample video context."""
    return VideoContext(
        content_type="gameplay",
        description="Clash Royale mobile game",
        confidence=0.95,
    )


@pytest.fixture
def fake_frames(tmp_path):
    """Create fake frame files and return FrameInfo list."""
    frames = []
    for i in range(4):
        p = tmp_path / f"frame_{i:04d}.jpg"
        p.write_bytes(FAKE_JPEG)
        frames.append(FrameInfo(path=p, timestamp=i * 10.0, index=i))
    return frames


def _make_batch_response(count):
    """Create a BatchResponse with N FrameDescriptions."""
    return BatchResponse(
        frames=[
            FrameDescription(
                frame_index=i,
                description=f"Frame {i} description",
                key_elements=[f"element_{i}"],
            )
            for i in range(count)
        ],
    )


class TestAnalyzeFrames:
    """Tests for analyze_frames function."""

    @patch("app.analyzer.frames.settings")
    @patch("app.analyzer.frames.genai")
    def test_normal_analysis(self, mock_genai, mock_settings, fake_frames, context):
        """Normal flow: Gemini returns parsed BatchResponse."""
        mock_settings.gemini_api_key = "test-key"

        mock_response = MagicMock()
        mock_response.parsed = _make_batch_response(4)
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_genai.Client.return_value = mock_client

        results = analyze_frames(fake_frames, context, batch_size=8)

        assert len(results) == 4
        assert all(isinstance(r, FrameAnalysis) for r in results)
        assert results[0].description == "Frame 0 description"
        assert results[0].key_elements == ["element_0"]
        assert results[0].frame == fake_frames[0]
        mock_genai.Client.assert_called_once_with(api_key="test-key")

    @patch("app.analyzer.frames.settings")
    def test_api_key_empty(self, mock_settings, fake_frames, context):
        """Empty API key raises RuntimeError."""
        mock_settings.gemini_api_key = ""

        with pytest.raises(RuntimeError, match="GEMINI_API_KEY not configured"):
            analyze_frames(fake_frames, context)

    @patch("app.analyzer.frames.settings")
    @patch("app.analyzer.frames.genai")
    def test_batch_splitting(self, mock_genai, mock_settings, tmp_path, context):
        """10 frames with batch_size=4 produces 3 batches (4+4+2)."""
        mock_settings.gemini_api_key = "test-key"

        frames = []
        for i in range(10):
            p = tmp_path / f"frame_{i:04d}.jpg"
            p.write_bytes(FAKE_JPEG)
            frames.append(FrameInfo(path=p, timestamp=i * 5.0, index=i))

        mock_client = MagicMock()
        call_count = [0]

        def side_effect(*args, **kwargs):
            call_count[0] += 1
            batch_sizes = [4, 4, 2]
            idx = min(call_count[0] - 1, len(batch_sizes) - 1)
            resp = MagicMock()
            resp.parsed = _make_batch_response(batch_sizes[idx])
            return resp

        mock_client.models.generate_content.side_effect = side_effect
        mock_genai.Client.return_value = mock_client

        results = analyze_frames(frames, context, batch_size=4)

        assert mock_client.models.generate_content.call_count == 3
        assert len(results) == 10

    @patch("app.analyzer.frames.settings")
    @patch("app.analyzer.frames.genai")
    def test_context_in_prompt(self, mock_genai, mock_settings, fake_frames, context):
        """Verify content_type and description appear in prompt parts."""
        mock_settings.gemini_api_key = "test-key"

        mock_response = MagicMock()
        mock_response.parsed = _make_batch_response(4)
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_genai.Client.return_value = mock_client

        analyze_frames(fake_frames, context, batch_size=8)

        call_args = mock_client.models.generate_content.call_args
        parts = call_args[1]["contents"] if "contents" in call_args[1] else call_args[0][0]

        # Find the prompt text part (last one)
        prompt_parts = [
            p for p in parts
            if hasattr(p, "text") and p.text and "expert video analyst" in p.text
        ]
        assert len(prompt_parts) == 1
        assert "gameplay" in prompt_parts[0].text
        assert "Clash Royale" in prompt_parts[0].text

    @patch("app.analyzer.frames.settings")
    @patch("app.analyzer.frames.genai")
    def test_missing_frame_skipped(self, mock_genai, mock_settings, tmp_path, context):
        """Frame file that doesn't exist is skipped without error."""
        mock_settings.gemini_api_key = "test-key"

        existing = tmp_path / "frame_0000.jpg"
        existing.write_bytes(FAKE_JPEG)
        missing = tmp_path / "frame_missing.jpg"

        frames = [
            FrameInfo(path=existing, timestamp=0.0, index=0),
            FrameInfo(path=missing, timestamp=5.0, index=1),
        ]

        mock_response = MagicMock()
        mock_response.parsed = _make_batch_response(1)
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_genai.Client.return_value = mock_client

        results = analyze_frames(frames, context, batch_size=8)

        assert len(results) == 1
        assert results[0].frame.path == existing

    @patch("app.analyzer.frames.settings")
    @patch("app.analyzer.frames.genai")
    def test_fallback_parse_text(self, mock_genai, mock_settings, fake_frames, context):
        """When response.parsed is None, falls back to parsing response.text."""
        mock_settings.gemini_api_key = "test-key"

        frames_data = {
            "frames": [
                {
                    "frame_index": i,
                    "description": f"Text parsed frame {i}",
                    "key_elements": [f"elem_{i}"],
                }
                for i in range(4)
            ],
        }

        mock_response = MagicMock()
        mock_response.parsed = None
        mock_response.text = json.dumps(frames_data)
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_genai.Client.return_value = mock_client

        results = analyze_frames(fake_frames, context, batch_size=8)

        assert len(results) == 4
        assert results[0].description == "Text parsed frame 0"

    @patch("app.analyzer.frames.settings")
    @patch("app.analyzer.frames.genai")
    def test_mismatch_items_no_crash(self, mock_genai, mock_settings, fake_frames, context):
        """Gemini returns fewer items than expected: warning, no crash."""
        mock_settings.gemini_api_key = "test-key"

        mock_response = MagicMock()
        mock_response.parsed = _make_batch_response(2)  # Only 2, expected 4
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_genai.Client.return_value = mock_client

        results = analyze_frames(fake_frames, context, batch_size=8)

        # Should get 2 results (what Gemini returned), not crash
        assert len(results) == 2

    def test_frame_description_has_frame_index(self):
        """Verify FrameDescription schema includes frame_index."""
        desc = FrameDescription(
            frame_index=5,
            description="test",
            key_elements=["a"],
        )
        assert desc.frame_index == 5


class TestBuildBatchParts:
    """Tests for _build_batch_parts helper."""

    def test_builds_interleaved_parts(self, fake_frames, context):
        """Parts alternate between text labels and image data."""
        valid, parts = _build_batch_parts(fake_frames[:2], context)

        assert len(valid) == 2
        # 2 frames * 2 parts each (text + image) = 4
        assert len(parts) == 4
        # First part is text label
        assert hasattr(parts[0], "text")
        assert "Frame Index: 0" in parts[0].text
