"""Tests for CLI entry point."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.cli import parse_args, main, _validate_args


class TestParseArgs:
    """Tests for parse_args function."""

    def test_defaults_are_none(self):
        """Optional args default to None when not provided."""
        args = parse_args(["video.mp4"])
        assert args.input == Path("video.mp4")
        assert args.output is None
        assert args.threshold is None
        assert args.batch_size is None
        assert args.max_frames is None
        assert args.dry_run is False
        assert args.force is False

    def test_all_args(self):
        """All arguments parsed correctly."""
        args = parse_args([
            "test.mp4",
            "-o", "out.md",
            "--threshold", "0.15",
            "--batch-size", "4",
            "--max-frames", "10",
            "--dry-run",
            "--force",
        ])
        assert args.input == Path("test.mp4")
        assert args.output == Path("out.md")
        assert args.threshold == 0.15
        assert args.batch_size == 4
        assert args.max_frames == 10
        assert args.dry_run is True
        assert args.force is True

    def test_dry_run_flag(self):
        """--dry-run flag works."""
        args = parse_args(["video.mp4", "--dry-run"])
        assert args.dry_run is True

    def test_force_flag(self):
        """--force flag works."""
        args = parse_args(["video.mp4", "--force"])
        assert args.force is True


class TestValidateArgs:
    """Tests for argument validation."""

    def test_threshold_too_high(self):
        """Threshold > 1.0 exits."""
        args = MagicMock(threshold=1.5, batch_size=None, max_frames=None)
        with pytest.raises(SystemExit) as exc_info:
            _validate_args(args)
        assert exc_info.value.code == 1

    def test_threshold_negative(self):
        """Threshold < 0.0 exits."""
        args = MagicMock(threshold=-0.1, batch_size=None, max_frames=None)
        with pytest.raises(SystemExit) as exc_info:
            _validate_args(args)
        assert exc_info.value.code == 1

    def test_threshold_valid(self):
        """Valid threshold passes."""
        args = MagicMock(threshold=0.5, batch_size=None, max_frames=None)
        _validate_args(args)  # no exception

    def test_batch_size_zero(self):
        """Batch size 0 exits."""
        args = MagicMock(threshold=None, batch_size=0, max_frames=None)
        with pytest.raises(SystemExit) as exc_info:
            _validate_args(args)
        assert exc_info.value.code == 1

    def test_max_frames_zero(self):
        """Max frames 0 exits."""
        args = MagicMock(threshold=None, batch_size=None, max_frames=0)
        with pytest.raises(SystemExit) as exc_info:
            _validate_args(args)
        assert exc_info.value.code == 1


class TestMain:
    """Tests for main function."""

    @patch("app.cli.run_pipeline")
    @patch("app.cli.parse_args")
    @patch("app.cli.settings")
    def test_calls_pipeline(self, mock_settings, mock_parse, mock_pipeline):
        """main() calls run_pipeline with correct args."""
        mock_settings.scene_threshold = 0.2
        mock_settings.frame_batch_size = 8
        mock_settings.frame_max_count = 20

        mock_parse.return_value = MagicMock(
            input=Path("test.mp4"),
            output=None,
            threshold=None,
            batch_size=None,
            max_frames=None,
            dry_run=False,
            force=False,
        )

        main()

        mock_pipeline.assert_called_once_with(
            input_path=Path("test.mp4"),
            output_path=None,
            threshold=0.2,
            batch_size=8,
            max_frames=20,
            dry_run=False,
            force=False,
        )

    @patch("app.cli.run_pipeline")
    @patch("app.cli.parse_args")
    @patch("app.cli.settings")
    def test_cli_overrides_settings(self, mock_settings, mock_parse, mock_pipeline):
        """CLI args override settings defaults."""
        mock_settings.scene_threshold = 0.2
        mock_settings.frame_batch_size = 8
        mock_settings.frame_max_count = 20

        mock_parse.return_value = MagicMock(
            input=Path("test.mp4"),
            output=Path("custom.md"),
            threshold=0.15,
            batch_size=4,
            max_frames=10,
            dry_run=True,
            force=True,
        )

        main()

        mock_pipeline.assert_called_once_with(
            input_path=Path("test.mp4"),
            output_path=Path("custom.md"),
            threshold=0.15,
            batch_size=4,
            max_frames=10,
            dry_run=True,
            force=True,
        )

    @patch("app.cli.run_pipeline")
    @patch("app.cli.parse_args")
    @patch("app.cli.settings")
    def test_file_not_found_exits(self, mock_settings, mock_parse, mock_pipeline):
        """FileNotFoundError causes sys.exit(1)."""
        mock_settings.scene_threshold = 0.2
        mock_settings.frame_batch_size = 8
        mock_settings.frame_max_count = 20
        mock_parse.return_value = MagicMock(
            input=Path("missing.mp4"),
            output=None,
            threshold=None,
            batch_size=None,
            max_frames=None,
            dry_run=False,
            force=False,
        )
        mock_pipeline.side_effect = FileNotFoundError("Video not found")

        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 1

    @patch("app.cli.run_pipeline")
    @patch("app.cli.parse_args")
    @patch("app.cli.settings")
    def test_runtime_error_exits(self, mock_settings, mock_parse, mock_pipeline):
        """RuntimeError causes sys.exit(1)."""
        mock_settings.scene_threshold = 0.2
        mock_settings.frame_batch_size = 8
        mock_settings.frame_max_count = 20
        mock_parse.return_value = MagicMock(
            input=Path("test.mp4"),
            output=None,
            threshold=None,
            batch_size=None,
            max_frames=None,
            dry_run=False,
            force=False,
        )
        mock_pipeline.side_effect = RuntimeError("ffmpeg not found")

        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 1

    @patch("app.cli.run_pipeline")
    @patch("app.cli.parse_args")
    @patch("app.cli.settings")
    def test_keyboard_interrupt_exits_130(self, mock_settings, mock_parse, mock_pipeline):
        """KeyboardInterrupt causes sys.exit(130)."""
        mock_settings.scene_threshold = 0.2
        mock_settings.frame_batch_size = 8
        mock_settings.frame_max_count = 20
        mock_parse.return_value = MagicMock(
            input=Path("test.mp4"),
            output=None,
            threshold=None,
            batch_size=None,
            max_frames=None,
            dry_run=False,
            force=False,
        )
        mock_pipeline.side_effect = KeyboardInterrupt()

        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 130
