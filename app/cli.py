"""CLI entry point with argparse."""

import argparse
import logging
import sys
from pathlib import Path

from rich.console import Console

from app import __version__
from app.config import settings
from app.pipeline import run_pipeline


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="video-frame-analyzer",
        description="Analyze video frames with AI vision and generate narrative.",
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to input video file",
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="Output markdown file path (default: output/<input_name>_analysis.md)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help=f"Scene detection threshold 0.0-1.0 (default: {settings.scene_threshold})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=f"Frame batch size for analysis (default: {settings.frame_batch_size})",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help=f"Max frames to analyze (default: {settings.frame_max_count})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run Steps 1-3 only (probe + context + extract). Skips AI analysis.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-extraction of frames (ignore cache).",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser.parse_args(argv)


def _validate_args(args):
    """Validate argument ranges."""
    if args.threshold is not None and not (0.0 <= args.threshold <= 1.0):
        Console(stderr=True).print(
            "[red]Error: --threshold must be between 0.0 and 1.0[/red]"
        )
        sys.exit(1)
    if args.batch_size is not None and args.batch_size < 1:
        Console(stderr=True).print(
            "[red]Error: --batch-size must be at least 1[/red]"
        )
        sys.exit(1)
    if args.max_frames is not None and args.max_frames < 1:
        Console(stderr=True).print(
            "[red]Error: --max-frames must be at least 1[/red]"
        )
        sys.exit(1)


def main() -> None:
    logging.basicConfig(
        level=logging.WARNING,
        format="%(name)s: %(message)s",
    )

    args = parse_args()
    _validate_args(args)

    # Precedence: CLI arg > env var (via settings) > config default
    threshold = args.threshold if args.threshold is not None else settings.scene_threshold
    batch_size = args.batch_size if args.batch_size is not None else settings.frame_batch_size
    max_frames = args.max_frames if args.max_frames is not None else settings.frame_max_count

    try:
        run_pipeline(
            input_path=args.input,
            output_path=args.output,
            threshold=threshold,
            batch_size=batch_size,
            max_frames=max_frames,
            dry_run=args.dry_run,
            force=args.force,
        )
    except KeyboardInterrupt:
        Console(stderr=True).print("\n[yellow]Interrupted.[/yellow]")
        sys.exit(130)
    except (FileNotFoundError, RuntimeError) as e:
        Console(stderr=True).print(f"[red]Error: {e}[/red]")
        sys.exit(1)
