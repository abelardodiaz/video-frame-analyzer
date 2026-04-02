"""Pipeline orchestrator - connects all modules in sequence."""

import logging
import shutil
import time
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from app.analyzer.context import detect_context
from app.analyzer.frames import analyze_frames
from app.analyzer.narrative import generate_narrative
from app.extractor.ffmpeg import extract_frames
from app.extractor.probe import probe_video
from app.models.types import FrameInfo, PipelineResult

logger = logging.getLogger(__name__)

# Pricing per million tokens (March 2026)
GEMINI_FLASH_INPUT_PER_MTOK = 0.075
GEMINI_FLASH_OUTPUT_PER_MTOK = 0.30
GEMINI_TOKENS_PER_IMAGE = 560
GEMINI_PROMPT_TOKENS = 200  # approximate prompt text tokens per batch
GEMINI_PRO_INPUT_PER_MTOK = 2.00
GEMINI_PRO_OUTPUT_PER_MTOK = 12.00
NARRATIVE_PROMPT_TOKENS = 2000  # approximate input tokens for narrative
NARRATIVE_OUTPUT_TOKENS = 1000  # approximate output tokens for narrative


def _format_duration(seconds: float) -> str:
    """Format seconds into HH:MM:SS or MM:SS."""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def _format_size(bytes_size: int) -> str:
    """Format bytes into human-readable size."""
    for unit in ["B", "KB", "MB", "GB"]:
        if bytes_size < 1024:
            return f"{bytes_size:.1f} {unit}"
        bytes_size /= 1024
    return f"{bytes_size:.1f} TB"


def _estimate_cost(frame_count: int, batch_size: int) -> float:
    """Estimate API cost for analyzing frames + generating narrative."""
    # Gemini: image tokens + prompt tokens per batch
    num_batches = (frame_count + batch_size - 1) // batch_size
    gemini_input_tokens = (
        frame_count * GEMINI_TOKENS_PER_IMAGE
        + num_batches * GEMINI_PROMPT_TOKENS
    )
    gemini_output_tokens = frame_count * 100  # ~100 tokens output per frame
    gemini_cost = (
        gemini_input_tokens * GEMINI_FLASH_INPUT_PER_MTOK / 1_000_000
        + gemini_output_tokens * GEMINI_FLASH_OUTPUT_PER_MTOK / 1_000_000
    )

    # Context detection: 3 images + prompt
    context_input = 3 * GEMINI_TOKENS_PER_IMAGE + 200
    context_cost = context_input * GEMINI_FLASH_INPUT_PER_MTOK / 1_000_000

    # Gemini Pro: narrative
    narrative_cost = (
        NARRATIVE_PROMPT_TOKENS * GEMINI_PRO_INPUT_PER_MTOK / 1_000_000
        + NARRATIVE_OUTPUT_TOKENS * GEMINI_PRO_OUTPUT_PER_MTOK / 1_000_000
    )

    return gemini_cost + context_cost + narrative_cost


def _build_markdown(metadata, context, analyses, narrative, input_path):
    """Build final markdown output with metadata and narrative."""
    w, h = metadata.width, metadata.height
    if metadata.rotation in (90, -90, 270, -270):
        w, h = h, w

    lines = [
        f"# Video Analysis: {input_path.name}",
        "",
        "## Metadata",
        f"- **Duration:** {_format_duration(metadata.duration)}",
        f"- **Resolution:** {w}x{h}",
        f"- **FPS:** {metadata.fps}",
        f"- **Codec:** {metadata.codec}",
        f"- **Content type:** {context.content_type}",
        f"- **Context:** {context.description}",
        f"- **Frames analyzed:** {len(analyses)}",
        "",
        narrative,
    ]
    return "\n".join(lines) + "\n"


def _get_cached_frames(frames_dir: Path):
    """Check if frames directory has cached frames. Returns sorted list or None."""
    if not frames_dir.is_dir():
        return None
    cached = sorted(frames_dir.glob("frame_*.jpg"))
    if not cached:
        return None
    return cached


def _check_prerequisites():
    """Check that ffmpeg and ffprobe are installed."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError(
            "ffmpeg not found in PATH. "
            "Install it: sudo apt install ffmpeg (Linux) "
            "or brew install ffmpeg (Mac)"
        )
    if not shutil.which("ffprobe"):
        raise RuntimeError(
            "ffprobe not found in PATH. "
            "Install it: sudo apt install ffmpeg (Linux) "
            "or brew install ffmpeg (Mac)"
        )


def run_pipeline(
    input_path: Path,
    output_path: Path | None = None,
    threshold: float = 0.2,
    batch_size: int = 8,
    max_frames: int = 20,
    dry_run: bool = False,
    force: bool = False,
) -> PipelineResult | None:
    """Run the full video analysis pipeline.

    Steps:
    1. Probe (ffprobe) -> metadata
    2. Context (Gemini Flash, 3 frames) -> content type
    3. Extract (FFmpeg scene detection) -> frames
    4. Analyze (Gemini Flash, batches) -> descriptions
    5. Narrate (Claude) -> markdown narrative
    6. Output -> .md file

    If dry_run=True, only Steps 1-3 are executed (no API costs for analysis).
    If force=True, cached frames are deleted and re-extracted.
    Returns PipelineResult on success, None if no frames extracted or dry run.
    """
    console = Console()
    t_start = time.perf_counter()

    # Check prerequisites
    _check_prerequisites()

    # Step 1: Probe
    console.print("[bold]Step 1/6:[/bold] Probing video metadata...")
    metadata = probe_video(input_path)

    # Adjust resolution display for rotation
    w, h = metadata.width, metadata.height
    if metadata.rotation in (90, -90, 270, -270):
        w, h = h, w

    table = Table(title="Video Metadata", show_header=False)
    table.add_column("Field", style="cyan")
    table.add_column("Value", style="white")

    table.add_row("File", str(metadata.path.name))
    table.add_row("Duration", _format_duration(metadata.duration))
    table.add_row("Resolution", f"{w}x{h}")
    table.add_row("FPS", str(metadata.fps))
    table.add_row("Codec", metadata.codec)
    table.add_row("Size", _format_size(metadata.file_size))
    if metadata.rotation != 0:
        table.add_row("Rotation", f"{metadata.rotation} deg")

    console.print(table)

    # Step 2: Context Detection
    console.print("[bold]Step 2/6:[/bold] Detecting content type...")
    context = detect_context(input_path, metadata.duration)
    console.print(
        f"[green]Content: {context.content_type} - {context.description} "
        f"(confidence: {context.confidence:.0%})[/green]"
    )

    # Step 3: Extract frames (with caching)
    frames_dir = Path("output") / f"frames_{input_path.stem}"

    if force and frames_dir.is_dir():
        shutil.rmtree(frames_dir)
        console.print("[yellow]Cleared cached frames (--force)[/yellow]")

    cached = _get_cached_frames(frames_dir)
    if cached and not force:
        console.print(
            f"[bold]Step 3/6:[/bold] Using {len(cached)} cached frames "
            f"from {frames_dir}/"
        )
        frames = [
            FrameInfo(path=p, timestamp=0.0, index=i)
            for i, p in enumerate(cached)
        ]
    else:
        console.print("[bold]Step 3/6:[/bold] Extracting frames (scene detection)...")
        frames = extract_frames(
            video_path=input_path,
            output_dir=frames_dir,
            threshold=threshold,
            duration=metadata.duration,
        )

    if not frames:
        console.print(
            "[red]No frames extracted even with lowest threshold. "
            "Video may not have detectable scene changes.[/red]"
        )
        return

    console.print(
        f"[green]Extracted {len(frames)} frames to {frames_dir}/[/green]"
    )

    # Apply max_frames limit (uniform distribution)
    if len(frames) > max_frames:
        console.print(
            f"[yellow]Limiting to {max_frames} frames "
            f"(extracted {len(frames)}, uniform selection)[/yellow]"
        )
        step = len(frames) / max_frames
        frames = [frames[int(i * step)] for i in range(max_frames)]

    # Cost estimation
    estimated_cost = _estimate_cost(len(frames), batch_size)
    console.print(
        f"[dim]Estimated API cost: ~${estimated_cost:.4f} "
        f"({len(frames)} frames x Gemini + 1x Claude)[/dim]"
    )

    # Dry run: stop after Step 3
    if dry_run:
        elapsed = time.perf_counter() - t_start
        console.print(
            Panel(
                f"[bold]Dry-run complete.[/bold]\n"
                f"Frames extracted: {len(frames)}\n"
                f"Output dir: {frames_dir}/\n"
                f"Time: {elapsed:.1f}s\n"
                f"AI analysis skipped.",
                title="Dry Run Summary",
            )
        )
        return

    # Step 4: Analyze frames
    num_batches = (len(frames) + batch_size - 1) // batch_size
    console.print(
        f"[bold]Step 4/6:[/bold] Analyzing {len(frames)} frames "
        f"in {num_batches} batch(es)...",
    )
    analyses = analyze_frames(frames, context, batch_size)
    console.print(f"[green]Analyzed {len(analyses)} frames[/green]")

    # Step 5: Generate narrative (with fallback)
    console.print("[bold]Step 5/6:[/bold] Generating narrative with Claude...")
    try:
        narrative = generate_narrative(metadata, context, analyses)
        console.print("[green]Narrative generated[/green]")
    except Exception as e:
        logger.warning("Narrative generation failed: %s", e)
        console.print(
            f"[yellow]Warning: Narrative generation failed: {e}. "
            f"Saving partial output without narrative.[/yellow]"
        )
        narrative = (
            "**Note:** Narrative generation failed. "
            "Below are the individual frame analyses.\n\n"
            + "\n".join(
                f"- **[{a.frame.timestamp:.1f}s]** {a.description}"
                for a in analyses
            )
        )

    # Step 6: Output
    if output_path is None:
        output_path = Path("output") / f"{input_path.stem}_analysis.md"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    md_content = _build_markdown(metadata, context, analyses, narrative, input_path)
    output_path.write_text(md_content, encoding="utf-8")
    console.print(f"[green]Output saved to {output_path}[/green]")

    # Summary
    elapsed = time.perf_counter() - t_start
    console.print(
        Panel(
            f"[bold]Pipeline complete.[/bold]\n"
            f"Frames analyzed: {len(analyses)}\n"
            f"Output: {output_path}\n"
            f"Estimated cost: ~${estimated_cost:.4f}\n"
            f"Time: {elapsed:.1f}s",
            title="Summary",
        )
    )

    return PipelineResult(
        output_path=output_path,
        frames_analyzed=len(analyses),
        estimated_cost=estimated_cost,
    )
