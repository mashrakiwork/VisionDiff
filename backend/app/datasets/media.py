"""Canonical image normalisation, so both Models see identical bytes.

This is a fairness mechanism, not a convenience. If the Baseline and the
Candidate are handed different pixels — because one path re-encoded a JPEG, or
because a resize happened at a different point in the pipeline — then the
Comparison measures the pipeline, not the Models. Every Sample image is therefore
run through one ffmpeg invocation, once, and cached by the hash of its *source*
bytes, so every Run over the same Dataset feeds byte-identical input to both
sides.

ffmpeg rather than Pillow deliberately: it is the same tool that will extract
frames for a video Dataset, and keeping one normalisation path means there is
only one thing to version. The version is
:data:`app.core.glossary.IMAGE_NORMALIZATION_VERSION`, which is mixed into the
cache key and into every Run Fingerprint — changing how images are canonicalised
invalidates cached Runs instead of making old and new results quietly
incomparable.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import subprocess
import sys
from pathlib import Path

from app.core.config import Settings, get_settings
from app.core.errors import ToolMissingError, VisionDiffError
from app.core.glossary import IMAGE_NORMALIZATION_VERSION
from app.core.logging import get_logger

log = get_logger(__name__)

#: Longest edge of a normalised image. Vision encoders tile their input at a few
#: hundred pixels a side, so more resolution than this costs tokens and latency
#: without reaching the model. Images smaller than this are left alone rather
#: than upscaled — inventing pixels would change what is being measured.
CANONICAL_MAX_DIM = 1024

#: PNG: lossless, so normalisation never adds compression artefacts of its own,
#: and deterministic, so the same source always produces the same bytes.
CANONICAL_FORMAT = "png"

_FFMPEG_TIMEOUT_S = 60.0

#: Same reasoning as ``app.lmstudio.cli``: no console window flash on Windows.
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0


def cache_key(source: Path) -> str:
    """Cache identity for a normalised image.

    Keyed on the source *content*, not its path: the same image appearing in two
    Datasets is normalised once. The normalisation version and parameters are
    mixed in so a change to either produces a different key rather than serving a
    stale result.
    """
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    digest.update(
        f"|v{IMAGE_NORMALIZATION_VERSION}|{CANONICAL_MAX_DIM}|{CANONICAL_FORMAT}".encode()
    )
    return digest.hexdigest()


def cache_path(key: str, settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    return settings.artifacts_dir / "cache" / "images" / f"{key}.{CANONICAL_FORMAT}"


def build_command(ffmpeg: str, source: Path, destination: Path) -> list[str]:
    """The exact ffmpeg invocation used for normalisation.

    Separated from execution so the filter chain can be asserted in a test
    without spawning a process, and so it appears in logs verbatim.

    * ``force_original_aspect_ratio=decrease`` with ``min()`` bounds shrinks an
      oversized image and leaves a smaller one untouched.
    * ``-map_metadata -1`` strips EXIF. Orientation is already baked in by the
      scaler, and leaving metadata behind would let two visually identical images
      hash differently.
    * ``-frames:v 1`` takes a single frame, so an animated GIF or a video frame
      grab goes through the same path as a still.
    """
    scale = (
        f"scale=w='min({CANONICAL_MAX_DIM},iw)':h='min({CANONICAL_MAX_DIM},ih)"
        "':force_original_aspect_ratio=decrease:flags=lanczos"
    )
    return [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-i",
        str(source),
        "-vf",
        scale,
        "-map_metadata",
        "-1",
        "-frames:v",
        "1",
        "-pix_fmt",
        "rgb24",
        str(destination),
    ]


def _require_ffmpeg(settings: Settings) -> str:
    ffmpeg = settings.resolve_ffmpeg()
    if ffmpeg is None:
        raise ToolMissingError(
            "ffmpeg was not found, so Sample images cannot be normalised.",
            remedy=(
                "Install it with 'winget install Gyan.FFmpeg', or set VD_FFMPEG_PATH "
                "to the full path of ffmpeg.exe."
            ),
        )
    return ffmpeg


def _run_blocking(command: list[str]) -> tuple[int, str]:
    completed = subprocess.run(
        command,
        capture_output=True,
        timeout=_FFMPEG_TIMEOUT_S,
        check=False,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=_NO_WINDOW,
    )
    return completed.returncode, (completed.stderr or completed.stdout or "").strip()


async def normalize_image(source: Path, settings: Settings | None = None) -> Path:
    """Return the canonical form of ``source``, producing it if not already cached.

    Runs ffmpeg in a worker thread rather than via ``asyncio.create_subprocess_exec``
    for the same reason the ``lms`` adapter does: on Windows uvicorn installs a
    ``SelectorEventLoop``, which has no subprocess support at all.
    """
    settings = settings or get_settings()
    if not source.exists():
        raise VisionDiffError(f"Image '{source}' does not exist.")

    key = cache_key(source)
    destination = cache_path(key, settings)
    if destination.exists():
        return destination

    ffmpeg = _require_ffmpeg(settings)
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Written to a temporary name and moved into place, so a cancelled or crashed
    # ffmpeg cannot leave a truncated file that later Runs would treat as cached.
    # The extension has to stay `.png`: ffmpeg chooses its muxer from the output
    # filename, and a name ending in `.partial` fails to open at all.
    staging = destination.with_name(f"{key}.{os.getpid()}.partial.{CANONICAL_FORMAT}")
    command = build_command(ffmpeg, source, staging)

    try:
        code, message = await asyncio.to_thread(_run_blocking, command)
    except subprocess.TimeoutExpired:
        staging.unlink(missing_ok=True)
        raise VisionDiffError(
            f"ffmpeg timed out normalising '{source.name}' after {_FFMPEG_TIMEOUT_S:.0f}s."
        ) from None
    except OSError as exc:
        staging.unlink(missing_ok=True)
        raise VisionDiffError(f"Could not run ffmpeg: {exc}") from exc

    if code != 0 or not staging.exists():
        staging.unlink(missing_ok=True)
        raise VisionDiffError(f"ffmpeg failed on '{source.name}': {message or f'exit {code}'}")

    staging.replace(destination)
    log.debug("image_normalized", source=source.name, key=key[:12])
    return destination
