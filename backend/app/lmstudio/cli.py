"""Adapter for the ``lms`` command-line tool.

The CLI covers three things the REST API does not expose:

* ``lms ls --json`` works when the server is down, and reports vision capability
  and the on-disk path for every Model.
* ``lms load --estimate-only`` returns LM Studio's own memory estimate, which the
  Fit Estimator cross-checks against its analytical model.
* Deleting a Model from disk, which has no REST equivalent and is therefore done
  on the filesystem behind the guards in :func:`delete_model`.
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.config import Settings, get_settings
from app.core.errors import ModelNotFoundError, ToolMissingError, VisionDiffError
from app.core.glossary import ApiSurface
from app.core.logging import get_logger
from app.lmstudio.schemas import ModelRecord

log = get_logger(__name__)

_CLI_TIMEOUT_S = 60.0
_ESTIMATE_TIMEOUT_S = 120.0

#: Suppress the console window Windows would otherwise flash for every `lms` call.
#: Zero elsewhere, where the flag does not exist.
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0

#: Directories a Model may legitimately live in. Deletion outside these is refused.
_MODEL_ROOT_NAMES = (("models",), ("hub", "models"))

#: Models that ship with LM Studio itself. They are part of the installation, not
#: user downloads — LM Studio re-provisions them and removing them would break it.
#: Deliberately NOT in the deletable roots.
_BUNDLED_ROOT_NAME = (".internal", "bundled-models")


def _model_roots() -> list[Path]:
    base = Path.home() / ".lmstudio"
    return [base.joinpath(*parts) for parts in _MODEL_ROOT_NAMES]


def _bundled_root() -> Path:
    return Path.home() / ".lmstudio" / Path(*_BUNDLED_ROOT_NAME)


def classify_location(raw_path: str) -> tuple[bool, str]:
    """Decide whether a Model at ``raw_path`` may be deleted, and explain why not.

    Called for the whole catalog so the UI can disable the delete control with a
    real reason, instead of letting the user click it and receive a 404 that
    reads like a bug.
    """
    if not raw_path:
        return False, "LM Studio reported no on-disk path for this model."

    candidate = Path(raw_path)
    bundled = _bundled_root()

    for base in (bundled / candidate, candidate):
        if base.exists() and _is_within(base, bundled):
            return False, (
                "Bundled with LM Studio itself, not a downloaded model. "
                "Remove it from within LM Studio if you really need to."
            )

    try:
        _resolve_within_roots(raw_path)
    except ModelNotFoundError as exc:
        return False, str(exc)
    return True, ""


def _require_cli(settings: Settings) -> str:
    cli = settings.resolve_lms_cli()
    if cli is None:
        raise ToolMissingError(
            "The 'lms' command-line tool was not found.",
            remedy=(
                "Install LM Studio and run 'lms bootstrap', or set VD_LMS_CLI_PATH "
                "to the full path of lms.exe."
            ),
        )
    return cli


def _run_cli_blocking(cli: str, args: tuple[str, ...], timeout_s: float) -> tuple[int, str, str]:
    completed = subprocess.run(
        [cli, *args],
        capture_output=True,
        timeout=timeout_s,
        check=False,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=_NO_WINDOW,
    )
    return completed.returncode, completed.stdout or "", completed.stderr or ""


async def _run_cli(
    settings: Settings, *args: str, timeout_s: float = _CLI_TIMEOUT_S
) -> tuple[int, str, str]:
    """Run an ``lms`` command off the event loop.

    Deliberately ``subprocess.run`` in a worker thread rather than
    ``asyncio.create_subprocess_exec``. On Windows, uvicorn installs a
    ``SelectorEventLoop``, which has no subprocess support at all — the async
    call raises ``NotImplementedError`` and takes the whole endpoint down. A
    thread works on every event loop and every platform.
    """
    cli = _require_cli(settings)
    try:
        return await asyncio.to_thread(_run_cli_blocking, cli, args, timeout_s)
    except subprocess.TimeoutExpired:
        raise VisionDiffError(f"'lms {' '.join(args)}' timed out after {timeout_s:.0f}s.") from None
    except OSError as exc:
        raise VisionDiffError(f"Could not run 'lms {' '.join(args)}': {exc}") from exc


# --- discovery ---------------------------------------------------------------


async def list_models_via_cli(settings: Settings | None = None) -> list[ModelRecord]:
    """Enumerate downloaded Models without touching the HTTP server."""
    settings = settings or get_settings()
    code, stdout, stderr = await _run_cli(settings, "ls", "--json")
    if code != 0:
        raise VisionDiffError(f"'lms ls --json' failed: {stderr.strip() or stdout.strip()}")

    try:
        entries: list[dict[str, Any]] = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise VisionDiffError(f"'lms ls --json' returned unparseable output: {exc}") from exc

    return [_normalise_cli_entry(entry) for entry in entries]


async def list_model_paths(settings: Settings | None = None) -> dict[str, str]:
    """Map model key to its LM Studio-reported on-disk path.

    The REST API does not expose paths, so this single CLI call enriches the whole
    catalog with deletability in one subprocess rather than one per model.
    Failures are non-fatal: the catalog is still useful without it.
    """
    settings = settings or get_settings()
    try:
        code, stdout, _ = await _run_cli(settings, "ls", "--json")
        if code != 0:
            return {}
        entries: list[dict[str, Any]] = json.loads(stdout)
    except (ToolMissingError, VisionDiffError, json.JSONDecodeError) as exc:
        log.info("model_paths_unavailable", error=str(exc))
        return {}

    return {e["modelKey"]: e.get("path", "") for e in entries if e.get("modelKey")}


def _normalise_cli_entry(entry: dict[str, Any]) -> ModelRecord:
    quant = entry.get("quantization") or {}
    selected = entry.get("selectedVariant") or ""
    variant = selected.split("@", 1)[1] if "@" in selected else ""
    deletable, reason = classify_location(entry.get("path", ""))

    return ModelRecord(
        key=entry.get("modelKey", ""),
        model_type=entry.get("type", "llm"),
        is_deletable=deletable,
        not_deletable_reason=reason,
        variant=variant,
        display_name=entry.get("displayName") or entry.get("modelKey", ""),
        publisher=entry.get("publisher", ""),
        architecture=entry.get("architecture", ""),
        quantization=quant.get("name", ""),
        bits_per_weight=quant.get("bits"),
        params=entry.get("paramsString") or "",
        size_bytes=int(entry.get("sizeBytes") or 0),
        max_context_length=int(entry.get("maxContextLength") or 0),
        file_format=entry.get("format", ""),
        # The CLI reports vision directly, so a CLI-sourced catalog is just as
        # trustworthy as the v1 REST one for Comparison eligibility.
        is_vision=bool(entry.get("vision")),
        supports_tools=bool(entry.get("trainedForToolUse")),
        is_loaded=False,  # 'lms ls' does not report residency; use 'lms ps'.
        available_variants=list(entry.get("variants") or []),
        is_downloaded=True,
        source=ApiSurface.CLI,
    )


async def list_loaded_keys(settings: Settings | None = None) -> set[str]:
    """Keys of Models currently resident in memory, via ``lms ps``."""
    settings = settings or get_settings()
    code, stdout, _ = await _run_cli(settings, "ps", "--json")
    if code != 0:
        return set()
    try:
        entries = json.loads(stdout)
    except json.JSONDecodeError:
        return set()
    return {e.get("modelKey", "") for e in entries if e.get("modelKey")}


# --- memory estimation -------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CliEstimate:
    """LM Studio's own memory estimate for loading a Model."""

    gpu_bytes: int
    total_bytes: int
    confidence: str
    loadable: bool
    raw: str


_GPU_RE = re.compile(r"Estimated GPU Memory:\s*([\d.]+)\s*(GiB|MiB|GB|MB)", re.IGNORECASE)
_TOTAL_RE = re.compile(r"Estimated Total Memory:\s*([\d.]+)\s*(GiB|MiB|GB|MB)", re.IGNORECASE)
_CONFIDENCE_RE = re.compile(r"Confidence:\s*(\w+)", re.IGNORECASE)

_UNIT_BYTES = {
    "gib": 1024**3,
    "mib": 1024**2,
    "gb": 1000**3,
    "mb": 1000**2,
}


async def estimate_model_memory(
    key: str,
    *,
    context_length: int | None = None,
    settings: Settings | None = None,
) -> CliEstimate | None:
    """Ask LM Studio to estimate memory for loading ``key``.

    Returns ``None`` when the CLI is unavailable or its output cannot be parsed,
    so the Fit Estimator can fall back to its analytical model rather than fail.
    """
    settings = settings or get_settings()
    args = ["load", key, "--estimate-only"]
    if context_length is not None:
        args += ["--context-length", str(context_length)]

    try:
        code, stdout, stderr = await _run_cli(settings, *args, timeout_s=_ESTIMATE_TIMEOUT_S)
    except (ToolMissingError, VisionDiffError) as exc:
        log.warning("estimate_unavailable", model=key, error=str(exc))
        return None

    output = f"{stdout}\n{stderr}"
    gpu = _parse_size(_GPU_RE, output)
    total = _parse_size(_TOTAL_RE, output)
    if gpu is None and total is None:
        log.warning("estimate_unparseable", model=key, exit_code=code, output=output[:300])
        return None

    confidence_match = _CONFIDENCE_RE.search(output)
    return CliEstimate(
        gpu_bytes=gpu or 0,
        total_bytes=total or gpu or 0,
        confidence=(confidence_match.group(1).upper() if confidence_match else "UNKNOWN"),
        # LM Studio phrases a refusal as "may not be loaded"; treat anything else
        # as loadable and let the analytical estimator have the final say.
        loadable="may not be loaded" not in output.lower(),
        raw=output.strip(),
    )


def _parse_size(pattern: re.Pattern[str], text: str) -> int | None:
    match = pattern.search(text)
    if match is None:
        return None
    value, unit = float(match.group(1)), match.group(2).lower()
    return int(value * _UNIT_BYTES[unit])


# --- deletion ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DeletionPlan:
    """What :func:`delete_model` would remove. Shown to the user before deleting."""

    model_key: str
    path: Path
    size_bytes: int
    is_directory: bool


async def plan_deletion(key: str, settings: Settings | None = None) -> DeletionPlan:
    """Resolve what deleting ``key`` would remove, without removing anything.

    The UI renders this in the confirmation dialog, so the exact path and byte
    count are on screen before a destructive action is approved.
    """
    settings = settings or get_settings()
    code, stdout, stderr = await _run_cli(settings, "ls", "--json")
    if code != 0:
        raise VisionDiffError(f"'lms ls --json' failed: {stderr.strip()}")

    entries: list[dict[str, Any]] = json.loads(stdout)
    entry = next((e for e in entries if e.get("modelKey") == key), None)
    if entry is None:
        raise ModelNotFoundError(f"Model '{key}' is not present on disk.")

    raw_path = entry.get("path") or ""
    if not raw_path:
        raise VisionDiffError(f"LM Studio reported no on-disk path for '{key}'.")

    resolved = _resolve_within_roots(raw_path)
    return DeletionPlan(
        model_key=key,
        path=resolved,
        size_bytes=int(entry.get("sizeBytes") or 0),
        is_directory=resolved.is_dir(),
    )


def _resolve_within_roots(raw_path: str) -> Path:
    """Map an LM Studio-reported path to a real one under a known models root.

    LM Studio reports paths relative to whichever root the Model lives in, and
    there is more than one root. Every candidate is resolved and then verified to
    be *inside* a known root, so a crafted or malformed path cannot escape into
    the wider filesystem.
    """
    candidate = Path(raw_path)
    roots = _model_roots()

    resolved_candidates: list[Path] = []
    if candidate.is_absolute():
        resolved_candidates.append(candidate.resolve())
    else:
        # Order matters. A file path such as "pub/repo/model.gguf" identifies the
        # *repo directory*, and the repo must be tried first: removing only the
        # .gguf would strip the weights while stranding the metadata, leaving LM
        # Studio with a half-present Model.
        if candidate.suffix:
            resolved_candidates.extend((root / candidate).resolve().parent for root in roots)
        resolved_candidates.extend((root / candidate).resolve() for root in roots)

    for path in resolved_candidates:
        if not path.exists():
            continue
        # Strict containment: a Model stored as a loose file directly in a root
        # would otherwise resolve its "repo" to the root itself, and deleting that
        # would wipe every Model on the machine.
        if not any(_is_strictly_within(path, root) for root in roots):
            continue
        return path

    raise ModelNotFoundError(
        f"Could not locate '{raw_path}' under any LM Studio models directory "
        f"({', '.join(str(r) for r in roots)})."
    )


def _is_within(path: Path, root: Path) -> bool:
    """True if ``path`` is inside ``root``, or is ``root`` itself."""
    try:
        path.resolve().relative_to(root.resolve())
    except (ValueError, OSError):
        return False
    return True


def _is_strictly_within(path: Path, root: Path) -> bool:
    """True if ``path`` is inside ``root`` and is not ``root`` itself."""
    try:
        relative = path.resolve().relative_to(root.resolve())
    except (ValueError, OSError):
        return False
    return relative != Path(".")


async def delete_model(key: str, settings: Settings | None = None) -> DeletionPlan:
    """Remove a Model's files from disk.

    This is the only destructive operation VisionDiff performs. It is guarded
    three ways: the path comes from LM Studio rather than from user input, it must
    resolve inside a known models root, and the caller must have shown the user
    the :class:`DeletionPlan` first.

    The Model remains in the curated registry and stays re-downloadable.
    """
    plan = await plan_deletion(key, settings)

    # Re-checked here rather than trusted from plan_deletion: this is the last
    # line before irreversible removal, and it must not depend on a caller.
    if not any(_is_strictly_within(plan.path, root) for root in _model_roots()):
        raise VisionDiffError(
            f"Refusing to delete '{plan.path}': it is outside the LM Studio models directories."
        )

    log.warning("model_deleting", model=key, path=str(plan.path), size_bytes=plan.size_bytes)
    await asyncio.to_thread(_remove_path, plan.path)
    log.info("model_deleted", model=key, path=str(plan.path))
    return plan


def _remove_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


# --- server control ----------------------------------------------------------


async def start_server(settings: Settings | None = None) -> bool:
    """Start the LM Studio HTTP server. Idempotent."""
    settings = settings or get_settings()
    code, stdout, stderr = await _run_cli(settings, "server", "start")
    ok = code == 0
    log.info("lms_server_start", ok=ok, output=(stdout or stderr).strip()[:200])
    return ok
