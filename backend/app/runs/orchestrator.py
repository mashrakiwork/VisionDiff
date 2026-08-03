"""Sequential execution control for Runs.

VisionDiff never holds two Models in memory at once. This is not a simplification
— it is what makes the numbers meaningful. Two Models sharing a 16 GB card would
contend for VRAM, force partial CPU offload, and turn every latency measurement
into a statement about scheduling rather than about the Models.

The guarantee is enforced by a single process-wide lock acquired for the whole
duration of a Comparison, plus an explicit unload between the Baseline and
Candidate Runs.

Full execution lives in ``app.runs.executor`` (M3). This module owns the lock and
the shutdown contract.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime

from app.core.errors import RunnerBusyError
from app.core.logging import get_logger
from app.db.base import utcnow

log = get_logger(__name__)


@dataclass
class RunnerState:
    """What the runner is doing right now, for the UI's busy indicator."""

    busy: bool = False
    comparison_id: str | None = None
    model_key: str | None = None
    detail: str = ""
    since: datetime | None = None
    #: Model keys this process has loaded and not yet unloaded. Used on shutdown
    #: to guarantee nothing is left resident holding VRAM.
    resident_models: set[str] = field(default_factory=set)


_lock = asyncio.Lock()
_state = RunnerState()


def get_runner_state() -> RunnerState:
    return _state


@asynccontextmanager
async def acquire_runner(comparison_id: str, *, detail: str = "") -> AsyncGenerator[RunnerState]:
    """Take exclusive control of the GPU for one Comparison.

    Fails fast rather than queueing: a user who starts a second Comparison while
    one is running should be told immediately, not left watching a progress bar
    that has not begun.
    """
    if _lock.locked():
        raise RunnerBusyError(
            f"A Comparison is already running ({_state.comparison_id}).",
            remedy="Wait for it to finish, or cancel it from the Run Console.",
        )

    await _lock.acquire()
    _state.busy = True
    _state.comparison_id = comparison_id
    _state.detail = detail
    _state.since = utcnow()
    log.info("runner_acquired", comparison_id=comparison_id, detail=detail)
    try:
        yield _state
    finally:
        await _release_resident_models()
        _state.busy = False
        _state.comparison_id = None
        _state.model_key = None
        _state.detail = ""
        _state.since = None
        _lock.release()
        log.info("runner_released", comparison_id=comparison_id)


def mark_resident(model_key: str) -> None:
    _state.resident_models.add(model_key)
    _state.model_key = model_key


def mark_unloaded(model_key: str) -> None:
    _state.resident_models.discard(model_key)
    if _state.model_key == model_key:
        _state.model_key = None


async def _release_resident_models() -> None:
    """Unload anything still loaded, including after a failure or cancellation.

    A crashed Run that leaves 14 GB of weights resident is a worse failure than
    the original error, so this runs unconditionally on the way out.
    """
    if not _state.resident_models:
        return

    from app.lmstudio.client import LMStudioClient

    stranded = sorted(_state.resident_models)
    log.warning("unloading_stranded_models", models=stranded)
    try:
        async with LMStudioClient() as client:
            for key in stranded:
                await client.unload_model(key)
    except Exception as exc:  # noqa: BLE001 - cleanup must not mask the real error.
        log.error("stranded_unload_failed", models=stranded, error=str(exc))
    finally:
        _state.resident_models.clear()


async def shutdown_runner() -> None:
    """Release GPU memory on application shutdown."""
    await _release_resident_models()
