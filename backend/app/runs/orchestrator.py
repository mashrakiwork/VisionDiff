"""Sequential execution control, and the cancellation contract.

VisionDiff never holds two Models in memory at once. This is not a simplification
— it is what makes the numbers meaningful. Two Models sharing a 16 GB card would
contend for VRAM, force partial CPU offload, and turn every latency measurement
into a statement about scheduling rather than about the Models.

The guarantee is enforced by a single process-wide lock, held for the whole
duration of the unit of work. In M3 that unit is one Run; in M4 it becomes a
Comparison spanning two Runs, which is why the lock is taken by an owner id
rather than by a Run id specifically — a Comparison must not release the GPU
between its Baseline and its Candidate.

Cancellation is cooperative. There is no way to abort a generation that LM Studio
has already started, so a cancel sets a flag, the executor checks it between
Samples, and the unload path runs regardless. A Run that is cancelled mid-Sample
finishes that Sample first; the alternative is leaving weights resident with no
one tracking them.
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
    owner_id: str | None = None
    """The Run or Comparison holding the lock."""

    run_id: str | None = None
    """The Run currently executing, which for a Comparison changes mid-lock."""

    comparison_id: str | None = None
    model_key: str | None = None
    detail: str = ""
    since: datetime | None = None

    #: Model keys this process has loaded and not yet unloaded. Used on the way
    #: out to guarantee nothing is left resident holding VRAM.
    resident_models: set[str] = field(default_factory=set)

    def snapshot(self) -> dict[str, object]:
        return {
            "busy": self.busy,
            "owner_id": self.owner_id,
            "run_id": self.run_id,
            "comparison_id": self.comparison_id,
            "model_key": self.model_key,
            "detail": self.detail,
            "since": self.since.isoformat() if self.since else None,
            "resident_models": sorted(self.resident_models),
        }


_lock = asyncio.Lock()
_state = RunnerState()

#: Owner ids with a cancellation requested. Kept separate from the lock so a
#: cancel can be recorded for a Run that has been created but has not yet
#: acquired the GPU.
_cancelled: set[str] = set()


def get_runner_state() -> RunnerState:
    return _state


@asynccontextmanager
async def acquire_runner(
    owner_id: str,
    *,
    run_id: str | None = None,
    comparison_id: str | None = None,
    detail: str = "",
) -> AsyncGenerator[RunnerState]:
    """Take exclusive control of the GPU.

    Fails fast rather than queueing: a user who starts a second Run while one is
    going should be told immediately, not left watching a progress bar that has
    not begun.
    """
    if _lock.locked():
        raise RunnerBusyError(
            f"A run is already in progress ({_state.owner_id}).",
            remedy="Wait for it to finish, or cancel it from the Run Console.",
        )

    await _lock.acquire()
    _state.busy = True
    _state.owner_id = owner_id
    _state.run_id = run_id
    _state.comparison_id = comparison_id
    _state.detail = detail
    _state.since = utcnow()
    log.info("runner_acquired", owner_id=owner_id, detail=detail)
    try:
        yield _state
    finally:
        await _release_resident_models()
        _state.busy = False
        _state.owner_id = None
        _state.run_id = None
        _state.comparison_id = None
        _state.model_key = None
        _state.detail = ""
        _state.since = None
        _cancelled.discard(owner_id)
        _lock.release()
        log.info("runner_released", owner_id=owner_id)


def set_detail(detail: str, *, run_id: str | None = None) -> None:
    """Update what the busy indicator says without touching the lock."""
    _state.detail = detail
    if run_id is not None:
        _state.run_id = run_id


def mark_resident(model_key: str) -> None:
    _state.resident_models.add(model_key)
    _state.model_key = model_key


def mark_unloaded(model_key: str) -> None:
    _state.resident_models.discard(model_key)
    if _state.model_key == model_key:
        _state.model_key = None


# --- cancellation -------------------------------------------------------------


def request_cancel(owner_id: str) -> None:
    """Ask the owner of ``owner_id`` to stop at its next checkpoint."""
    _cancelled.add(owner_id)
    log.info("cancel_requested", owner_id=owner_id)


def is_cancelled(owner_id: str) -> bool:
    return owner_id in _cancelled


def clear_cancel(owner_id: str) -> None:
    _cancelled.discard(owner_id)


# --- cleanup ------------------------------------------------------------------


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
