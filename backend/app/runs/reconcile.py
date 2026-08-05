"""Closing out Runs whose executor died.

A Run is driven by an in-process background task. If that process goes away
mid-Run — a crash, a ``--reload`` restart triggered by an edit, a power cut — the
row is left in a non-terminal state with nothing left alive to finish it. It then
stays ``inferring`` forever: the Runs page keeps polling for progress that will
never arrive, and the row reads as busy when the GPU is idle.

Nothing else can notice this. The runner lock lives in memory and is empty after a
restart, so the orchestrator has no record of what was running. The database row
is the only evidence, and reconciling it is only possible at startup, before any
new Run can begin.

Runs are marked ``failed`` rather than deleted. The Predictions already computed
are real measurements — a Run that got 21 Samples in genuinely measured those 21 —
and throwing them away to tidy a status column would destroy evidence.
"""

from __future__ import annotations

from sqlalchemy import select

from app.core.glossary import ComparisonStatus, RunStatus
from app.core.logging import get_logger
from app.db.base import utcnow
from app.db.models import Comparison, Run

log = get_logger(__name__)

INTERRUPTED_MESSAGE = (
    "Interrupted by a server restart. Any samples completed before the restart are kept."
)

INTERRUPTED_COMPARISON_MESSAGE = (
    "Interrupted by a server restart before both runs finished, so no verdict was computed. "
    "Whatever each run measured is kept."
)


async def reconcile_interrupted_runs() -> int:
    """Mark every non-terminal Run and Comparison as failed. Returns how many were closed.

    Called once from the application lifespan, before the API accepts requests.
    Safe to call when nothing was interrupted: with no stale rows it does nothing.

    Comparisons are closed for the same reason Runs are, and it matters more: a
    Comparison stuck at ``running_candidate`` has no Verdict and never will, and
    a page that keeps polling one is indistinguishable from a Comparison that is
    genuinely still working.
    """
    from app.core.errors import VisionDiffError
    from app.db.session import get_session_factory

    try:
        async with get_session_factory()() as session:
            stale_runs = [
                run
                for run in (await session.execute(select(Run))).scalars().all()
                if not RunStatus(run.status).is_terminal
            ]
            for run in stale_runs:
                run.status = RunStatus.FAILED
                run.error_message = INTERRUPTED_MESSAGE
                run.completed_at = utcnow()

            stale_comparisons = [
                comparison
                for comparison in (await session.execute(select(Comparison))).scalars().all()
                if not ComparisonStatus(comparison.status).is_terminal
            ]
            for comparison in stale_comparisons:
                comparison.status = ComparisonStatus.FAILED
                comparison.error_message = INTERRUPTED_COMPARISON_MESSAGE
                comparison.completed_at = utcnow()

            if stale_runs or stale_comparisons:
                await session.commit()
                log.warning(
                    "interrupted_work_closed",
                    runs=len(stale_runs),
                    comparisons=len(stale_comparisons),
                    run_ids=[run.id for run in stale_runs],
                )
            return len(stale_runs) + len(stale_comparisons)
    except (VisionDiffError, OSError) as exc:
        # Never block startup. A database that cannot be reconciled is a problem
        # the health endpoint will report far more clearly than a failed boot.
        log.error("run_reconcile_failed", error=str(exc))
        return 0
