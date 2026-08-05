"""Executing a Comparison: two Runs under one lock, then the arithmetic.

```
QUEUED → RUNNING_BASELINE → RUNNING_CANDIDATE → DIFFING → COMPLETED
```

**The lock is taken once, for however many sides need executing.** Not once per
Run. Releasing the GPU between the Baseline and the Candidate would let a Run
started from another browser tab — or LM Studio's own GUI — slip in between them
and change the machine the second half is measured on. The orchestrator's lock is
keyed by an owner id precisely so a Comparison can be that owner.

**A side may be a Run that already finished.** A Run is a measurement, not a
scratch buffer: it cost minutes of GPU time, and re-taking it to answer a
question already answered on disk is waste. So either side, or both, can be
selected from earlier work — and when both are, no GPU is taken at all and the
Comparison is pure arithmetic that finishes in milliseconds.

What reuse costs is *adjacency*. Two Runs executed back to back share whatever
the machine was doing; two recorded weeks apart do not, and model outputs are not
deterministic at temperature 0 even under an identical Fingerprint (measured, and
documented in :mod:`app.runs.fingerprint`). That is a real confound, so the
Report states which sides were reused and whether their conditions matched,
rather than the tool pretending the question does not arise.

**A side that does not complete stops the Comparison.** If the Baseline fails or
is cancelled, no Candidate is loaded and no Verdict is computed. A Verdict over a
partial Run would be a confident statement about a Dataset that was never
finished, and the Runs are kept either way — the Samples they did measure are
real measurements, and the Runs page can still show them.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.comparison.differ import diff_predictions, matrix_counts
from app.comparison.stats import (
    BOOTSTRAP_ITERATIONS,
    BOOTSTRAP_SEED,
    CONFIDENCE,
    bootstrap_paired_delta,
)
from app.comparison.verdict import decide_verdict
from app.core.config import Settings, get_settings
from app.core.glossary import ComparisonStatus, Role, RunStatus, Transition
from app.core.logging import get_logger
from app.db.base import utcnow
from app.db.models import Comparison, Prediction, Run, Sample, SampleDiff
from app.runs import events, orchestrator
from app.runs.executor import execute_run_locked

log = get_logger(__name__)


async def execute_comparison(comparison_id: str, settings: Settings | None = None) -> None:
    """Run both sides and diff them. Never raises.

    The caller is a fire-and-forget background task, so every failure is written
    to the Comparison row rather than propagated.
    """
    settings = settings or get_settings()
    from app.db.session import get_session_factory

    async with get_session_factory()() as session:
        comparison = await session.get(Comparison, comparison_id)
        if comparison is None:
            log.error("execute_comparison_missing", comparison_id=comparison_id)
            return

        try:
            await _execute(session, comparison, settings)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            await _finish(session, comparison, ComparisonStatus.FAILED, message)
            log.exception("comparison_crashed", comparison_id=comparison_id)


async def _execute(session: AsyncSession, comparison: Comparison, settings: Settings) -> None:
    """Execute whichever sides still need it, then diff.

    A side pointing at an already-finished Run is skipped entirely — that is the
    point of being able to select one. When *both* sides are finished Runs there
    is nothing to execute at all, and the GPU is never taken: the whole
    Comparison is arithmetic over rows already on disk, and holding a lock for it
    would block a real Run for no reason.
    """
    baseline, candidate = await _sides(session, comparison)

    pending = [
        (role, run, status)
        for role, run, status in (
            (Role.BASELINE, baseline, ComparisonStatus.RUNNING_BASELINE),
            (Role.CANDIDATE, candidate, ComparisonStatus.RUNNING_CANDIDATE),
        )
        if run.status != RunStatus.COMPLETED
    ]

    if pending:
        async with orchestrator.acquire_runner(
            comparison.id,
            comparison_id=comparison.id,
            detail="Comparison starting…",
        ):
            if not await _run_pending(session, comparison, pending, settings):
                return
            await _set_status(session, comparison, ComparisonStatus.DIFFING)
            orchestrator.set_detail("Diffing…")
            await _diff(session, comparison, baseline, candidate)
        return

    await _set_status(session, comparison, ComparisonStatus.DIFFING)
    await _diff(session, comparison, baseline, candidate)


async def _run_pending(
    session: AsyncSession,
    comparison: Comparison,
    pending: list[tuple[Role, Run, ComparisonStatus]],
    settings: Settings,
) -> bool:
    """Execute each side that needs it. False means the Comparison was abandoned."""
    for role, run, status in pending:
        # Checked before starting a side as well as inside its Sample loop. A
        # cancel that lands between the two Runs would otherwise still load the
        # second one — minutes of disk and VRAM for a Comparison that is already
        # over — before the loop noticed at Sample 0.
        if orchestrator.is_cancelled(comparison.id):
            await _cancel_before_start(session, run, role)
            await _abandon(session, comparison, role, run, RunStatus.CANCELLED)
            return False

        await _set_status(session, comparison, status)
        orchestrator.set_detail(f"{role.value}: {run.model_key}", run_id=run.id)

        outcome = await execute_run_locked(session, run, settings, owner_id=comparison.id)
        if outcome != RunStatus.COMPLETED:
            await _abandon(session, comparison, role, run, outcome)
            return False
    return True


async def _sides(session: AsyncSession, comparison: Comparison) -> tuple[Run, Run]:
    """The Comparison's two Runs, in role order.

    Both are attached when the Comparison is created — whether newly built or
    selected from earlier work — so a missing one is a programming error rather
    than a user-facing state. Hence a bare exception, caught and recorded by
    :func:`execute_comparison` like any other crash.
    """
    baseline = await session.get(Run, comparison.baseline_run_id or "")
    candidate = await session.get(Run, comparison.candidate_run_id or "")
    if baseline is None or candidate is None:
        raise RuntimeError(f"Comparison {comparison.id} is missing one of its runs.")
    return baseline, candidate


async def _cancel_before_start(session: AsyncSession, run: Run, role: Role) -> None:
    """Close out a side that never got the chance to run.

    Left at ``queued`` it would be reconciled as ``failed`` on the next restart
    and reported to the user as a crash, which it was not. The terminal event is
    published so a console already attached to it stops waiting.
    """
    run.status = RunStatus.CANCELLED
    run.error_message = f"The comparison was cancelled before the {role.value} run started."
    run.completed_at = utcnow()
    await session.commit()
    events.publish(run.id, "cancelled", message=run.error_message)


async def _abandon(
    session: AsyncSession,
    comparison: Comparison,
    role: Role,
    run: Run,
    outcome: RunStatus,
) -> None:
    """Stop without a Verdict, naming which side stopped and why."""
    reason = run.error_message or f"The {role.value} run ended as {outcome.value}."
    status = (
        ComparisonStatus.CANCELLED if outcome == RunStatus.CANCELLED else ComparisonStatus.FAILED
    )
    await _finish(
        session,
        comparison,
        status,
        f"The {role.value} run ({run.model_key}) did not finish, so no verdict was "
        f"computed. {reason}",
    )
    log.warning(
        "comparison_abandoned",
        comparison_id=comparison.id,
        role=role.value,
        run_id=run.id,
        outcome=outcome.value,
    )


# --- the arithmetic -----------------------------------------------------------


async def _diff(
    session: AsyncSession, comparison: Comparison, baseline: Run, candidate: Run
) -> None:
    """Pair the two Runs' Predictions, materialise Transitions, decide a Verdict."""
    baseline_predictions = await _predictions_in_dataset_order(session, baseline.id)
    candidate_predictions = await _predictions_in_dataset_order(session, candidate.id)

    transitions, unpaired = diff_predictions(baseline_predictions, candidate_predictions)
    if unpaired:
        # Not fatal — both Runs completed, so this would take a Dataset changing
        # underneath them — but it changes the denominator, so it is logged
        # rather than absorbed.
        log.warning(
            "comparison_unpaired_samples",
            comparison_id=comparison.id,
            count=len(unpaired),
        )

    # Materialised rather than recomputed on read: the Sample Explorer filters
    # and sorts on the Transition, and a Report has to be reproducible from
    # stored rows alone even after a Scorer is revised.
    for item in transitions:
        session.add(
            SampleDiff(
                comparison_id=comparison.id,
                sample_id=item.sample_id,
                transition=item.transition,
                baseline_score=item.baseline_score,
                candidate_score=item.candidate_score,
                score_delta=item.score_delta,
                latency_delta_ms=item.latency_delta_ms,
            )
        )

    counts = matrix_counts(transitions)
    comparison.both_pass_count = counts[Transition.BOTH_PASS]
    comparison.both_fail_count = counts[Transition.BOTH_FAIL]
    comparison.fixed_count = counts[Transition.FIXED]
    comparison.broke_count = counts[Transition.BROKE]

    interval = bootstrap_paired_delta(
        [item.baseline_score for item in transitions],
        [item.candidate_score for item in transitions],
        iterations=BOOTSTRAP_ITERATIONS,
        confidence=CONFIDENCE,
        seed=BOOTSTRAP_SEED,
    )
    comparison.score_delta = interval.delta
    comparison.ci_low = interval.low
    comparison.ci_high = interval.high
    comparison.ci_confidence = interval.confidence
    comparison.bootstrap_iterations = interval.iterations
    comparison.verdict = decide_verdict(interval)

    await _finish(session, comparison, ComparisonStatus.COMPLETED, "")
    log.info(
        "comparison_completed",
        comparison_id=comparison.id,
        verdict=str(comparison.verdict),
        delta=round(interval.delta, 4),
        ci=[round(interval.low, 4), round(interval.high, 4)],
        paired=interval.n,
    )


async def _predictions_in_dataset_order(session: AsyncSession, run_id: str) -> list[Prediction]:
    """A Run's Predictions, ordered the way the Run visited them.

    The order is the Baseline's contribution to the Sample Explorer, which reads
    in evaluation order by default. Joined to Sample rather than sorted by id:
    ``ordinal`` is the authored order, and a uuid is not an order at all.
    """
    rows = await session.execute(
        select(Prediction)
        .join(Sample, Sample.id == Prediction.sample_id)
        .where(Prediction.run_id == run_id)
        .order_by(Sample.ordinal)
    )
    return list(rows.scalars().all())


# --- status -------------------------------------------------------------------


async def _set_status(
    session: AsyncSession, comparison: Comparison, status: ComparisonStatus
) -> None:
    comparison.status = status
    if comparison.started_at is None:
        comparison.started_at = utcnow()
    await session.commit()


async def _finish(
    session: AsyncSession, comparison: Comparison, status: ComparisonStatus, message: str
) -> None:
    comparison.status = status
    comparison.error_message = message
    comparison.completed_at = utcnow()
    await session.commit()
