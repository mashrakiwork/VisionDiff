"""Runs: create, watch, inspect, cancel.

A Run is created synchronously — so the caller gets an id and any validation
error immediately — and then executed by a background task. Progress arrives over
SSE at ``/runs/{id}/events`` rather than by polling, because a 120-Sample Run
emits an event every second or two and polling would either lag or hammer.

The runner holds a machine-wide lock, so creating a second Run while one is
executing returns 409 rather than queueing. That is deliberate: see
``app.runs.orchestrator``.
"""

from __future__ import annotations

import asyncio
import json
from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, Query
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sse_starlette.sse import EventSourceResponse

from app.core.errors import (
    ConfirmationRequiredError,
    DatasetNotFoundError,
    RunnerBusyError,
    RunNotFoundError,
)
from app.core.glossary import RunStatus
from app.core.logging import get_logger
from app.db.base import as_utc_iso
from app.db.models import Comparison, Dataset, Prediction, Run, Sample
from app.db.session import get_db
from app.runs import events, orchestrator
from app.runs.creation import RunConditions, build_run, resolve_vision_model
from app.runs.executor import execute_run

log = get_logger(__name__)

router = APIRouter(tags=["runs"])

_NS = ConfigDict(protected_namespaces=())

#: Background tasks are held here so the event loop keeps a strong reference.
#: Without it a Run can be garbage collected mid-flight, which fails silently.
_tasks: set[asyncio.Task[None]] = set()

#: Characters of the uuid used as a Run's human-facing handle.
#:
#: A Run needs a label a person can match across two screens, and the fields that
#: look like one do not work: ``run_seq`` counts Runs sharing a *Fingerprint*, so
#: two Runs at different settings are both "#1", and the model, dataset and date
#: are all identical across an afternoon of re-runs. Eight hex characters is the
#: git-short-hash convention, ambiguous only past hundreds of thousands of Runs,
#: where this tool stores dozens.
SHORT_ID_CHARS = 8


class CreateRunRequest(RunConditions):
    """One Model over one Dataset, under the shared Run conditions.

    The decode parameters live on :class:`app.runs.creation.RunConditions`
    because a Comparison needs the identical set and both sides must use the same
    definitions — see that module.
    """

    model_key: str = Field(min_length=1)
    dataset_slug: str = Field(min_length=1)


class RunOut(BaseModel):
    model_config = _NS

    id: str
    #: The first :data:`SHORT_ID_CHARS` of ``id``. Shown wherever a Run has to be
    #: recognised by eye — the Runs list, the reuse picker, a Report's
    #: provenance — because nothing else distinguishes two Runs of the same Model
    #: over the same Dataset on the same afternoon.
    short_id: str
    status: str
    fingerprint: str
    run_seq: int
    error_message: str

    #: The Comparison this Run was *created* for, if any. Provenance only — a Run
    #: outlives it and can be reused by any number of later Comparisons.
    comparison_id: str | None
    role: str | None

    #: How many Comparisons currently use this Run as a side.
    #:
    #: Shown before deleting one: those Comparisons keep their Verdict and their
    #: Transitions, which stay true of the measurements that were taken, but lose
    #: this side's raw answers. That is a consequence worth naming rather than
    #: discovering afterwards.
    comparison_count: int = 0

    model_key: str
    model_display_name: str
    model_quantization: str
    model_params: str

    dataset_slug: str
    dataset_version: str
    sample_count: int

    temperature: float
    seed: int
    max_tokens: int
    context_length: int
    top_k: int
    top_p: float
    min_p: float
    repeat_penalty: float
    reasoning_effort: str

    mean_score: float
    pass_count: int
    fail_count: int
    error_count: int
    mean_latency_ms: float
    mean_ttft_ms: float
    mean_tokens_per_second: float
    #: Highest VRAM in use on the primary GPU during inference, and the level it
    #: sat at before the model loaded. Both zero when there is no NVIDIA driver
    #: to ask — *not measured*, which is a different statement from *no memory
    #: used*, and the UI renders it as such.
    peak_vram_bytes: int
    baseline_vram_bytes: int
    total_wall_clock_ms: float

    scorecard: dict[str, Any]
    environment: dict[str, Any]

    created_at: str
    started_at: str | None
    completed_at: str | None

    @classmethod
    def from_row(cls, run: Run, dataset: Dataset | None, comparison_count: int = 0) -> RunOut:
        return cls(
            comparison_count=comparison_count,
            id=run.id,
            short_id=run.id[:SHORT_ID_CHARS],
            status=str(run.status),
            fingerprint=run.fingerprint,
            run_seq=run.run_seq,
            error_message=run.error_message,
            comparison_id=run.comparison_id,
            role=str(run.role) if run.role else None,
            model_key=run.model_key,
            model_display_name=run.model_display_name or run.model_key,
            model_quantization=run.model_quantization,
            model_params=run.model_params,
            dataset_slug=dataset.slug if dataset else "",
            dataset_version=dataset.version if dataset else "",
            sample_count=dataset.sample_count if dataset else 0,
            temperature=run.temperature,
            seed=run.seed,
            max_tokens=run.max_tokens,
            context_length=run.context_length,
            top_k=run.top_k,
            top_p=run.top_p,
            min_p=run.min_p,
            repeat_penalty=run.repeat_penalty,
            reasoning_effort=str(run.reasoning_effort),
            mean_score=round(run.mean_score, 4),
            pass_count=run.pass_count,
            fail_count=run.fail_count,
            error_count=run.error_count,
            mean_latency_ms=round(run.mean_latency_ms, 1),
            mean_ttft_ms=round(run.mean_ttft_ms, 1),
            mean_tokens_per_second=round(run.mean_tokens_per_second, 2),
            peak_vram_bytes=run.peak_vram_bytes or 0,
            baseline_vram_bytes=run.baseline_vram_bytes or 0,
            total_wall_clock_ms=round(run.total_wall_clock_ms, 1),
            scorecard=run.scorecard or {},
            environment=run.environment or {},
            # Not `.isoformat()`: these come back naive from SQLite, and a
            # timestamp without an offset is read as local time by the browser.
            created_at=as_utc_iso(run.created_at) or "",
            started_at=as_utc_iso(run.started_at),
            completed_at=as_utc_iso(run.completed_at),
        )


class RunListOut(BaseModel):
    runs: list[RunOut]
    total: int


class RunnerStateOut(BaseModel):
    busy: bool
    run_id: str | None
    model_key: str | None
    detail: str
    since: str | None


@router.get("/runs/state", response_model=RunnerStateOut)
async def runner_state() -> RunnerStateOut:
    """Whether the GPU is busy. Polled by the UI to disable the Run button."""
    state = orchestrator.get_runner_state()
    return RunnerStateOut(
        busy=state.busy,
        run_id=state.run_id,
        model_key=state.model_key,
        detail=state.detail,
        since=as_utc_iso(state.since),
    )


@router.post("/runs", response_model=RunOut, status_code=201)
async def create_run(
    request: Annotated[CreateRunRequest, Body()],
    session: AsyncSession = Depends(get_db),
) -> RunOut:
    """Create a Run and start executing it.

    Validation that can be done without the GPU happens here, synchronously, so
    the user finds out about a text-only Model or a missing Dataset by seeing an
    error on the button rather than by watching a Run fail ten seconds later.
    """
    if orchestrator.get_runner_state().busy:
        raise RunnerBusyError(
            "A run is already in progress.",
            remedy="Wait for it to finish, or cancel it from the Run Console.",
        )

    dataset = (
        await session.execute(
            select(Dataset).where(
                Dataset.slug == request.dataset_slug, Dataset.is_current.is_(True)
            )
        )
    ).scalar_one_or_none()
    if dataset is None:
        raise DatasetNotFoundError(f"Dataset '{request.dataset_slug}' does not exist.")

    record = await resolve_vision_model(request.model_key)
    run = await build_run(session, record=record, dataset=dataset, conditions=request)
    await session.commit()

    events.publish(run.id, "queued", message="Queued.", model=record.key, dataset=dataset.slug)

    task = asyncio.create_task(execute_run(run.id))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)

    return RunOut.from_row(run, dataset)


@router.get("/runs", response_model=RunListOut)
async def list_runs(
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    session: AsyncSession = Depends(get_db),
) -> RunListOut:
    """Recent Runs, newest first."""
    total = (await session.execute(select(func.count()).select_from(Run))).scalar_one()
    runs = list(
        (await session.execute(select(Run).order_by(Run.created_at.desc()).limit(limit)))
        .scalars()
        .all()
    )
    datasets = (
        {
            row.id: row
            for row in (
                await session.execute(
                    select(Dataset).where(Dataset.id.in_([r.dataset_id for r in runs]))
                )
            )
            .scalars()
            .all()
        }
        if runs
        else {}
    )

    usage = await _comparison_usage(session)

    return RunListOut(
        runs=[
            RunOut.from_row(run, datasets.get(run.dataset_id), usage.get(run.id, 0)) for run in runs
        ],
        total=int(total),
    )


async def _comparison_usage(session: AsyncSession) -> dict[str, int]:
    """How many Comparisons use each Run as a side.

    One query over two small columns rather than a correlated count per Run: the
    Runs page polls while something is executing, and the executor is committing
    a Prediction per Sample against the same file at the time.
    """
    rows = (
        await session.execute(select(Comparison.baseline_run_id, Comparison.candidate_run_id))
    ).all()
    counts: dict[str, int] = {}
    for baseline_id, candidate_id in rows:
        for run_id in (baseline_id, candidate_id):
            if run_id:
                counts[run_id] = counts.get(run_id, 0) + 1
    return counts


@router.get("/runs/{run_id}", response_model=RunOut)
async def get_run(run_id: str, session: AsyncSession = Depends(get_db)) -> RunOut:
    run = await _require_run(session, run_id)
    usage = await _comparison_usage(session)
    return RunOut.from_row(run, await session.get(Dataset, run.dataset_id), usage.get(run_id, 0))


class PredictionOut(BaseModel):
    sample_id: str
    ordinal: int
    task_type: str
    prompt: str
    images: list[str]
    ground_truth: Any
    raw_output: str
    parsed_output: Any
    score: float
    outcome: str
    scorer_name: str
    score_detail: dict[str, Any]
    latency_ms: float
    ttft_ms: float
    tokens_out: int
    difficulty: str
    error_message: str


class PredictionListOut(BaseModel):
    run_id: str
    predictions: list[PredictionOut]
    total: int
    offset: int
    limit: int


@router.get("/runs/{run_id}/predictions", response_model=PredictionListOut)
async def list_predictions(
    run_id: str,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    outcome: Annotated[str, Query(max_length=8)] = "",
    session: AsyncSession = Depends(get_db),
) -> PredictionListOut:
    """One page of Predictions, in Dataset order, joined to their Samples.

    Filterable by outcome so "show me only what it got wrong" — the first thing
    anyone wants after a Run — is one request rather than a client-side scan.
    """
    await _require_run(session, run_id)

    conditions = [Prediction.run_id == run_id]
    if outcome:
        conditions.append(Prediction.outcome == outcome)

    total = (
        await session.execute(select(func.count()).select_from(Prediction).where(*conditions))
    ).scalar_one()

    rows = list(
        (
            await session.execute(
                select(Prediction, Sample)
                .join(Sample, Sample.id == Prediction.sample_id)
                .where(*conditions)
                .order_by(Sample.ordinal)
                .offset(offset)
                .limit(limit)
            )
        ).all()
    )

    return PredictionListOut(
        run_id=run_id,
        total=int(total),
        offset=offset,
        limit=limit,
        predictions=[
            PredictionOut(
                sample_id=sample.external_id,
                ordinal=sample.ordinal,
                task_type=str(sample.task_type),
                prompt=sample.prompt,
                images=list(sample.image_paths or []),
                ground_truth=sample.ground_truth,
                raw_output=prediction.raw_output,
                parsed_output=prediction.parsed_output,
                score=round(prediction.score, 4),
                outcome=str(prediction.outcome),
                scorer_name=prediction.scorer_name,
                score_detail=prediction.score_detail or {},
                latency_ms=round(prediction.latency_ms, 1),
                ttft_ms=round(prediction.ttft_ms, 1),
                tokens_out=prediction.tokens_out,
                difficulty=sample.difficulty,
                error_message=prediction.error_message,
            )
            for prediction, sample in rows
        ],
    )


@router.post("/runs/{run_id}/cancel")
async def cancel_run(run_id: str, session: AsyncSession = Depends(get_db)) -> dict[str, Any]:
    """Ask a Run to stop at its next Sample boundary.

    Cooperative: LM Studio cannot abort a generation already in flight, so the
    current Sample finishes first. The unload always runs, so cancelling never
    leaves weights resident.
    """
    run = await _require_run(session, run_id)
    if RunStatus(run.status).is_terminal:
        return {"run_id": run_id, "cancelled": False, "reason": "Run has already finished."}

    orchestrator.request_cancel(run_id)
    events.publish(run_id, "cancelling", message="Cancelling after the current sample…")
    return {"run_id": run_id, "cancelled": True}


@router.delete("/runs/{run_id}")
async def delete_run(
    run_id: str,
    confirm: Annotated[
        bool, Query(description="Must be true. Guards against accidental deletion.")
    ] = False,
    session: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Permanently delete a Run and every Prediction under it.

    A real delete, not a hidden flag: the rows go, and the disk space with them.
    Predictions cascade through the foreign key — which only works because SQLite
    has ``PRAGMA foreign_keys=ON`` set in ``app.db.session``, off by default and
    silently ignored otherwise.

    A Run still executing cannot be deleted. Removing the row from under the
    executor would leave it writing Predictions against a Run that no longer
    exists, and the GPU still occupied by a Model nothing is tracking.

    **Comparisons that used this Run go with it.** A Comparison is a statement
    about two Runs; with one of them gone it can no longer show the Sample
    Explorer, re-derive its interval, or export a Report — the parts people
    actually open it for. Keeping the Verdict alone was the earlier behaviour and
    it left rows that looked like findings and behaved like stubs.

    The Comparison's *other* Run is kept. That one is a measurement in its own
    right, it cost GPU time, and it can serve a later Comparison; deleting it
    would be destroying evidence to tidy up a conclusion. So this removes the
    conclusion and leaves the evidence, which is the same trade "delete a
    Comparison, keep both Runs" already makes in the other direction.

    The caller is told how many Comparisons will go before confirming.
    """
    run = await _require_run(session, run_id)

    if not confirm:
        raise ConfirmationRequiredError(
            "Deleting a run is permanent.",
            remedy="Re-send with ?confirm=true after confirming with the user.",
        )

    if not RunStatus(run.status).is_terminal:
        raise RunnerBusyError(
            "This run is still going.",
            remedy="Cancel it first, then delete it.",
        )

    predictions = (
        await session.execute(
            select(func.count()).select_from(Prediction).where(Prediction.run_id == run_id)
        )
    ).scalar_one()

    # Deleted before the Run, not after: `runs.comparison_id` and the two
    # `comparisons.*_run_id` columns point at each other, so removing the Run
    # first leaves a Comparison referencing a row that is going away inside the
    # same transaction — which `foreign_keys=ON` is entitled to refuse.
    doomed = list(
        (
            await session.execute(
                select(Comparison).where(
                    (Comparison.baseline_run_id == run_id) | (Comparison.candidate_run_id == run_id)
                )
            )
        )
        .scalars()
        .all()
    )
    for comparison in doomed:
        await session.delete(comparison)
    await session.flush()

    await session.delete(run)
    await session.commit()

    # The in-memory console history would otherwise outlive the Run it describes.
    events.reset(run_id)
    log.info(
        "run_deleted",
        run_id=run_id,
        predictions=int(predictions),
        comparisons_deleted=len(doomed),
    )

    return {
        "run_id": run_id,
        "deleted": True,
        "predictions_deleted": int(predictions),
        "comparisons_deleted": len(doomed),
    }


@router.delete("/runs")
async def delete_all_runs(
    confirm: Annotated[bool, Query(description="Must be true.")] = False,
    session: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Delete every finished Run, and every Comparison built on one.

    Offered because a few dozen exploratory Runs is the normal state of this
    screen after an afternoon's work, and deleting them one at a time is not a
    reasonable ask.

    Only a Run still executing is held back. Comparisons used to be: a Run some
    Comparison referenced was skipped, so that pressing this casually could not
    strip a stored Verdict of its evidence. That protection stopped meaning
    anything once deleting a single Run took its Comparisons with it — the
    Comparison cannot survive its Run either way, so refusing to sweep it up only
    left the list half-cleared and the reason invisible.
    """
    if not confirm:
        raise ConfirmationRequiredError(
            "Deleting every run is permanent.",
            remedy="Re-send with ?confirm=true after confirming with the user.",
        )

    runs = list((await session.execute(select(Run))).scalars().all())
    removable = [run for run in runs if RunStatus(run.status).is_terminal]
    removable_ids = {run.id for run in removable}
    kept_running = len(runs) - len(removable)

    # Comparisons first, for the same reason as the single-Run path: the two
    # tables reference each other, and dropping a Run out from under a
    # Comparison inside one transaction is something `foreign_keys=ON` may
    # refuse.
    doomed = [
        comparison
        for comparison in (await session.execute(select(Comparison))).scalars().all()
        if comparison.baseline_run_id in removable_ids
        or comparison.candidate_run_id in removable_ids
    ]
    for comparison in doomed:
        await session.delete(comparison)
    await session.flush()

    for run in removable:
        await session.delete(run)
        events.reset(run.id)
    await session.commit()

    log.info(
        "runs_cleared",
        deleted=len(removable),
        comparisons_deleted=len(doomed),
        kept_running=kept_running,
    )
    return {
        "deleted": len(removable),
        "comparisons_deleted": len(doomed),
        "kept_running": kept_running,
    }


@router.get("/runs/{run_id}/events")
async def stream_events(
    run_id: str, session: AsyncSession = Depends(get_db)
) -> EventSourceResponse:
    """Server-sent progress for one Run.

    History is replayed before live events, so attaching late — or refreshing the
    page mid-Run — shows everything that already happened rather than an empty
    console.
    """
    run = await _require_run(session, run_id)

    # Event channels live in memory, so a Run that finished before the last
    # restart has none. Without this the stream would block forever on a Run that
    # is already over, and the console would sit on "waiting for the runner" —
    # indistinguishable from a hang. Reconstruct the ending from the row instead.
    if RunStatus(run.status).is_terminal and not events.history(run_id):
        events.publish(
            run_id,
            str(run.status) if run.status != RunStatus.COMPLETED else "completed",
            message=run.error_message
            or "Run finished before this server started; live console output was not retained.",
            restored=True,
            mean_score=round(run.mean_score, 4),
            pass_count=run.pass_count,
            fail_count=run.fail_count,
            error_count=run.error_count,
        )

    async def publisher() -> Any:
        async for event in events.subscribe(run_id):
            # Serialised here rather than handed over as a dict: sse-starlette
            # stringifies a non-str payload with str(), which emits Python repr —
            # single-quoted keys, `None` instead of `null` — and every frame then
            # fails JSON.parse in the browser.
            yield {"event": event.type, "data": json.dumps(event.to_dict())}

    return EventSourceResponse(publisher())


async def _require_run(session: AsyncSession, run_id: str) -> Run:
    run = await session.get(Run, run_id)
    if run is None:
        raise RunNotFoundError(f"Run '{run_id}' does not exist.")
    return run
