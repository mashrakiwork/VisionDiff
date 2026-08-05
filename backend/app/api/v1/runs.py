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
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sse_starlette.sse import EventSourceResponse

from app.core.errors import (
    ConfirmationRequiredError,
    DatasetNotFoundError,
    ModelNotFoundError,
    ModelNotVisionCapableError,
    RunnerBusyError,
    RunNotFoundError,
)
from app.core.glossary import ReasoningEffort, RunStatus
from app.core.logging import get_logger
from app.db.base import as_utc_iso
from app.db.models import Dataset, Prediction, Run, Sample
from app.db.session import get_db
from app.lmstudio.client import LMStudioClient
from app.runs import events, orchestrator
from app.runs.executor import execute_run
from app.runs.fingerprint import RunParameters, compute_fingerprint

log = get_logger(__name__)

router = APIRouter(tags=["runs"])

_NS = ConfigDict(protected_namespaces=())

#: Background tasks are held here so the event loop keeps a strong reference.
#: Without it a Run can be garbage collected mid-flight, which fails silently.
_tasks: set[asyncio.Task[None]] = set()

#: Generation budget per Sample.
#:
#: Sized for reasoning Models, not for the answer. A terse Model spends two tokens
#: replying "4"; Gemma 4 26B A4B spends three to five hundred thinking first and
#: then answers. At the old budget of 512 it was cut off mid-thought on 75 of 120
#: Samples, every one of which scored zero — so the Comparison was measuring
#: whether a Model's reasoning fitted in the budget rather than whether it could
#: see. The budget has to clear the *slowest thinker*, not the average answer.
#:
#: It costs nothing when unused: generation stops at the stop token, so a Model
#: that answers in two tokens takes exactly as long as it did before.
DEFAULT_MAX_TOKENS = 4096

#: Tokens reserved for the prompt when checking ``max_tokens`` against
#: ``context_length``.
#:
#: The budget and the context are separate numbers, and the second bounds the
#: first: generation stops when the *whole* conversation fills the window, so a
#: Run at ``max_tokens = context_length`` really has ``context_length - prompt``.
#: Asking for 16384 of a 16384 window silently became 16227, which shows up as a
#: Sample cut off at a number the user never chose.
#:
#: 1024 rather than a measured figure because the prompt cost is not knowable
#: here — it depends on the Model's vision encoder, which tokenises the same image
#: to 157 on Gemma 4 26B and 284 on Qwen3-VL-2B. This is a sanity bound against
#: an impossible request, not an accounting of one.
PROMPT_HEADROOM_TOKENS = 1024


class CreateRunRequest(BaseModel):
    model_config = _NS

    model_key: str = Field(min_length=1)
    dataset_slug: str = Field(min_length=1)

    #: Decode parameters. The defaults are the reproducible ones — temperature 0
    #: and a fixed seed — and every value here feeds the Fingerprint.
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int = Field(default=1234)
    max_tokens: int = Field(default=DEFAULT_MAX_TOKENS, ge=1, le=32_768)
    context_length: int = Field(default=16_384, ge=512, le=1_048_576)

    #: The rest of the sampler. Defaulted *inert* — no top-k, no nucleus, no
    #: minimum probability — so the only knobs with an effect are the two a reader
    #: can reason about. Inert is not the same as absent: these are sent on every
    #: request, because omitting them hands the decision to whatever the local
    #: LM Studio defaults to and leaves no record of what ran.
    top_k: int = Field(default=0, ge=0, le=500)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    min_p: float = Field(default=0.0, ge=0.0, le=1.0)

    #: 1.1, not 1.0, and this one is a measured default rather than a neutral one.
    #: Greedy decoding with no penalty lets a reasoning Model loop until its budget
    #: is gone: Gemma 4 26B A4B answered ``count-0002`` with 6 after 2249 tokens
    #: without it and 7 — the correct count — after 1802 with it, and on
    #: ``count-0017`` it produced no answer whatsoever inside 16k tokens. A run
    #: that returns nothing is not a measurement, and a penalty is a deterministic
    #: function of the tokens already emitted, so this buys termination without
    #: costing reproducibility. Set it to 1.0 to disable.
    repeat_penalty: float = Field(default=1.1, ge=1.0, le=2.0)

    #: Whether the Model thinks first. ``default`` sends nothing and lets the Model
    #: decide; see :class:`app.core.glossary.ReasoningEffort`.
    reasoning_effort: ReasoningEffort = ReasoningEffort.DEFAULT

    @model_validator(mode="after")
    def _budget_fits_in_context(self) -> CreateRunRequest:
        """Reject a budget the context cannot actually grant.

        Caught here rather than clamped, because clamping would run the Run under
        conditions the user did not choose and record those conditions in the
        Fingerprint as though they had.
        """
        if self.max_tokens + PROMPT_HEADROOM_TOKENS > self.context_length:
            raise ValueError(
                f"max_tokens {self.max_tokens} leaves no room for the prompt in a "
                f"{self.context_length}-token context. Lower the budget, or raise "
                f"the context to at least {self.max_tokens + PROMPT_HEADROOM_TOKENS}."
            )
        return self


class RunOut(BaseModel):
    model_config = _NS

    id: str
    status: str
    fingerprint: str
    run_seq: int
    error_message: str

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
    total_wall_clock_ms: float

    scorecard: dict[str, Any]
    environment: dict[str, Any]

    created_at: str
    started_at: str | None
    completed_at: str | None

    @classmethod
    def from_row(cls, run: Run, dataset: Dataset | None) -> RunOut:
        return cls(
            id=run.id,
            status=str(run.status),
            fingerprint=run.fingerprint,
            run_seq=run.run_seq,
            error_message=run.error_message,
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
        await session.execute(select(Dataset).where(Dataset.slug == request.dataset_slug))
    ).scalar_one_or_none()
    if dataset is None:
        raise DatasetNotFoundError(f"Dataset '{request.dataset_slug}' does not exist.")

    async with LMStudioClient() as client:
        record = await client.get_model(request.model_key)
    if record is None:
        raise ModelNotFoundError(
            f"Model '{request.model_key}' is not downloaded.",
            remedy="Download it from the Models page first.",
        )
    if not record.is_vision:
        # Enforced in the backend so no UI path can route a text-only Model into
        # a Run — the same guarantee the catalog filter makes.
        raise ModelNotVisionCapableError(
            f"'{record.display_name or record.key}' cannot accept images.",
            remedy="Pick a vision-capable model.",
        )

    parameters = RunParameters(
        model_key=record.key,
        model_variant=record.variant,
        dataset_slug=dataset.slug,
        dataset_version=dataset.version,
        dataset_content_hash=dataset.content_hash,
        temperature=request.temperature,
        seed=request.seed,
        max_tokens=request.max_tokens,
        context_length=request.context_length,
        top_k=request.top_k,
        top_p=request.top_p,
        min_p=request.min_p,
        repeat_penalty=request.repeat_penalty,
        reasoning_effort=str(request.reasoning_effort),
    )
    fingerprint = compute_fingerprint(parameters)

    # Re-runs never overwrite: each gets the next run_seq, which is what makes
    # run-to-run non-determinism measurable rather than invisible.
    previous = (
        await session.execute(
            select(func.count()).select_from(Run).where(Run.fingerprint == fingerprint)
        )
    ).scalar_one()

    run = Run(
        fingerprint=fingerprint,
        run_seq=int(previous) + 1,
        dataset_id=dataset.id,
        model_key=record.key,
        model_variant=record.variant,
        model_display_name=record.display_name,
        model_publisher=record.publisher,
        model_quantization=record.quantization,
        model_params=record.params,
        model_size_bytes=record.size_bytes,
        temperature=request.temperature,
        seed=request.seed,
        max_tokens=request.max_tokens,
        context_length=request.context_length,
        top_k=request.top_k,
        top_p=request.top_p,
        min_p=request.min_p,
        repeat_penalty=request.repeat_penalty,
        reasoning_effort=request.reasoning_effort,
        status=RunStatus.QUEUED,
    )
    session.add(run)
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

    return RunListOut(
        runs=[RunOut.from_row(run, datasets.get(run.dataset_id)) for run in runs],
        total=int(total),
    )


@router.get("/runs/{run_id}", response_model=RunOut)
async def get_run(run_id: str, session: AsyncSession = Depends(get_db)) -> RunOut:
    run = await _require_run(session, run_id)
    return RunOut.from_row(run, await session.get(Dataset, run.dataset_id))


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

    await session.delete(run)
    await session.commit()

    # The in-memory console history would otherwise outlive the Run it describes.
    events.reset(run_id)
    log.info("run_deleted", run_id=run_id, predictions=int(predictions))

    return {"run_id": run_id, "deleted": True, "predictions_deleted": int(predictions)}


@router.delete("/runs")
async def delete_all_runs(
    confirm: Annotated[bool, Query(description="Must be true.")] = False,
    session: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Delete every finished Run. A Run in progress is left alone.

    Offered because a few dozen exploratory Runs is the normal state of this
    screen after an afternoon's work, and deleting them one at a time is not a
    reasonable ask.
    """
    if not confirm:
        raise ConfirmationRequiredError(
            "Deleting every run is permanent.",
            remedy="Re-send with ?confirm=true after confirming with the user.",
        )

    runs = list((await session.execute(select(Run))).scalars().all())
    removable = [run for run in runs if RunStatus(run.status).is_terminal]

    for run in removable:
        await session.delete(run)
        events.reset(run.id)
    await session.commit()

    log.info("runs_cleared", deleted=len(removable), kept=len(runs) - len(removable))
    return {
        "deleted": len(removable),
        "kept_running": len(runs) - len(removable),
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
