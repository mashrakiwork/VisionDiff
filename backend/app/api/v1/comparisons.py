"""Comparisons: create, watch, read the Verdict, browse the Transitions.

A Comparison is created synchronously — the Comparison row and whichever Runs it
needs to execute, in one transaction — then finished by a background task that
holds the runner lock across every side needing the GPU. A side may instead point
at a Run that already completed, in which case nothing is re-measured; when both
do, no lock is taken and the whole thing is arithmetic over stored rows.

Progress is read from the Comparison's status and from whichever Run is currently
executing, which has its own SSE console at ``/runs/{id}/events``.

There is deliberately no second event stream here. A Run emits an event every
second or two and needs SSE; a Comparison changes state four times over several
minutes, and polling one small row for that is honest rather than lazy. The live
detail a user actually watches is the active Run's console, which already exists.
"""

from __future__ import annotations

import asyncio
from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, Query
from pydantic import BaseModel, ConfigDict, model_validator
from sqlalchemy import and_, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from app.api.v1.runs import SHORT_ID_CHARS, RunOut
from app.comparison.executor import execute_comparison
from app.comparison.stats import Interval, mcnemar_exact_p
from app.comparison.verdict import describe_verdict
from app.core.errors import (
    ComparisonNotFoundError,
    ConfirmationRequiredError,
    DatasetNotFoundError,
    RunnerBusyError,
    RunNotComparableError,
    RunNotFoundError,
)
from app.core.glossary import ComparisonStatus, Role, RunStatus, Transition, Verdict
from app.core.logging import get_logger
from app.db.base import as_utc_iso
from app.db.models import Comparison, Dataset, Prediction, Run, Sample, SampleDiff
from app.db.session import get_db
from app.runs import events, orchestrator
from app.runs.creation import RunConditions, build_run, resolve_vision_model
from app.runs.fingerprint import (
    RunParameters as FingerprintParameters,
)
from app.runs.fingerprint import compute_comparison_fingerprint, compute_fingerprint

log = get_logger(__name__)

router = APIRouter(tags=["comparisons"])

_NS = ConfigDict(protected_namespaces=())

#: Background tasks are held here so the event loop keeps a strong reference.
#: Without it a Comparison can be garbage collected mid-flight, silently.
_tasks: set[asyncio.Task[None]] = set()


class ComparisonSide(BaseModel):
    """One half of a Comparison: a Model to run now, or a Run already finished.

    Exactly one of the two must be given. Reusing a finished Run is not a
    shortcut — a Run *is* the measurement, it took real GPU time, and re-taking
    it to answer a question already answered on disk is waste. What reuse costs
    is adjacency: two Runs recorded weeks apart were measured on whatever the
    machine was doing at the time, and that difference is reported on the Report
    rather than assumed away.
    """

    model_config = _NS

    model_key: str | None = None
    run_id: str | None = None

    #: Decode conditions for this side. ``None`` means the Comparison's shared
    #: conditions, which is the normal case. Ignored entirely when ``run_id`` is
    #: given: a finished Run already ran under conditions of its own and they
    #: cannot be changed retroactively.
    conditions: RunConditions | None = None

    @model_validator(mode="after")
    def _exactly_one_source(self) -> ComparisonSide:
        if bool(self.model_key) == bool(self.run_id):
            raise ValueError(
                "Give either model_key — to run this side now — or run_id, to reuse a "
                "finished run. Not both, and not neither."
            )
        return self


class CreateComparisonRequest(RunConditions):
    """Two sides, one Dataset, and the conditions any new Run executes under.

    The inherited fields are the *shared* conditions, and they are what both
    sides use unless a side overrides them. Sharing is the default because the
    cleanest comparison holds everything but the Model constant.

    Overriding is nevertheless allowed, because forcing the conditions equal is
    not automatically the fairer test: a reasoning Model held to a terse Model's
    token budget is cut off before it answers and scores zero, which measures the
    budget rather than the Model. Both directions are a form of unfairness, so
    the tool refuses to pick for you — it records what each side actually got and
    says plainly, on the Verdict, when the two differ.
    """

    baseline: ComparisonSide
    candidate: ComparisonSide

    #: Optional when either side reuses a Run: the Dataset is then whatever that
    #: Run measured, and supplying a different one is an error rather than a
    #: silent override.
    dataset_slug: str = ""


class MatrixOut(BaseModel):
    """The Regression Matrix as counts, plus what they add up to."""

    both_pass: int
    both_fail: int
    fixed: int
    broke: int
    #: Samples both Runs answered. The denominator for every cell.
    paired: int
    #: Samples where the two Models disagreed. The only ones carrying information
    #: about which is better on a pass/fail reading.
    discordant: int
    #: Two-sided exact McNemar p-value over ``fixed`` versus ``broke``.
    #:
    #: Derived on read rather than stored, because it is a pure function of two
    #: columns that are — which keeps it reproducible from stored data without a
    #: column that could drift out of step with them.
    discordant_p_value: float


class ComparisonOut(BaseModel):
    model_config = _NS

    id: str
    #: The first :data:`~app.api.v1.runs.SHORT_ID_CHARS` of ``id``, for the same
    #: reason a Run has one: four comparisons of the same pair over the same
    #: Dataset in one afternoon are otherwise indistinguishable by eye, and
    #: ``run_seq`` counts only those sharing a Fingerprint.
    short_id: str
    status: str
    fingerprint: str
    run_seq: int
    error_message: str

    dataset_slug: str
    dataset_version: str
    sample_count: int

    baseline: RunOut | None
    candidate: RunOut | None

    #: Whether each side was an existing Run rather than one this Comparison
    #: executed. Derived from which Comparison created the Run, so it stays true
    #: however many Comparisons later reuse it.
    baseline_reused: bool
    candidate_reused: bool

    #: Whether both sides decoded under identical conditions.
    #:
    #: They usually do, and when they do not the difference is a real confound
    #: that the Verdict has to be read against — so it is computed from the two
    #: stored Runs rather than trusted from the request that created them.
    conditions_match: bool
    #: The parameters that differ, named, e.g. ``["max_tokens", "reasoning_effort"]``.
    condition_differences: list[str]

    verdict: str | None
    #: The Verdict with its evidence attached, as one line. Rendered verbatim, so
    #: the interval and the denominator travel wherever the word does.
    verdict_summary: str
    score_delta: float
    ci_low: float
    ci_high: float
    ci_confidence: float
    bootstrap_iterations: int

    matrix: MatrixOut

    created_at: str
    started_at: str | None
    completed_at: str | None

    @classmethod
    def from_row(
        cls,
        comparison: Comparison,
        dataset: Dataset | None,
        baseline: Run | None,
        candidate: Run | None,
    ) -> ComparisonOut:
        paired = (
            comparison.both_pass_count
            + comparison.both_fail_count
            + comparison.fixed_count
            + comparison.broke_count
        )
        differences = _condition_differences(baseline, candidate)
        # Rebuilt from the stored columns rather than carried over from the run,
        # which is the whole claim: the same rows re-derive the same sentence.
        interval = Interval(
            delta=comparison.score_delta,
            low=comparison.ci_low,
            high=comparison.ci_high,
            confidence=comparison.ci_confidence,
            iterations=comparison.bootstrap_iterations,
            n=paired,
        )

        return cls(
            id=comparison.id,
            short_id=comparison.id[:SHORT_ID_CHARS],
            status=str(comparison.status),
            fingerprint=comparison.fingerprint,
            run_seq=comparison.run_seq,
            error_message=comparison.error_message,
            dataset_slug=dataset.slug if dataset else "",
            dataset_version=dataset.version if dataset else "",
            sample_count=dataset.sample_count if dataset else 0,
            baseline=RunOut.from_row(baseline, dataset) if baseline else None,
            candidate=RunOut.from_row(candidate, dataset) if candidate else None,
            baseline_reused=bool(baseline and baseline.comparison_id != comparison.id),
            candidate_reused=bool(candidate and candidate.comparison_id != comparison.id),
            conditions_match=not differences,
            condition_differences=differences,
            verdict=str(comparison.verdict) if comparison.verdict else None,
            verdict_summary=(
                describe_verdict(Verdict(comparison.verdict), interval)
                if comparison.verdict
                else ""
            ),
            score_delta=round(comparison.score_delta, 4),
            ci_low=round(comparison.ci_low, 4),
            ci_high=round(comparison.ci_high, 4),
            ci_confidence=comparison.ci_confidence,
            bootstrap_iterations=comparison.bootstrap_iterations,
            matrix=MatrixOut(
                both_pass=comparison.both_pass_count,
                both_fail=comparison.both_fail_count,
                fixed=comparison.fixed_count,
                broke=comparison.broke_count,
                paired=paired,
                discordant=comparison.fixed_count + comparison.broke_count,
                discordant_p_value=round(
                    mcnemar_exact_p(comparison.fixed_count, comparison.broke_count), 4
                ),
            ),
            created_at=as_utc_iso(comparison.created_at) or "",
            started_at=as_utc_iso(comparison.started_at),
            completed_at=as_utc_iso(comparison.completed_at),
        )


#: Every decode parameter that could make two sides answer differently.
#:
#: Listed explicitly rather than diffed over the whole row: `created_at`,
#: `run_seq` and the Model itself differ on every honest Comparison, and a naive
#: column diff would flag all of them.
_CONDITION_FIELDS = (
    "temperature",
    "seed",
    "max_tokens",
    "context_length",
    "top_k",
    "top_p",
    "min_p",
    "repeat_penalty",
    "reasoning_effort",
    "prompt_template_version",
    "scorer_registry_version",
    "image_normalization_version",
)


def _condition_differences(baseline: Run | None, candidate: Run | None) -> list[str]:
    """Which conditions the two sides did not share. Empty is the good case."""
    if baseline is None or candidate is None:
        return []
    return [
        field
        for field in _CONDITION_FIELDS
        if getattr(baseline, field) != getattr(candidate, field)
    ]


class ComparisonListOut(BaseModel):
    comparisons: list[ComparisonOut]
    total: int


@router.post("/comparisons", response_model=ComparisonOut, status_code=201)
async def create_comparison(
    request: Annotated[CreateComparisonRequest, Body()],
    session: AsyncSession = Depends(get_db),
) -> ComparisonOut:
    """Create a Comparison and execute whichever of its sides is not already done.

    Everything checkable without the GPU is checked here, synchronously, so a
    text-only Model, a missing Dataset or an unusable Run surfaces on the button
    rather than ten seconds into a Run.

    **The same Model on both sides is allowed, deliberately.** It is the only way
    to measure a Model's own run-to-run variance, and a Verdict resting on a
    delta smaller than that variance is not a finding — so the tool has to be
    able to measure it. The same *Run* on both sides is refused, because it looks
    like that check and is not one: a Run compared with itself agrees everywhere
    by construction and measures nothing.
    """
    reused = await _resolve_reused_runs(session, request)
    dataset = await _resolve_dataset(session, request, reused)

    # The GPU is only needed for a side that has to be executed. A Comparison
    # between two finished Runs is pure arithmetic over rows already on disk, so
    # refusing it because something else is running would be a lock held for no
    # reason.
    if len(reused) < 2 and orchestrator.get_runner_state().busy:
        raise RunnerBusyError(
            "A run is already in progress.",
            remedy=(
                "Wait for it to finish, or pick finished runs for both sides — "
                "comparing two existing runs needs no GPU."
            ),
        )

    records = {
        role: await resolve_vision_model(side.model_key or "")
        for role, side in ((Role.BASELINE, request.baseline), (Role.CANDIDATE, request.candidate))
        if role not in reused
    }

    comparison = Comparison(
        fingerprint="",  # Filled below, once both sides have a Fingerprint.
        dataset_id=dataset.id,
        status=ComparisonStatus.QUEUED,
    )
    session.add(comparison)
    await session.flush()

    sides: dict[Role, Run] = dict(reused)
    for role, side in (
        (Role.BASELINE, request.baseline),
        (Role.CANDIDATE, request.candidate),
    ):
        if role in sides:
            continue
        sides[role] = await build_run(
            session,
            record=records[role],
            dataset=dataset,
            # A side with no conditions of its own uses the shared ones. This is
            # the only place the two can diverge, and `conditions_match` on the
            # response is what reports it afterwards.
            conditions=side.conditions or request,
            comparison_id=comparison.id,
            role=role,
        )
    await session.flush()

    baseline, candidate = sides[Role.BASELINE], sides[Role.CANDIDATE]
    comparison.baseline_run_id = baseline.id
    comparison.candidate_run_id = candidate.id
    comparison.fingerprint = compute_comparison_fingerprint(
        baseline.fingerprint, candidate.fingerprint
    )
    # Like a Run's, a Comparison's Fingerprint is not unique: re-running the same
    # pair is how run-to-run variance is measured, so it takes the next seq.
    previous = (
        await session.execute(
            select(func.count())
            .select_from(Comparison)
            .where(Comparison.fingerprint == comparison.fingerprint)
            .where(Comparison.id != comparison.id)
        )
    ).scalar_one()
    comparison.run_seq = int(previous) + 1
    await session.commit()

    for role, run in sides.items():
        if role in reused:
            continue
        events.publish(
            run.id,
            "queued",
            message=f"Queued as the {role.value} of a comparison.",
            model=run.model_key,
            dataset=dataset.slug,
        )

    task = asyncio.create_task(execute_comparison(comparison.id))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)

    return ComparisonOut.from_row(comparison, dataset, baseline, candidate)


async def _resolve_reused_runs(
    session: AsyncSession, request: CreateComparisonRequest
) -> dict[Role, Run]:
    """Load and vet whichever sides point at an existing Run.

    Vetting is strict because every rejection here corresponds to a Verdict that
    would otherwise be computed over something that is not a comparison.
    """
    reused: dict[Role, Run] = {}
    for role, side in (
        (Role.BASELINE, request.baseline),
        (Role.CANDIDATE, request.candidate),
    ):
        if not side.run_id:
            continue
        run = await session.get(Run, side.run_id)
        if run is None:
            raise RunNotFoundError(f"Run '{side.run_id}' does not exist.")
        if run.status != RunStatus.COMPLETED:
            raise RunNotComparableError(
                f"That run ended as '{run.status}', so it did not measure the whole dataset.",
                remedy="Pick a completed run, or run this side again.",
            )
        reused[role] = run

    if len(reused) == 2 and reused[Role.BASELINE].id == reused[Role.CANDIDATE].id:
        raise RunNotComparableError(
            "Both sides point at the same run, which agrees with itself on every sample.",
            remedy=(
                "To measure a model's own variance, run it twice and compare the two runs — "
                "or pick the same model on both sides and let the comparison run it twice."
            ),
        )

    if len(reused) == 2 and reused[Role.BASELINE].dataset_id != reused[Role.CANDIDATE].dataset_id:
        raise RunNotComparableError(
            "Those two runs measured different datasets, so their samples cannot be paired.",
            remedy="Pick two runs over the same dataset.",
        )
    return reused


async def _resolve_dataset(
    session: AsyncSession, request: CreateComparisonRequest, reused: dict[Role, Run]
) -> Dataset:
    """The Dataset both sides must be over.

    A reused Run fixes it: the Run measured what it measured, and a request that
    names a different Dataset is a mistake worth surfacing rather than a
    preference to honour.
    """
    if reused:
        anchor = await session.get(Dataset, next(iter(reused.values())).dataset_id)
        if anchor is None:  # pragma: no cover - the FK is RESTRICT.
            raise DatasetNotFoundError("The dataset that run measured no longer exists.")
        if request.dataset_slug and request.dataset_slug != anchor.slug:
            raise RunNotComparableError(
                f"That run measured '{anchor.slug}', not '{request.dataset_slug}'.",
                remedy=f"Compare over '{anchor.slug}', or pick a run over the other dataset.",
            )
        return anchor

    if not request.dataset_slug:
        raise DatasetNotFoundError(
            "No dataset was given.",
            remedy="Pick a dataset, or reuse a finished run — which carries its own.",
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
    return dataset


@router.get("/comparisons", response_model=ComparisonListOut)
async def list_comparisons(
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    session: AsyncSession = Depends(get_db),
) -> ComparisonListOut:
    """Recent Comparisons, newest first.

    The Datasets and Runs are loaded in two batched queries rather than three per
    row. That is not premature: the list is polled while a Comparison executes,
    the executor is committing a Prediction per Sample against the same SQLite
    file at the time, and a fifty-row page issuing a hundred and fifty extra
    round trips into that contention took seconds to come back — long enough that
    a newly created Comparison appeared to be missing from the list.
    """
    total = (await session.execute(select(func.count()).select_from(Comparison))).scalar_one()
    comparisons = list(
        (
            await session.execute(
                select(Comparison).order_by(Comparison.created_at.desc()).limit(limit)
            )
        )
        .scalars()
        .all()
    )
    if not comparisons:
        return ComparisonListOut(comparisons=[], total=int(total))

    datasets = {
        row.id: row
        for row in (
            await session.execute(
                select(Dataset).where(Dataset.id.in_({c.dataset_id for c in comparisons}))
            )
        )
        .scalars()
        .all()
    }
    wanted = {
        run_id
        for comparison in comparisons
        for run_id in (comparison.baseline_run_id, comparison.candidate_run_id)
        if run_id
    }
    runs = {
        row.id: row
        for row in (await session.execute(select(Run).where(Run.id.in_(wanted)))).scalars().all()
    }

    return ComparisonListOut(
        comparisons=[
            ComparisonOut.from_row(
                comparison,
                datasets.get(comparison.dataset_id),
                runs.get(comparison.baseline_run_id or ""),
                runs.get(comparison.candidate_run_id or ""),
            )
            for comparison in comparisons
        ],
        total=int(total),
    )


@router.get("/comparisons/{comparison_id}", response_model=ComparisonOut)
async def get_comparison(
    comparison_id: str, session: AsyncSession = Depends(get_db)
) -> ComparisonOut:
    return await _render(session, await _require_comparison(session, comparison_id))


class SideOut(BaseModel):
    """One Model's answer to one Sample, as the Sample Explorer needs it."""

    raw_output: str
    parsed_output: Any
    score: float
    outcome: str
    scorer_name: str
    score_detail: dict[str, Any]
    latency_ms: float
    ttft_ms: float
    tokens_out: int
    error_message: str


class SampleDiffOut(BaseModel):
    sample_id: str
    ordinal: int
    task_type: str
    prompt: str
    images: list[str]
    ground_truth: Any
    difficulty: str

    transition: str
    baseline_score: float
    candidate_score: float
    score_delta: float
    latency_delta_ms: float

    baseline: SideOut | None
    candidate: SideOut | None


class SampleDiffListOut(BaseModel):
    comparison_id: str
    samples: list[SampleDiffOut]
    total: int
    offset: int
    limit: int


@router.get("/comparisons/{comparison_id}/samples", response_model=SampleDiffListOut)
async def list_sample_diffs(
    comparison_id: str,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    transition: Annotated[Transition | None, Query()] = None,
    session: AsyncSession = Depends(get_db),
) -> SampleDiffListOut:
    """One page of Transitions, in evaluation order, with both answers attached.

    Filterable by Transition, because *"show me only what the candidate broke"*
    is the first thing anyone asks of a regression report and it should be one
    request rather than a client-side scan of 120 rows. The filter is typed as
    the enum so an unrecognised value is a 422 rather than an empty page — an
    empty page here reads as "no regressions", which is the most dangerous
    possible way for this endpoint to be wrong.

    Both Predictions are outer-joined: a Run deleted from the Runs page nulls the
    Comparison's reference to it, and the stored Transitions are still meaningful
    without the raw text behind them. Showing the Transition with an empty answer
    beats hiding the Sample.
    """
    comparison = await _require_comparison(session, comparison_id)

    conditions = [SampleDiff.comparison_id == comparison_id]
    if transition is not None:
        conditions.append(SampleDiff.transition == transition)

    total = (
        await session.execute(select(func.count()).select_from(SampleDiff).where(*conditions))
    ).scalar_one()

    baseline_prediction = aliased(Prediction)
    candidate_prediction = aliased(Prediction)

    rows = list(
        (
            await session.execute(
                select(SampleDiff, Sample, baseline_prediction, candidate_prediction)
                .join(Sample, Sample.id == SampleDiff.sample_id)
                .outerjoin(
                    baseline_prediction,
                    and_(
                        baseline_prediction.run_id == comparison.baseline_run_id,
                        baseline_prediction.sample_id == SampleDiff.sample_id,
                    ),
                )
                .outerjoin(
                    candidate_prediction,
                    and_(
                        candidate_prediction.run_id == comparison.candidate_run_id,
                        candidate_prediction.sample_id == SampleDiff.sample_id,
                    ),
                )
                .where(*conditions)
                .order_by(Sample.ordinal)
                .offset(offset)
                .limit(limit)
            )
        ).all()
    )

    return SampleDiffListOut(
        comparison_id=comparison_id,
        total=int(total),
        offset=offset,
        limit=limit,
        samples=[
            SampleDiffOut(
                sample_id=sample.external_id,
                ordinal=sample.ordinal,
                task_type=str(sample.task_type),
                prompt=sample.prompt,
                images=list(sample.image_paths or []),
                ground_truth=sample.ground_truth,
                difficulty=sample.difficulty,
                transition=str(diff.transition),
                baseline_score=round(diff.baseline_score, 4),
                candidate_score=round(diff.candidate_score, 4),
                score_delta=round(diff.score_delta, 4),
                latency_delta_ms=round(diff.latency_delta_ms, 1),
                baseline=_side(base),
                candidate=_side(cand),
            )
            for diff, sample, base, cand in rows
        ],
    )


def _side(prediction: Prediction | None) -> SideOut | None:
    if prediction is None:
        return None
    return SideOut(
        raw_output=prediction.raw_output,
        parsed_output=prediction.parsed_output,
        score=round(prediction.score, 4),
        outcome=str(prediction.outcome),
        scorer_name=prediction.scorer_name,
        score_detail=prediction.score_detail or {},
        latency_ms=round(prediction.latency_ms, 1),
        ttft_ms=round(prediction.ttft_ms, 1),
        tokens_out=prediction.tokens_out,
        error_message=prediction.error_message,
    )


@router.post("/comparisons/{comparison_id}/cancel")
async def cancel_comparison(
    comparison_id: str, session: AsyncSession = Depends(get_db)
) -> dict[str, Any]:
    """Stop a Comparison at the executing Run's next Sample boundary.

    Cooperative, like a Run's cancel: LM Studio cannot abort a generation already
    in flight. No Verdict is computed from a Comparison that was stopped — a
    partial Dataset is not the Dataset the Verdict would claim to be about — but
    both Runs keep whatever Samples they measured.
    """
    comparison = await _require_comparison(session, comparison_id)
    if ComparisonStatus(comparison.status).is_terminal:
        return {
            "comparison_id": comparison_id,
            "cancelled": False,
            "reason": "This comparison has already finished.",
        }

    orchestrator.request_cancel(comparison_id)
    for run_id in (comparison.baseline_run_id, comparison.candidate_run_id):
        if run_id:
            events.publish(run_id, "cancelling", message="Cancelling after the current sample…")
    return {"comparison_id": comparison_id, "cancelled": True}


@router.delete("/comparisons/{comparison_id}")
async def delete_comparison(
    comparison_id: str,
    confirm: Annotated[
        bool, Query(description="Must be true. Guards against accidental deletion.")
    ] = False,
    session: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Permanently delete a Comparison and its Transitions. The Runs are kept.

    Deliberately narrow. A Run is a measurement that cost real GPU time, it can
    serve as a side of any number of later Comparisons, and either of these two
    may already have done so. Deleting a conclusion is cheap to recompute;
    deleting the evidence is not. The Runs are therefore detached and stay on the
    Runs page, where they can be reused or deleted individually.
    """
    comparison = await _require_comparison(session, comparison_id)

    if not confirm:
        raise ConfirmationRequiredError(
            "Deleting a comparison is permanent.",
            remedy="Re-send with ?confirm=true after confirming with the user.",
        )

    if not ComparisonStatus(comparison.status).is_terminal:
        raise RunnerBusyError(
            "This comparison is still going.",
            remedy="Cancel it first, then delete it.",
        )

    kept = sum(1 for run_id in (comparison.baseline_run_id, comparison.candidate_run_id) if run_id)
    await session.delete(comparison)
    await session.commit()

    log.info("comparison_deleted", comparison_id=comparison_id, runs_kept=kept)
    return {"comparison_id": comparison_id, "deleted": True, "runs_kept": kept}


@router.delete("/comparisons")
async def delete_all_comparisons(
    confirm: Annotated[bool, Query(description="Must be true.")] = False,
    session: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Delete every finished Comparison. **Every Run is kept.**

    The counterpart of "clear all runs", and safe for the same reason deleting
    one Comparison is: a Verdict is a conclusion, cheap to recompute from Runs
    that are left exactly where they were. Nothing here touches a measurement.

    Only one kind is held back — a Comparison still executing, which would leave
    its executor writing Transitions against a row that no longer exists.
    """
    if not confirm:
        raise ConfirmationRequiredError(
            "Deleting every comparison is permanent.",
            remedy="Re-send with ?confirm=true after confirming with the user.",
        )

    comparisons = list((await session.execute(select(Comparison))).scalars().all())
    removable = [row for row in comparisons if ComparisonStatus(row.status).is_terminal]
    kept_running = len(comparisons) - len(removable)

    runs_kept = len(
        {
            run_id
            for row in removable
            for run_id in (row.baseline_run_id, row.candidate_run_id)
            if run_id
        }
    )
    for row in removable:
        await session.delete(row)
    await session.commit()

    log.info(
        "comparisons_cleared",
        deleted=len(removable),
        kept_running=kept_running,
        runs_kept=runs_kept,
    )
    return {"deleted": len(removable), "kept_running": kept_running, "runs_kept": runs_kept}


async def _render(session: AsyncSession, comparison: Comparison) -> ComparisonOut:
    dataset = await session.get(Dataset, comparison.dataset_id)
    baseline = (
        await session.get(Run, comparison.baseline_run_id) if comparison.baseline_run_id else None
    )
    candidate = (
        await session.get(Run, comparison.candidate_run_id) if comparison.candidate_run_id else None
    )
    return ComparisonOut.from_row(comparison, dataset, baseline, candidate)


async def _require_comparison(session: AsyncSession, comparison_id: str) -> Comparison:
    comparison = await session.get(Comparison, comparison_id)
    if comparison is None:
        raise ComparisonNotFoundError(f"Comparison '{comparison_id}' does not exist.")
    return comparison


# --- cache lookup ---------------------------------------------------------------


class PreviewRequest(CreateComparisonRequest):
    """The same body as a create, asked as a question instead of an instruction.

    Identical on purpose: a preview whose fields could drift from the create it
    predicts would answer about a different experiment than the one the button
    would start, which is worse than not answering.
    """


class CachedComparisonOut(BaseModel):
    """A finished Comparison that already answers the question being set up."""

    id: str
    short_id: str
    run_seq: int
    verdict: str | None
    verdict_summary: str
    score_delta: float
    created_at: str


class PreviewOut(BaseModel):
    """What running this would be, and whether it has been run before."""

    #: The Fingerprint the Comparison *would* get. Shown live as options change,
    #: so the identity of an experiment is visible before it costs anything.
    fingerprint: str
    baseline_fingerprint: str
    candidate_fingerprint: str

    #: Earlier Comparisons with this Fingerprint, newest first. A match is not a
    #: reason to refuse — re-running the same pair is how run-to-run variance is
    #: measured, and the next one takes ``run_seq`` + 1 rather than overwriting.
    cached: list[CachedComparisonOut]
    #: What the next run of this Fingerprint would be numbered.
    next_run_seq: int


@router.post("/comparisons/preview", response_model=PreviewOut)
async def preview_comparison(
    request: Annotated[PreviewRequest, Body()],
    session: AsyncSession = Depends(get_db),
) -> PreviewOut:
    """Compute the Fingerprint this Comparison would have, and look it up.

    Called as the New Comparison form changes, so a result already on disk is
    offered *before* anything is pressed rather than discovered twenty minutes
    later. Nothing is created and no GPU is touched.

    A reused side contributes the Fingerprint of the Run it points at, which is
    the Fingerprint that Run was executed under — so reusing a Run and re-running
    the same Model under the same conditions produce the same Comparison
    Fingerprint, as they should: it is the same experiment either way.
    """
    reused = await _resolve_reused_runs(session, request)
    dataset = await _resolve_dataset(session, request, reused)

    fingerprints: dict[Role, str] = {}
    for role, side in (
        (Role.BASELINE, request.baseline),
        (Role.CANDIDATE, request.candidate),
    ):
        if role in reused:
            fingerprints[role] = reused[role].fingerprint
            continue
        record = await resolve_vision_model(side.model_key or "")
        conditions = side.conditions or request
        fingerprints[role] = compute_fingerprint(
            FingerprintParameters(
                model_key=record.key,
                model_variant=record.variant,
                dataset_slug=dataset.slug,
                dataset_version=dataset.version,
                dataset_content_hash=dataset.content_hash,
                temperature=conditions.temperature,
                seed=conditions.seed,
                max_tokens=conditions.max_tokens,
                context_length=conditions.context_length,
                top_k=conditions.top_k,
                top_p=conditions.top_p,
                min_p=conditions.min_p,
                repeat_penalty=conditions.repeat_penalty,
                reasoning_effort=str(conditions.reasoning_effort),
            )
        )

    fingerprint = compute_comparison_fingerprint(
        fingerprints[Role.BASELINE], fingerprints[Role.CANDIDATE]
    )

    matches = list(
        (
            await session.execute(
                select(Comparison)
                .where(Comparison.fingerprint == fingerprint)
                .where(Comparison.status == ComparisonStatus.COMPLETED)
                .order_by(Comparison.created_at.desc())
                .limit(5)
            )
        )
        .scalars()
        .all()
    )
    total = (
        await session.execute(
            select(func.count())
            .select_from(Comparison)
            .where(Comparison.fingerprint == fingerprint)
        )
    ).scalar_one()

    return PreviewOut(
        fingerprint=fingerprint,
        baseline_fingerprint=fingerprints[Role.BASELINE],
        candidate_fingerprint=fingerprints[Role.CANDIDATE],
        next_run_seq=int(total) + 1,
        cached=[
            CachedComparisonOut(
                id=row.id,
                short_id=row.id[:SHORT_ID_CHARS],
                run_seq=row.run_seq,
                verdict=str(row.verdict) if row.verdict else None,
                verdict_summary=_summarise(row),
                score_delta=round(row.score_delta, 4),
                created_at=as_utc_iso(row.created_at) or "",
            )
            for row in matches
        ],
    )


def _summarise(comparison: Comparison) -> str:
    """The stored Verdict as its own sentence, evidence attached."""
    if not comparison.verdict:
        return ""
    paired = (
        comparison.both_pass_count
        + comparison.both_fail_count
        + comparison.fixed_count
        + comparison.broke_count
    )
    return describe_verdict(
        Verdict(comparison.verdict),
        Interval(
            delta=comparison.score_delta,
            low=comparison.ci_low,
            high=comparison.ci_high,
            confidence=comparison.ci_confidence,
            iterations=comparison.bootstrap_iterations,
            n=paired,
        ),
    )
