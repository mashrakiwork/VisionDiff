"""Assembling a :class:`~app.reporting.document.ReportDocument` from the database.

One query pass, one structure, three formats. Everything the Report says is read
back out of stored rows — the Comparison, its two Runs, the Dataset, the
materialised Transitions and both sides' Predictions — rather than recomputed by
re-running a Scorer or a bootstrap. That is what makes an exported file a record
of what happened instead of a fresh opinion about it.

**Only a completed Comparison can be exported.** A Report leads with a Verdict,
and a Comparison that failed or was cancelled has none: its Baseline may have
answered sixty Samples of a hundred and twenty, and a file headed ``NO CHANGE``
over that would be a confident claim about a Dataset nobody finished. The refusal
names the status and says what to do instead.
"""

from __future__ import annotations

from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from app import __version__
from app.comparison.stats import BOOTSTRAP_SEED, Interval, mcnemar_exact_p
from app.comparison.verdict import describe_verdict
from app.core.errors import ComparisonNotFoundError, ReportNotAvailableError
from app.core.glossary import ComparisonStatus, Role, Verdict
from app.db.base import as_utc_iso, utcnow
from app.db.models import Comparison, Dataset, Prediction, Run, Sample, SampleDiff
from app.reporting.document import (
    ReportAnswer,
    ReportDataset,
    ReportDocument,
    ReportMatrix,
    ReportSample,
    ReportSide,
    ReportStatistics,
)

#: Named on the Report so a reader can tell how the interval was obtained without
#: reading this source. Kept beside the seed it quotes.
_METHOD = f"paired percentile bootstrap, fixed seed {BOOTSTRAP_SEED}"

#: The Run columns that make up a side's decode conditions, in the order a person
#: reads them: what was generated, then how it was sampled, then how it thought.
#: Same set the Comparison endpoint diffs on, for the same reason — a whole-row
#: diff would flag the Model and the timestamps, which differ on every honest
#: Comparison.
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


async def build_report(session: AsyncSession, comparison_id: str) -> ReportDocument:
    """Read one finished Comparison back out of the database as a Report.

    Raises:
        ComparisonNotFoundError: no such Comparison.
        ReportNotAvailableError: it exists but has no Verdict to report.
    """
    comparison = await session.get(Comparison, comparison_id)
    if comparison is None:
        raise ComparisonNotFoundError(f"Comparison '{comparison_id}' does not exist.")

    if comparison.status != ComparisonStatus.COMPLETED or comparison.verdict is None:
        raise ReportNotAvailableError(
            f"That comparison ended as '{comparison.status}', so it has no verdict to report.",
            remedy=(
                "Run the comparison again. A report over a comparison that did not finish "
                "would state a verdict about a dataset that was never fully measured."
            ),
        )

    dataset = await session.get(Dataset, comparison.dataset_id)
    if dataset is None:  # pragma: no cover - the foreign key is RESTRICT.
        raise ReportNotAvailableError(
            "The dataset this comparison measured is no longer on record.",
            remedy="Nothing can reconstruct its ground truth, so the report cannot be built.",
        )

    baseline = (
        await session.get(Run, comparison.baseline_run_id) if comparison.baseline_run_id else None
    )
    candidate = (
        await session.get(Run, comparison.candidate_run_id) if comparison.candidate_run_id else None
    )

    samples = await _samples(session, comparison)
    paired = (
        comparison.both_pass_count
        + comparison.both_fail_count
        + comparison.fixed_count
        + comparison.broke_count
    )
    interval = Interval(
        delta=comparison.score_delta,
        low=comparison.ci_low,
        high=comparison.ci_high,
        confidence=comparison.ci_confidence,
        iterations=comparison.bootstrap_iterations,
        n=paired,
    )

    return ReportDocument(
        generator=f"VisionDiff {__version__}",
        generated_at=as_utc_iso(utcnow()) or "",
        comparison_id=comparison.id,
        comparison_short_id=comparison.id[:8],
        fingerprint=comparison.fingerprint,
        run_seq=comparison.run_seq,
        status=str(comparison.status),
        created_at=as_utc_iso(comparison.created_at) or "",
        started_at=as_utc_iso(comparison.started_at),
        completed_at=as_utc_iso(comparison.completed_at),
        verdict=str(comparison.verdict),
        verdict_summary=describe_verdict(Verdict(comparison.verdict), interval),
        statistics=ReportStatistics(
            score_delta=round(interval.delta, 4),
            ci_low=round(interval.low, 4),
            ci_high=round(interval.high, 4),
            ci_confidence=interval.confidence,
            bootstrap_iterations=interval.iterations,
            n=paired,
            method=_METHOD,
        ),
        matrix=ReportMatrix(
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
        dataset=ReportDataset(
            slug=dataset.slug,
            version=dataset.version,
            name=dataset.name,
            description=dataset.description,
            sample_count=dataset.sample_count,
            content_hash=dataset.content_hash,
            license_name=dataset.license_name,
            license_url=dataset.license_url,
            attribution=dataset.attribution,
            source_url=dataset.source_url,
        ),
        baseline=_side(baseline, Role.BASELINE, comparison),
        candidate=_side(candidate, Role.CANDIDATE, comparison),
        conditions_match=not _condition_differences(baseline, candidate),
        condition_differences=_condition_differences(baseline, candidate),
        samples=samples,
        unpaired_sample_ids=await _unpaired_sample_ids(session, baseline, candidate),
    )


def _side(run: Run | None, role: Role, comparison: Comparison) -> ReportSide | None:
    """One Run as the Report describes it, or ``None`` if it has been deleted.

    A deleted Run is a real state, not an error: deleting one is allowed and the
    Comparison keeps its Verdict and Transitions, which stay true of the
    measurements that were taken. The Report says the side is gone rather than
    inventing a scorecard for it.
    """
    if run is None:
        return None
    return ReportSide(
        run_id=run.id,
        short_id=run.id[:8],
        role=role.value,
        # Derived from which Comparison created the Run, so it stays true however
        # many later Comparisons reuse it.
        reused=run.comparison_id != comparison.id,
        status=str(run.status),
        fingerprint=run.fingerprint,
        run_seq=run.run_seq,
        model_key=run.model_key,
        model_display_name=run.model_display_name or run.model_key,
        model_publisher=run.model_publisher,
        model_architecture=run.model_architecture,
        model_quantization=run.model_quantization,
        model_params=run.model_params,
        model_size_bytes=run.model_size_bytes,
        conditions={field: _plain(getattr(run, field)) for field in _CONDITION_FIELDS},
        mean_score=round(run.mean_score, 4),
        pass_count=run.pass_count,
        fail_count=run.fail_count,
        error_count=run.error_count,
        mean_latency_ms=round(run.mean_latency_ms, 1),
        mean_ttft_ms=round(run.mean_ttft_ms, 1),
        mean_tokens_per_second=round(run.mean_tokens_per_second, 2),
        total_wall_clock_ms=round(run.total_wall_clock_ms, 1),
        peak_vram_bytes=run.peak_vram_bytes,
        scorecard=run.scorecard or {},
        environment=run.environment or {},
        started_at=as_utc_iso(run.started_at),
        completed_at=as_utc_iso(run.completed_at),
    )


def _plain(value: object) -> object:
    """Enum members as their string value, so the JSON export stays plain data."""
    return str(value) if isinstance(value, str) else value


def _condition_differences(baseline: Run | None, candidate: Run | None) -> list[str]:
    if baseline is None or candidate is None:
        return []
    return [
        field
        for field in _CONDITION_FIELDS
        if getattr(baseline, field) != getattr(candidate, field)
    ]


async def _samples(session: AsyncSession, comparison: Comparison) -> list[ReportSample]:
    """Every Transition in evaluation order, with both answers attached.

    Both Predictions are outer-joined for the same reason the API outer-joins
    them: a deleted Run nulls the Comparison's reference to it, and showing a
    Transition with a missing answer beats dropping the Sample from the Report
    entirely.
    """
    baseline_prediction = aliased(Prediction)
    candidate_prediction = aliased(Prediction)

    rows = (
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
            .where(SampleDiff.comparison_id == comparison.id)
            .order_by(Sample.ordinal)
        )
    ).all()

    return [
        ReportSample(
            sample_id=sample.external_id,
            ordinal=sample.ordinal,
            task_type=str(sample.task_type),
            difficulty=sample.difficulty,
            prompt=sample.prompt,
            ground_truth=sample.ground_truth,
            images=list(sample.image_paths or []),
            transition=str(diff.transition),
            baseline_score=round(diff.baseline_score, 4),
            candidate_score=round(diff.candidate_score, 4),
            score_delta=round(diff.score_delta, 4),
            latency_delta_ms=round(diff.latency_delta_ms, 1),
            baseline=_answer(base),
            candidate=_answer(cand),
        )
        for diff, sample, base, cand in rows
    ]


def _answer(prediction: Prediction | None) -> ReportAnswer | None:
    if prediction is None:
        return None
    return ReportAnswer(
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


async def _unpaired_sample_ids(
    session: AsyncSession, baseline: Run | None, candidate: Run | None
) -> list[str]:
    """Samples exactly one side answered, re-derived from the stored Predictions.

    The differ computes this while diffing but nothing persists it, so it is
    recovered here as the symmetric difference of the two Runs' answered Samples
    — the differ's own definition, read off the same rows.

    Empty when either Run has been deleted. Its Predictions went with it, and the
    symmetric difference would then name every Sample in the Dataset, which reads
    as catastrophic pairing failure rather than as the missing side it is.
    """
    if baseline is None or candidate is None:
        return []

    answered: dict[str, set[str]] = {}
    for run in (baseline, candidate):
        rows = await session.execute(
            select(Sample.external_id)
            .join(Prediction, Prediction.sample_id == Sample.id)
            .where(Prediction.run_id == run.id)
        )
        answered[run.id] = set(rows.scalars().all())

    return sorted(answered[baseline.id] ^ answered[candidate.id])
