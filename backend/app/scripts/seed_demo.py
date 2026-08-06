"""Populate the archive with a worked example, for a machine without a GPU.

Someone cloning this repository to look at it should not have to download eight
gigabytes of weights before they can see what a Verdict looks like. This writes
two Runs and the Comparison between them over a real bundled Dataset, so the
Compare screen, the Regression Matrix, the Sample Explorer, the History timeline
and all three Report formats have something to render.

**What is synthetic here, and what is not.** Only the model *answers* are made
up — chosen per Sample from a fixed seed against the real Ground Truth. Every
number downstream is then computed by the ordinary production code: the real
Scorers score the answers, the real differ pairs them, the real paired bootstrap
and exact McNemar produce the interval and the Verdict. So the arithmetic on
screen is the arithmetic that ships. What it is arithmetic *about* is invented.

**And it says so, everywhere it appears.** The model names begin with ``DEMO``,
which is what a Run row, a Comparison row, a Scorecard and an exported Report all
display, and each Run's provenance carries ``demo: true``. A fabricated
measurement that could be mistaken for a real one would be a worse failure in
this project than in almost any other, so the label is in the data rather than in
the UI: it survives export, and it cannot be lost by rendering the row somewhere
new.

    uv run python -m app.scripts.seed_demo            # write it
    uv run python -m app.scripts.seed_demo --clear    # take it away again
"""

from __future__ import annotations

import argparse
import asyncio
import random
from typing import Any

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
from app.core.glossary import ComparisonStatus, RunStatus, ScoreOutcome, TaskType, Transition
from app.core.logging import configure_logging, get_logger
from app.datasets.loader import current_dataset, sync_datasets
from app.db.base import utcnow
from app.db.models import Comparison, Dataset, Prediction, Run, Sample, SampleDiff
from app.db.session import get_session_factory
from app.runs.fingerprint import RunParameters, compute_fingerprint
from app.scoring import score_prediction

log = get_logger(__name__)

#: The prefix that marks everything this script writes. Checked on `--clear`, so
#: the teardown can never touch a real measurement.
DEMO_PREFIX = "demo/"

#: Which Dataset to stage over. `count-mini` because it separates — a bundled
#: Dataset that saturates would make the demo Verdict `NO CHANGE`, which is the
#: correct answer there and a poor advertisement for the screen.
DEMO_DATASET = "count-mini"

#: The two sides. Named for what they are, since these strings are what every
#: row, scorecard and exported Report will show.
BASELINE_KEY = f"{DEMO_PREFIX}baseline-vl-2b"
BASELINE_NAME = "DEMO Baseline VL 2B (synthetic)"
CANDIDATE_KEY = f"{DEMO_PREFIX}candidate-vl-8b"
CANDIDATE_NAME = "DEMO Candidate VL 8B (synthetic)"

#: Per-side probability of answering a Sample correctly. Chosen so the Candidate
#: is genuinely ahead but not absurdly so, and so the Regression Matrix has all
#: four cells populated — a matrix with an empty `broke` cell teaches nothing
#: about what the cell is for.
BASELINE_ACCURACY = 0.55
CANDIDATE_ACCURACY = 0.78

#: Fixed, so re-seeding produces the same archive and a screenshot stays true.
SEED = 20260806


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Remove the demo runs and comparison. Real measurements are untouched.",
    )
    args = parser.parse_args()

    configure_logging()
    async with get_session_factory()() as session:
        if args.clear:
            removed = await clear_demo(session)
            print(f"Removed {removed} demo rows.")
            return
        await seed_demo(session)


async def clear_demo(session: AsyncSession) -> int:
    """Delete every row this script wrote, and nothing else.

    Selected by the ``demo/`` key prefix rather than by date or by "everything",
    so running this on a machine holding real Runs cannot take one of them.
    """
    runs = list(
        (await session.execute(select(Run).where(Run.model_key.startswith(DEMO_PREFIX))))
        .scalars()
        .all()
    )
    run_ids = {run.id for run in runs}

    comparisons = list(
        (
            await session.execute(
                select(Comparison).where(
                    Comparison.baseline_run_id.in_(run_ids)
                    | Comparison.candidate_run_id.in_(run_ids)
                )
            )
        )
        .scalars()
        .all()
    )

    for comparison in comparisons:
        await session.delete(comparison)
    for run in runs:
        await session.delete(run)
    await session.commit()

    return len(runs) + len(comparisons)


async def seed_demo(session: AsyncSession) -> Comparison:
    """Write two Runs and the Comparison between them. Returns the Comparison."""
    await sync_datasets(session)

    dataset = await current_dataset(session, DEMO_DATASET)
    if dataset is None:
        raise SystemExit(
            f"Dataset '{DEMO_DATASET}' is not on disk. Generate the bundled datasets first:\n"
            "  uv run python -m app.scripts.generate_datasets"
        )

    samples = list(
        (
            await session.execute(
                select(Sample).where(Sample.dataset_id == dataset.id).order_by(Sample.ordinal)
            )
        )
        .scalars()
        .all()
    )

    await clear_demo(session)

    baseline = await _seed_run(
        session, dataset, samples, BASELINE_KEY, BASELINE_NAME, BASELINE_ACCURACY, seed=SEED
    )
    candidate = await _seed_run(
        session, dataset, samples, CANDIDATE_KEY, CANDIDATE_NAME, CANDIDATE_ACCURACY, seed=SEED + 1
    )

    comparison = await _seed_comparison(session, dataset, baseline, candidate)

    print(
        f"Seeded {BASELINE_NAME} vs {CANDIDATE_NAME} over {DEMO_DATASET}:\n"
        f"  verdict   {comparison.verdict}\n"
        f"  delta     {comparison.score_delta:+.3f} "
        f"(95% CI [{comparison.ci_low:+.3f}, {comparison.ci_high:+.3f}])\n"
        f"  matrix    {comparison.fixed_count} fixed · {comparison.broke_count} broke · "
        f"{comparison.both_pass_count} both pass · {comparison.both_fail_count} both fail\n"
        f"Remove it with: uv run python -m app.scripts.seed_demo --clear"
    )
    return comparison


async def _seed_run(
    session: AsyncSession,
    dataset: Dataset,
    samples: list[Sample],
    model_key: str,
    display_name: str,
    accuracy: float,
    *,
    seed: int,
) -> Run:
    """One synthetic Run, scored by the real Scorers.

    The answers are generated; everything after them is not. A correct answer is
    the Ground Truth rendered as the Model would say it, a wrong one is a nearby
    value, and both go through :func:`score_prediction` exactly as a real
    Prediction does — so the pass/fail split, the mean and the per-band
    breakdowns are all computed rather than asserted.
    """
    rng = random.Random(seed)
    parameters: dict[str, Any] = {
        "temperature": 0.0,
        "seed": 1234,
        "max_tokens": 4096,
        "context_length": 16384,
        "top_k": 0,
        "top_p": 1.0,
        "min_p": 0.0,
        "repeat_penalty": 1.1,
        "reasoning_effort": "default",
    }

    run = Run(
        fingerprint=compute_fingerprint(
            RunParameters(
                model_key=model_key,
                model_variant="",
                dataset_slug=dataset.slug,
                dataset_version=dataset.version,
                dataset_content_hash=dataset.content_hash,
                **parameters,
            )
        ),
        dataset_id=dataset.id,
        model_key=model_key,
        model_display_name=display_name,
        model_publisher="VisionDiff",
        model_params="—",
        status=RunStatus.COMPLETED,
        started_at=utcnow(),
        completed_at=utcnow(),
        # In the provenance as well as the name, so an exported Report carries it
        # even if somebody renames the model.
        environment={"demo": True, "note": "Synthetic answers. Scores are computed, not invented."},
        **parameters,
    )
    session.add(run)
    await session.flush()

    predictions: list[Prediction] = []
    for sample in samples:
        correct = rng.random() < accuracy
        raw = _answer(sample, correct=correct, rng=rng)

        scored = score_prediction(
            task_type=TaskType(sample.task_type),
            raw_output=raw,
            ground_truth=sample.ground_truth,
            choices=sample.choices,
        )
        # Latency is drawn per side so the timing columns are not all identical;
        # it is the one figure here with no real counterpart, and it is why the
        # DEMO label matters.
        latency = rng.uniform(*(400.0, 900.0) if accuracy < 0.7 else (900.0, 2000.0))

        prediction = Prediction(
            run_id=run.id,
            sample_id=sample.id,
            raw_output=raw,
            parsed_output=scored.parsed,
            score=scored.score,
            outcome=scored.outcome,
            scorer_name=scored.scorer_name,
            score_detail={
                **scored.detail,
                "scorer_version": scored.scorer_version,
                "finish_reason": "stop",
                "truncated": False,
                "reasoning_tokens": 0,
                "reasoning_preview": "",
            },
            latency_ms=latency,
            ttft_ms=latency * 0.25,
            tokens_in=64,
            tokens_out=len(raw.split()) + 2,
            tokens_per_second=rng.uniform(20.0, 80.0),
        )
        predictions.append(prediction)
        session.add(prediction)

    run.pass_count = sum(1 for p in predictions if p.outcome == ScoreOutcome.PASS)
    run.fail_count = len(predictions) - run.pass_count
    run.mean_score = sum(p.score for p in predictions) / len(predictions)
    run.mean_latency_ms = sum(p.latency_ms for p in predictions) / len(predictions)
    run.mean_ttft_ms = sum(p.ttft_ms for p in predictions) / len(predictions)
    run.mean_tokens_per_second = sum(p.tokens_per_second for p in predictions) / len(predictions)
    run.total_wall_clock_ms = sum(p.latency_ms for p in predictions)
    run.scorecard = {
        "sample_count": len(predictions),
        "mean_score": run.mean_score,
        "pass_rate": run.pass_count / len(predictions),
        "by_difficulty": _mean_by(predictions, samples, lambda s: s.difficulty),
        "by_task_type": _mean_by(predictions, samples, lambda s: str(s.task_type)),
    }
    await session.commit()
    return run


def _answer(sample: Sample, *, correct: bool, rng: random.Random) -> str:
    """What the synthetic Model 'said'.

    Only ``counting`` is handled specially, because that is the demo Dataset and
    a wrong count should be a *plausible* wrong count — off by one or two — so
    the off-by-one diagnostic in the Scorer has something real to report. Any
    other Task Type falls back to the Ground Truth or a marker, which is enough
    for a demo and honest about being no more than that.
    """
    truth = sample.ground_truth
    if sample.task_type == TaskType.COUNTING and isinstance(truth, int):
        if correct:
            return str(truth)
        return str(max(0, truth + rng.choice([-2, -1, 1, 2])))

    if correct:
        return str(truth)
    return "unclear"


def _mean_by(
    predictions: list[Prediction],
    samples: list[Sample],
    key: Any,
) -> dict[str, float]:
    by_id = {s.id: s for s in samples}
    buckets: dict[str, list[float]] = {}
    for prediction in predictions:
        sample = by_id.get(prediction.sample_id)
        if sample is None:
            continue
        bucket = key(sample)
        if bucket:
            buckets.setdefault(str(bucket), []).append(prediction.score)
    return {name: sum(scores) / len(scores) for name, scores in buckets.items() if scores}


async def _seed_comparison(
    session: AsyncSession, dataset: Dataset, baseline: Run, candidate: Run
) -> Comparison:
    """Diff the two Runs with the production code. Nothing here is invented."""
    comparison = Comparison(
        fingerprint=f"demo-{baseline.fingerprint[:24]}-{candidate.fingerprint[:24]}",
        dataset_id=dataset.id,
        baseline_run_id=baseline.id,
        candidate_run_id=candidate.id,
        status=ComparisonStatus.COMPLETED,
        started_at=utcnow(),
        completed_at=utcnow(),
    )
    session.add(comparison)
    await session.flush()

    baseline_predictions = await _ordered(session, baseline.id)
    candidate_predictions = await _ordered(session, candidate.id)
    transitions, _unpaired = diff_predictions(baseline_predictions, candidate_predictions)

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
    # No `verdict_summary` written: the API derives that sentence from the stored
    # interval on read, so a second copy here could only ever disagree with it.
    comparison.verdict = decide_verdict(interval)

    await session.commit()
    return comparison


async def _ordered(session: AsyncSession, run_id: str) -> list[Prediction]:
    return list(
        (
            await session.execute(
                select(Prediction)
                .join(Sample, Sample.id == Prediction.sample_id)
                .where(Prediction.run_id == run_id)
                .order_by(Sample.ordinal)
            )
        )
        .scalars()
        .all()
    )


if __name__ == "__main__":
    asyncio.run(main())
