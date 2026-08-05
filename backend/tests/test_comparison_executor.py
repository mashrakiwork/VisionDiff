"""The diffing step, end to end against a real database.

The pure layers are covered separately; what is proven here is the wiring — that
the Predictions actually stored by two Runs become the Regression Matrix, the
Transitions and the Verdict on the Comparison row. Every earlier layer can be
correct while this one pairs the wrong Run, writes the counts to the wrong
columns, or forgets to persist the Transitions at all.

The inference half of the executor is not exercised here: it needs LM Studio and
a GPU, and mocking it would assert that a fake returned what the fake was told to.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.comparison.executor import _diff
from app.core.glossary import (
    ComparisonStatus,
    Role,
    RunStatus,
    ScoreOutcome,
    TaskType,
    Transition,
    Verdict,
)
from app.db.models import Comparison, Dataset, Prediction, Run, Sample, SampleDiff


@pytest.fixture
async def fixture(db_session: AsyncSession) -> tuple[AsyncSession, Comparison, Run, Run]:
    """A Comparison whose two Runs have finished but not yet been diffed."""
    dataset = Dataset(slug="count-mini", version="1.0.0", name="Count", content_hash="a" * 64)
    dataset.samples = [
        Sample(
            external_id=f"count-{index:04d}",
            ordinal=index,
            task_type=TaskType.COUNTING,
            prompt="How many?",
            image_paths=["images/x.png"],
            ground_truth=index,
        )
        for index in range(8)
    ]
    db_session.add(dataset)
    await db_session.flush()

    comparison = Comparison(
        fingerprint="c" * 64, dataset_id=dataset.id, status=ComparisonStatus.DIFFING
    )
    db_session.add(comparison)
    await db_session.flush()

    baseline, candidate = (
        Run(
            fingerprint=key * 64,
            dataset_id=dataset.id,
            model_key=f"vendor/{role.value}",
            comparison_id=comparison.id,
            role=role,
            status=RunStatus.COMPLETED,
        )
        for key, role in (("a", Role.BASELINE), ("b", Role.CANDIDATE))
    )
    db_session.add_all([baseline, candidate])
    await db_session.flush()
    comparison.baseline_run_id, comparison.candidate_run_id = baseline.id, candidate.id
    await db_session.commit()

    return db_session, comparison, baseline, candidate


async def answer(
    session: AsyncSession, run: Run, ordinal: int, *, score: float, latency_ms: float = 100.0
) -> None:
    """Record one Prediction, scored pass at or above 0.5 as most Scorers do."""
    sample = (await session.execute(select(Sample).where(Sample.ordinal == ordinal))).scalar_one()
    session.add(
        Prediction(
            run_id=run.id,
            sample_id=sample.id,
            raw_output=str(score),
            score=score,
            outcome=ScoreOutcome.PASS if score >= 0.5 else ScoreOutcome.FAIL,
            latency_ms=latency_ms,
        )
    )


async def test_the_matrix_lands_on_the_comparison_row(
    fixture: tuple[AsyncSession, Comparison, Run, Run],
) -> None:
    """Two Samples fixed, one broken, and the rest agreeing."""
    session, comparison, baseline, candidate = fixture

    # ordinal:      0     1     2     3     4     5     6     7
    # baseline:    pass  pass  fail  fail  fail  pass  fail  pass
    # candidate:   pass  fail  pass  pass  fail  pass  fail  pass
    for ordinal, score in enumerate([1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0]):
        await answer(session, baseline, ordinal, score=score)
    for ordinal, score in enumerate([1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]):
        await answer(session, candidate, ordinal, score=score)
    await session.commit()

    await _diff(session, comparison, baseline, candidate)

    assert comparison.fixed_count == 2
    assert comparison.broke_count == 1
    assert comparison.both_pass_count == 3
    assert comparison.both_fail_count == 2
    assert comparison.status == ComparisonStatus.COMPLETED


async def test_every_paired_sample_gets_a_stored_transition(
    fixture: tuple[AsyncSession, Comparison, Run, Run],
) -> None:
    """Materialised, not recomputed on read: the Sample Explorer filters on it."""
    session, comparison, baseline, candidate = fixture

    for ordinal in range(8):
        await answer(session, baseline, ordinal, score=1.0 if ordinal < 4 else 0.0)
        await answer(session, candidate, ordinal, score=0.0 if ordinal < 4 else 1.0)
    await session.commit()

    await _diff(session, comparison, baseline, candidate)

    diffs = list(
        (await session.execute(select(SampleDiff).where(SampleDiff.comparison_id == comparison.id)))
        .scalars()
        .all()
    )
    assert len(diffs) == 8
    assert {str(row.transition) for row in diffs} == {Transition.BROKE, Transition.FIXED}


async def test_a_clear_win_is_recorded_as_an_improvement_with_its_interval(
    fixture: tuple[AsyncSession, Comparison, Run, Run],
) -> None:
    """The Verdict comes from the interval, and the interval is stored beside it."""
    session, comparison, baseline, candidate = fixture

    for ordinal in range(8):
        await answer(session, baseline, ordinal, score=0.0)
        await answer(session, candidate, ordinal, score=1.0)
    await session.commit()

    await _diff(session, comparison, baseline, candidate)

    assert comparison.verdict == Verdict.IMPROVEMENT
    assert comparison.score_delta == pytest.approx(1.0)
    assert comparison.ci_low > 0.0
    assert comparison.ci_confidence == 0.95


async def test_a_small_gap_on_few_samples_is_not_a_finding(
    fixture: tuple[AsyncSession, Comparison, Run, Run],
) -> None:
    """One extra Sample out of eight, which is noise and must be reported as such."""
    session, comparison, baseline, candidate = fixture

    for ordinal, score in enumerate([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]):
        await answer(session, baseline, ordinal, score=score)
    for ordinal, score in enumerate([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]):
        await answer(session, candidate, ordinal, score=score)
    await session.commit()

    await _diff(session, comparison, baseline, candidate)

    assert comparison.score_delta > 0.0
    assert comparison.verdict == Verdict.NO_CHANGE


async def test_a_sample_the_candidate_never_answered_is_left_out(
    fixture: tuple[AsyncSession, Comparison, Run, Run],
) -> None:
    """The denominator shrinks rather than the missing answer scoring zero.

    A Model that was never asked did not get the Sample wrong, and counting it as
    a failure would put a scheduling accident into the Verdict.
    """
    session, comparison, baseline, candidate = fixture

    for ordinal in range(8):
        await answer(session, baseline, ordinal, score=1.0)
    for ordinal in range(5):
        await answer(session, candidate, ordinal, score=1.0)
    await session.commit()

    await _diff(session, comparison, baseline, candidate)

    paired = (
        comparison.both_pass_count
        + comparison.both_fail_count
        + comparison.fixed_count
        + comparison.broke_count
    )
    assert paired == 5
    assert comparison.both_pass_count == 5
