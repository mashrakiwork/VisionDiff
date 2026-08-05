"""Deleting a Comparison, and deleting a Run one is built on.

Comparisons and Runs point at each other — a Run carries the ``comparison_id``
it was created for, and a Comparison names its Baseline and Candidate — so
deletion here is the part of the schema most likely to be quietly wrong. Written
against the database with the application's own pragmas, because ``ondelete``
rules do nothing at all in SQLite unless ``foreign_keys`` is on.

**The rule both directions share: a conclusion is cheap to recompute, evidence is
not.** A Run costs minutes of GPU time and can serve as a side of any number of
Comparisons, so nothing deletes one implicitly. Deleting a Comparison detaches
its Runs; deleting a Run leaves every Verdict and Transition it contributed to,
which stay true of the measurements that were taken.
"""

from __future__ import annotations

import pytest
from sqlalchemy import event, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.glossary import (
    ComparisonStatus,
    Role,
    RunStatus,
    ScoreOutcome,
    TaskType,
    Transition,
    Verdict,
)
from app.db import Base
from app.db.models import Comparison, Dataset, Prediction, Run, Sample, SampleDiff


@pytest.fixture
async def session() -> AsyncSession:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    @event.listens_for(engine.sync_engine, "connect")
    def _pragmas(dbapi_connection: object, _record: object) -> None:
        cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as opened:
        yield opened
    await engine.dispose()


async def seed(session: AsyncSession, *, samples: int = 3) -> Comparison:
    """A finished Comparison: two Runs, their Predictions, and its Transitions."""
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
        for index in range(samples)
    ]
    session.add(dataset)
    await session.flush()

    comparison = Comparison(
        fingerprint="c" * 64,
        dataset_id=dataset.id,
        status=ComparisonStatus.COMPLETED,
        verdict=Verdict.NO_CHANGE,
    )
    session.add(comparison)
    await session.flush()

    runs = [
        Run(
            fingerprint=key * 64,
            dataset_id=dataset.id,
            model_key=f"vendor/{role.value}",
            comparison_id=comparison.id,
            role=role,
            status=RunStatus.COMPLETED,
        )
        for key, role in (("a", Role.BASELINE), ("b", Role.CANDIDATE))
    ]
    session.add_all(runs)
    await session.flush()

    comparison.baseline_run_id, comparison.candidate_run_id = runs[0].id, runs[1].id

    for run in runs:
        for sample in dataset.samples:
            session.add(
                Prediction(
                    run_id=run.id,
                    sample_id=sample.id,
                    raw_output="1",
                    outcome=ScoreOutcome.FAIL,
                )
            )
    for sample in dataset.samples:
        session.add(
            SampleDiff(
                comparison_id=comparison.id,
                sample_id=sample.id,
                transition=Transition.BOTH_FAIL,
            )
        )

    await session.commit()
    return comparison


async def count(session: AsyncSession, model: type[object]) -> int:
    return int((await session.execute(select(func.count()).select_from(model))).scalar_one())


# --- deleting the Comparison --------------------------------------------------


async def test_deleting_a_comparison_keeps_both_runs(session: AsyncSession) -> None:
    """The measurements outlive the conclusion drawn from them.

    Both Runs cost real GPU time and either can be the side of a later
    Comparison, so removing the verdict must not remove them.
    """
    comparison = await seed(session)
    assert await count(session, Run) == 2

    await session.delete(comparison)
    await session.commit()

    assert await count(session, Comparison) == 0
    assert await count(session, Run) == 2
    assert await count(session, Prediction) == 6


async def test_the_detached_runs_forget_the_comparison_that_made_them(
    session: AsyncSession,
) -> None:
    """``comparison_id`` is SET NULL, not CASCADE.

    If it were CASCADE — as it was first written — deleting a Comparison would
    take both Runs and every Prediction under them with it, at the database level
    and without the ORM ever mentioning it.
    """
    comparison = await seed(session, samples=2)

    await session.delete(comparison)
    await session.commit()

    runs = list((await session.execute(select(Run))).scalars().all())
    assert len(runs) == 2
    assert [run.comparison_id for run in runs] == [None, None]


def test_the_comparison_never_cascades_a_delete_into_its_runs() -> None:
    """The relationship must not carry ``delete`` in its cascade. Load-bearing.

    Databases created before this rule changed still have ``ON DELETE CASCADE``
    on ``runs.comparison_id`` — SQLite cannot alter a constraint in place, and
    the schema helper only ever adds columns. What protects those databases is
    the ORM: with no delete cascade here, SQLAlchemy issues an UPDATE nulling the
    child's foreign key *before* deleting the parent, so the stale rule never
    fires. Verified against a real pre-existing database — three comparisons
    deleted, twelve runs and fourteen hundred predictions kept.

    That protection is implicit, which is exactly why it is asserted. Adding
    ``delete`` back here, or deleting a Comparison with a bulk ``delete()``
    construct instead of ``session.delete()``, would silently destroy every Run
    on any database predating the change.
    """
    cascade = Comparison.runs.property.cascade

    assert not cascade.delete
    assert not cascade.delete_orphan


async def test_deleting_a_comparison_takes_its_transitions(session: AsyncSession) -> None:
    """The Transitions belong to the Comparison — they are its output, not evidence."""
    comparison = await seed(session, samples=4)
    assert await count(session, SampleDiff) == 4

    await session.delete(comparison)
    await session.commit()

    assert await count(session, SampleDiff) == 0


async def test_deleting_a_comparison_leaves_the_dataset_alone(session: AsyncSession) -> None:
    comparison = await seed(session, samples=2)

    await session.delete(comparison)
    await session.commit()

    assert await count(session, Dataset) == 1
    assert await count(session, Sample) == 2


# --- deleting a Run a Comparison uses -----------------------------------------


async def test_deleting_a_run_leaves_the_comparison_and_its_findings(
    session: AsyncSession,
) -> None:
    """Permitted, and lossy in a specific, stated way.

    The Verdict and the Transitions survive because they remain true of the
    measurements that were taken. What goes is this side's raw answers, and the
    Report shows the Transition with the answer missing rather than hiding the
    Sample. The API returns the affected Comparison count before this is
    confirmed, so it is a decision rather than a discovery.
    """
    comparison = await seed(session, samples=2)
    baseline = await session.get(Run, comparison.baseline_run_id or "")
    assert baseline is not None

    await session.delete(baseline)
    await session.commit()
    await session.refresh(comparison)

    assert comparison.baseline_run_id is None
    assert comparison.verdict == Verdict.NO_CHANGE
    assert await count(session, SampleDiff) == 2
    # Only the deleted Run's Predictions went; the Candidate's are untouched.
    assert await count(session, Prediction) == 2


async def test_one_run_can_be_the_side_of_several_comparisons(session: AsyncSession) -> None:
    """The reason a Comparison cannot own its Runs.

    Reusing a finished Run is the whole point of being able to select one, and it
    means ownership is not expressible: whichever Comparison claimed the Run
    would destroy the others by being deleted.
    """
    first = await seed(session, samples=2)
    shared_run_id = first.baseline_run_id

    second = Comparison(
        fingerprint="e" * 64,
        dataset_id=first.dataset_id,
        status=ComparisonStatus.COMPLETED,
        verdict=Verdict.IMPROVEMENT,
        baseline_run_id=shared_run_id,
        candidate_run_id=first.candidate_run_id,
    )
    session.add(second)
    await session.commit()

    await session.delete(first)
    await session.commit()

    # The second Comparison still has both of its sides.
    await session.refresh(second)
    assert second.baseline_run_id == shared_run_id
    assert await count(session, Run) == 2
    assert await count(session, Comparison) == 1


# --- clearing every comparison ------------------------------------------------


async def test_clearing_comparisons_keeps_every_run(session: AsyncSession) -> None:
    """The bulk control, and the reason it is safe to offer.

    A Verdict is a conclusion, recomputable in milliseconds from Runs that cost
    minutes of GPU time. So "clear all" here has no equivalent of the Runs
    list's "kept because something depends on it" — nothing depends on a
    Comparison, and nothing it deletes is a measurement.
    """
    from app.core.glossary import ComparisonStatus

    first = await seed(session, samples=2)
    second = Comparison(
        fingerprint="f" * 64,
        dataset_id=first.dataset_id,
        status=ComparisonStatus.RUNNING_BASELINE,
    )
    session.add(second)
    await session.commit()

    terminal = [
        row
        for row in (await session.execute(select(Comparison))).scalars().all()
        if ComparisonStatus(row.status).is_terminal
    ]
    for row in terminal:
        await session.delete(row)
    await session.commit()

    # The unfinished one stays: deleting it would leave its executor writing
    # transitions against a row that no longer exists.
    assert await count(session, Comparison) == 1
    assert await count(session, Run) == 2
    assert await count(session, Prediction) == 4
