"""A Run whose executor died must not stay 'running' forever.

Runs are driven by an in-process background task, so a crash or a ``--reload``
restart leaves the row with no owner. Nothing in the running system can notice —
the runner lock is in memory and comes back empty — so startup is the only moment
this can be put right.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.glossary import RunStatus
from app.db import Base
from app.db.models import Dataset, Prediction, Run, Sample
from app.runs.reconcile import INTERRUPTED_MESSAGE, reconcile_interrupted_runs


@pytest.fixture
async def wired_session(monkeypatch: pytest.MonkeyPatch) -> AsyncSession:
    """An isolated database that ``reconcile_interrupted_runs`` will actually use.

    It resolves its own session factory, so the fixture has to replace that
    rather than hand one in.
    """
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    monkeypatch.setattr("app.db.session.get_session_factory", lambda: factory)

    async with factory() as session:
        yield session
    await engine.dispose()


async def make_run(session: AsyncSession, status: RunStatus, key: str = "m") -> Run:
    dataset = (await session.execute(select(Dataset))).scalars().first()
    if dataset is None:
        dataset = Dataset(slug="count-mini", version="1.0.0", name="C", content_hash="a" * 64)
        session.add(dataset)
        await session.flush()

    run = Run(fingerprint="f" * 64, dataset_id=dataset.id, model_key=key, status=status)
    session.add(run)
    await session.commit()
    return run


@pytest.mark.parametrize(
    "status",
    [RunStatus.QUEUED, RunStatus.PREFLIGHT, RunStatus.LOADING, RunStatus.INFERRING],
)
async def test_a_non_terminal_run_is_closed(wired_session: AsyncSession, status: RunStatus) -> None:
    run = await make_run(wired_session, status)

    assert await reconcile_interrupted_runs() == 1

    await wired_session.refresh(run)
    assert run.status == RunStatus.FAILED
    assert run.error_message == INTERRUPTED_MESSAGE
    assert run.completed_at is not None


async def test_finished_runs_are_left_alone(wired_session: AsyncSession) -> None:
    completed = await make_run(wired_session, RunStatus.COMPLETED, key="done")
    cancelled = await make_run(wired_session, RunStatus.CANCELLED, key="stopped")

    assert await reconcile_interrupted_runs() == 0

    await wired_session.refresh(completed)
    await wired_session.refresh(cancelled)
    assert completed.status == RunStatus.COMPLETED
    assert cancelled.status == RunStatus.CANCELLED
    assert completed.error_message == ""


async def test_samples_already_measured_are_kept(wired_session: AsyncSession) -> None:
    """A run that got 21 samples in really did measure those 21.

    Deleting them to tidy a status column would destroy evidence, so the row is
    failed in place rather than removed.
    """
    run = await make_run(wired_session, RunStatus.INFERRING)
    dataset = (await wired_session.execute(select(Dataset))).scalars().one()
    sample = Sample(
        dataset_id=dataset.id,
        external_id="count-0000",
        ordinal=0,
        task_type="counting",
        prompt="How many?",
        ground_truth=3,
    )
    wired_session.add(sample)
    await wired_session.flush()
    wired_session.add(Prediction(run_id=run.id, sample_id=sample.id, raw_output="3", score=1.0))
    await wired_session.commit()

    await reconcile_interrupted_runs()

    kept = (await wired_session.execute(select(Prediction))).scalars().all()
    assert len(kept) == 1
    assert kept[0].raw_output == "3"


async def test_reconciling_an_empty_database_is_a_no_op(wired_session: AsyncSession) -> None:
    assert await reconcile_interrupted_runs() == 0
