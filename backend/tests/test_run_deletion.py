"""Deleting a Run must actually remove it, and take its Predictions with it.

Written against the database rather than the API because the thing worth proving
is the cascade, and the cascade is a property of the schema plus SQLite's
``foreign_keys`` pragma — which is off by default and, when off, silently leaves
orphaned Prediction rows behind while every assertion about the Run still passes.
"""

from __future__ import annotations

import pytest
from sqlalchemy import event, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.glossary import RunStatus, ScoreOutcome, TaskType
from app.db import Base
from app.db.models import Dataset, Prediction, Run, Sample


@pytest.fixture
async def session() -> AsyncSession:
    """A database with the same pragmas the application sets.

    The default in-memory fixture does not install them, and without
    ``foreign_keys=ON`` this whole file would pass while proving nothing.
    """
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


async def seed(session: AsyncSession, *, samples: int = 3) -> Run:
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

    run = Run(
        fingerprint="f" * 64,
        dataset_id=dataset.id,
        model_key="qwen/qwen3-vl-2b",
        status=RunStatus.COMPLETED,
    )
    session.add(run)
    await session.flush()

    for sample in dataset.samples:
        session.add(
            Prediction(
                run_id=run.id,
                sample_id=sample.id,
                raw_output="1",
                score=0.0,
                outcome=ScoreOutcome.FAIL,
            )
        )
    await session.commit()
    return run


async def count(session: AsyncSession, model: type[Prediction] | type[Run]) -> int:
    return int((await session.execute(select(func.count()).select_from(model))).scalar_one())


async def test_deleting_a_run_removes_its_predictions(session: AsyncSession) -> None:
    """The rows go. Not a flag, not a filter — gone."""
    run = await seed(session, samples=3)
    assert await count(session, Prediction) == 3

    await session.delete(run)
    await session.commit()

    assert await count(session, Run) == 0
    assert await count(session, Prediction) == 0


async def test_deleting_a_run_leaves_the_dataset_alone(session: AsyncSession) -> None:
    """A Run is disposable; the Dataset it measured is not.

    The foreign key is RESTRICT in that direction on purpose — deleting evidence
    to tidy an index is the wrong trade.
    """
    run = await seed(session, samples=2)

    await session.delete(run)
    await session.commit()

    datasets = (await session.execute(select(Dataset))).scalars().all()
    samples = (await session.execute(select(Sample))).scalars().all()
    assert len(datasets) == 1
    assert len(samples) == 2


async def test_one_run_deletion_does_not_touch_another(session: AsyncSession) -> None:
    first = await seed(session, samples=2)
    second = Run(
        fingerprint="e" * 64,
        dataset_id=first.dataset_id,
        model_key="qwen/qwen3-vl-8b",
        status=RunStatus.COMPLETED,
    )
    session.add(second)
    await session.flush()
    sample_ids = (await session.execute(select(Sample.id))).scalars().all()
    session.add(Prediction(run_id=second.id, sample_id=sample_ids[0], raw_output="9"))
    await session.commit()

    await session.delete(first)
    await session.commit()

    remaining = (await session.execute(select(Run))).scalars().all()
    assert [run.id for run in remaining] == [second.id]
    assert await count(session, Prediction) == 1
