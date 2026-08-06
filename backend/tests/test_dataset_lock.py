"""A Dataset something has measured cannot be edited or deleted.

The disk layer in :mod:`app.datasets.maintenance` refuses a built-in. This is the
*other* gate, and it lives in the API because "has anything measured this?" is a
database question: a Run or a Comparison holds a foreign key to the Dataset, and
the Dataset's content hash is inside their Fingerprints.

Without it, renaming an imported Dataset would leave stored Runs describing a
Dataset that no longer exists — which is precisely the drift the content hash was
introduced to make impossible — and deleting one would either orphan those rows
or be refused by SQLite with an integrity error nobody can act on.

Written against the database plus the route functions rather than over HTTP: the
gate is a query and a branch, and the assertions worth making are about which
Datasets come back locked and what happens when the lock is ignored.
"""

from __future__ import annotations

import pytest
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.api.v1.datasets import DatasetOut, _measurement_counts, _require_unlocked
from app.core.errors import DatasetNotEditableError
from app.core.glossary import RunStatus, TaskType
from app.db import Base
from app.db.models import Comparison, Dataset, Run, Sample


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


async def add_dataset(session: AsyncSession, slug: str, *, builtin: bool) -> Dataset:
    dataset = Dataset(
        slug=slug,
        version="1.0.0",
        name=slug,
        content_hash="a" * 64,
        is_builtin=builtin,
        sample_count=1,
    )
    dataset.samples = [
        Sample(
            external_id="one",
            ordinal=0,
            task_type=TaskType.COUNTING,
            prompt="How many?",
            image_paths=["images/x.png"],
            ground_truth=1,
        )
    ]
    session.add(dataset)
    await session.flush()
    return dataset


async def add_run(session: AsyncSession, dataset: Dataset) -> Run:
    run = Run(
        fingerprint="f" * 64,
        dataset_id=dataset.id,
        model_key="qwen/qwen3-vl-2b",
        status=RunStatus.COMPLETED,
    )
    session.add(run)
    await session.flush()
    return run


async def test_an_untouched_import_is_editable(session: AsyncSession) -> None:
    dataset = await add_dataset(session, "incoming-mini", builtin=False)

    assert await _require_unlocked(session, "incoming-mini") is dataset

    out = DatasetOut.from_row(dataset, 0)
    assert out.is_editable
    assert out.not_editable_reason == ""


async def test_a_builtin_is_locked_even_with_nothing_measured(session: AsyncSession) -> None:
    dataset = await add_dataset(session, "count-mini", builtin=True)

    with pytest.raises(DatasetNotEditableError):
        await _require_unlocked(session, "count-mini")

    out = DatasetOut.from_row(dataset, 0)
    assert not out.is_editable
    assert "fixed seed" in out.not_editable_reason


async def test_one_run_locks_an_import(session: AsyncSession) -> None:
    """The Run's Fingerprint carries this Dataset's content hash."""
    dataset = await add_dataset(session, "incoming-mini", builtin=False)
    await add_run(session, dataset)

    with pytest.raises(DatasetNotEditableError):
        await _require_unlocked(session, "incoming-mini")

    out = DatasetOut.from_row(dataset, 1)
    assert not out.is_editable
    # Singular, because "1 measurements were taken" is the kind of detail that
    # makes a careful message read as generated rather than written.
    assert "1 measurement was taken" in out.not_editable_reason


async def test_comparisons_count_as_measurements(session: AsyncSession) -> None:
    """A Verdict is as much a statement about the Dataset as a Scorecard is."""
    dataset = await add_dataset(session, "incoming-mini", builtin=False)
    baseline = await add_run(session, dataset)
    candidate = await add_run(session, dataset)
    session.add(
        Comparison(
            fingerprint="c" * 64,
            dataset_id=dataset.id,
            baseline_run_id=baseline.id,
            candidate_run_id=candidate.id,
        )
    )
    await session.flush()

    assert (await _measurement_counts(session))[dataset.id] == 3
    assert "3 measurements were taken" in DatasetOut.from_row(dataset, 3).not_editable_reason


async def test_counts_do_not_leak_between_datasets(session: AsyncSession) -> None:
    """A measured Dataset must not lock an unmeasured one standing next to it."""
    measured = await add_dataset(session, "measured-mini", builtin=False)
    untouched = await add_dataset(session, "untouched-mini", builtin=False)
    await add_run(session, measured)

    counts = await _measurement_counts(session)
    assert counts.get(measured.id) == 1
    assert counts.get(untouched.id) is None
    assert await _require_unlocked(session, "untouched-mini") is untouched
