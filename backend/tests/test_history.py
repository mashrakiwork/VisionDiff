"""The archive: one timeline of every Comparison and Run.

The properties worth pinning are the ones a second implementation would get
wrong. Merging two tables is easy; merging them so that page 2 does not skip
rows is not, and neither is keeping a Comparison in the archive after one of its
Runs has been deleted.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.glossary import ComparisonStatus, Role, RunStatus, TaskType, Verdict
from app.db import Base
from app.db.models import Comparison, Dataset, Run, Sample
from app.db.session import get_db
from app.main import create_app

#: Rows are seeded at fixed minutes past this, so the expected ordering is
#: written down rather than depending on how fast the test inserts.
BASE_TIME = datetime(2026, 8, 1, 12, 0, tzinfo=UTC)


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


@pytest.fixture
def client(session: AsyncSession) -> AsyncGenerator[httpx.AsyncClient]:
    """The real app with the test's session, and without the lifespan.

    Startup syncs datasets from disk and reconciles interrupted runs, neither of
    which an archive test has any business doing.
    """
    app = create_app()

    async def _session() -> AsyncGenerator[AsyncSession]:
        yield session

    app.dependency_overrides[get_db] = _session
    yield httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://visiondiff.test"
    )
    app.dependency_overrides.clear()


async def seed(session: AsyncSession) -> Dataset:
    dataset = Dataset(slug="count-mini", version="1.0.0", name="Count Mini", content_hash="a" * 64)
    dataset.samples = [
        Sample(
            external_id="c-0",
            ordinal=0,
            task_type=TaskType.COUNTING,
            prompt="How many?",
            image_paths=["images/c-0.png"],
            ground_truth=3,
        )
    ]
    session.add(dataset)
    await session.flush()
    return dataset


async def add_run(
    session: AsyncSession,
    dataset: Dataset,
    *,
    minute: int,
    name: str = "Qwen3 VL 8B",
    key: str = "qwen/qwen3-vl-8b",
    comparison_id: str | None = None,
) -> Run:
    run = Run(
        fingerprint=f"{minute:064d}",
        dataset_id=dataset.id,
        model_key=key,
        model_display_name=name,
        status=RunStatus.COMPLETED,
        mean_score=0.5,
        pass_count=1,
        comparison_id=comparison_id,
        role=Role.BASELINE if comparison_id else None,
        created_at=BASE_TIME + timedelta(minutes=minute),
    )
    session.add(run)
    await session.flush()
    return run


async def add_comparison(
    session: AsyncSession,
    dataset: Dataset,
    *,
    minute: int,
    verdict: Verdict = Verdict.NO_CHANGE,
) -> Comparison:
    comparison = Comparison(
        fingerprint=f"{minute:064d}",
        dataset_id=dataset.id,
        status=ComparisonStatus.COMPLETED,
        verdict=verdict,
        created_at=BASE_TIME + timedelta(minutes=minute),
    )
    session.add(comparison)
    await session.flush()
    return comparison


async def history(client: httpx.AsyncClient, **params: object) -> dict[str, Any]:
    response = await client.get("/api/v1/history", params=params)
    assert response.status_code == 200, response.text
    return dict(response.json())


async def test_comparisons_and_runs_share_one_timeline(
    session: AsyncSession, client: httpx.AsyncClient
) -> None:
    """Interleaved by time, not stacked. The ordering is the whole feature."""
    dataset = await seed(session)
    await add_run(session, dataset, minute=1)
    await add_comparison(session, dataset, minute=2)
    await add_run(session, dataset, minute=3)
    await session.commit()

    body = await history(client)

    assert [entry["kind"] for entry in body["entries"]] == ["run", "comparison", "run"]
    assert body["total"] == 3
    assert (body["comparison_count"], body["run_count"]) == (1, 2)


async def test_paging_the_union_does_not_skip_rows(
    session: AsyncSession, client: httpx.AsyncClient
) -> None:
    """The bug this endpoint exists to avoid.

    Fetching each table separately and merging client-side gives a page 2 that
    drops rows, because the two lists interleave differently at every offset.
    Paging the union in SQL is what makes two consecutive pages a partition.
    """
    dataset = await seed(session)
    for minute in range(6):
        if minute % 2:
            await add_comparison(session, dataset, minute=minute)
        else:
            await add_run(session, dataset, minute=minute)
    await session.commit()

    first = await history(client, limit=3)
    second = await history(client, limit=3, offset=3)

    ids = [entry["id"] for entry in first["entries"] + second["entries"]]
    assert len(ids) == 6
    assert len(set(ids)) == 6


async def test_the_kind_filter_narrows_the_rows_but_not_the_counts(
    session: AsyncSession, client: httpx.AsyncClient
) -> None:
    """The button labels describe the archive, so they must not move when clicked."""
    dataset = await seed(session)
    await add_run(session, dataset, minute=1)
    await add_comparison(session, dataset, minute=2)
    await session.commit()

    body = await history(client, kind="run")

    assert [entry["kind"] for entry in body["entries"]] == ["run"]
    assert body["total"] == 1
    assert (body["comparison_count"], body["run_count"]) == (1, 1)


async def test_search_matches_a_model_a_dataset_and_a_verdict(
    session: AsyncSession, client: httpx.AsyncClient
) -> None:
    dataset = await seed(session)
    await add_run(session, dataset, minute=1, name="Gemma 4 26B", key="google/gemma-4-26b")
    await add_run(session, dataset, minute=2)
    await add_comparison(session, dataset, minute=3, verdict=Verdict.REGRESSION)
    await session.commit()

    assert (await history(client, q="gemma"))["total"] == 1
    assert (await history(client, q="regression"))["total"] == 1
    # The dataset is shared, so it matches every row of both kinds.
    assert (await history(client, q="count-mini"))["total"] == 3
    assert (await history(client, q="nothing-like-this"))["total"] == 0


async def test_search_finds_a_comparison_by_the_model_on_either_side(
    session: AsyncSession, client: httpx.AsyncClient
) -> None:
    """A Comparison carries no model name of its own — they live on its Runs."""
    dataset = await seed(session)
    comparison = await add_comparison(session, dataset, minute=5)
    baseline = await add_run(
        session,
        dataset,
        minute=5,
        name="Gemma 4 26B",
        key="google/gemma-4-26b",
        comparison_id=comparison.id,
    )
    candidate = await add_run(session, dataset, minute=5, comparison_id=comparison.id)
    comparison.baseline_run_id = baseline.id
    comparison.candidate_run_id = candidate.id
    await session.commit()

    body = await history(client, q="gemma", kind="comparison")

    assert body["total"] == 1
    assert body["entries"][0]["comparison"]["id"] == comparison.id


async def test_a_comparison_survives_the_deletion_of_one_of_its_runs(
    session: AsyncSession, client: httpx.AsyncClient
) -> None:
    """Its Verdict stays true of the measurements that were taken.

    Written because the natural way to reach both sides is an inner join, which
    would silently drop exactly the Comparisons that most need explaining.
    """
    dataset = await seed(session)
    comparison = await add_comparison(session, dataset, minute=5)
    baseline = await add_run(session, dataset, minute=5, comparison_id=comparison.id)
    comparison.baseline_run_id = baseline.id
    await session.commit()

    await session.delete(baseline)
    await session.commit()

    body = await history(client, kind="comparison")

    assert body["total"] == 1
    assert body["entries"][0]["comparison"]["baseline"] is None


async def test_an_empty_archive_is_an_empty_page_not_an_error(
    client: httpx.AsyncClient,
) -> None:
    assert await history(client) == {
        "entries": [],
        "total": 0,
        "offset": 0,
        "limit": 50,
        "comparison_count": 0,
        "run_count": 0,
    }


async def test_an_unknown_kind_is_rejected_rather_than_ignored(
    client: httpx.AsyncClient,
) -> None:
    """An ignored filter would render as "everything", which reads as a result."""
    response = await client.get("/api/v1/history", params={"kind": "nonsense"})

    assert response.status_code == 422
