"""Two versions of one slug, and every lookup that has to survive it.

Written after widening ``ocr-mini`` from 1.0.0 to 2.0.0 turned the Compare
screen into a 500. A Dataset row is never deleted — Runs hold a foreign key to
it, and a Report must keep describing what it measured — so a version bump
leaves the previous row in the index and ``select(...).where(slug == x)`` stops
having one answer. Four call sites resolved a Dataset that way; all four broke at
once, and nothing in the suite noticed because no test had ever created a second
version.

That is the gap this closes. The assertions are about the *shape* of the index
rather than about any one screen: one row current per slug, superseded rows still
present, and the resolver every screen now shares returning the current one.
"""

from __future__ import annotations

import pytest
from sqlalchemy import event, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.datasets.loader import _mark_current, current_dataset
from app.db import Base
from app.db.models import Dataset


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


async def add(session: AsyncSession, slug: str, version: str) -> Dataset:
    row = Dataset(slug=slug, version=version, name=slug, content_hash=version * 8)
    session.add(row)
    await session.flush()
    return row


async def test_a_superseded_version_stops_being_current(session: AsyncSession) -> None:
    """The exact shape that broke: two rows, one slug."""
    old = await add(session, "ocr-mini", "1.0.0")
    new = await add(session, "ocr-mini", "2.0.0")

    await _mark_current(session, {"ocr-mini": "2.0.0"})

    assert not old.is_current
    assert new.is_current
    # And the old row is still there. Runs point at it, and deleting evidence to
    # tidy an index is the wrong trade.
    assert len((await session.execute(select(Dataset))).scalars().all()) == 2


async def test_the_resolver_returns_the_current_version(session: AsyncSession) -> None:
    """`scalar_one_or_none` on the slug alone is what raised MultipleResultsFound."""
    await add(session, "ocr-mini", "1.0.0")
    new = await add(session, "ocr-mini", "2.0.0")
    await _mark_current(session, {"ocr-mini": "2.0.0"})

    assert await current_dataset(session, "ocr-mini") is new


async def test_an_unknown_slug_resolves_to_nothing(session: AsyncSession) -> None:
    assert await current_dataset(session, "never-existed") is None


async def test_a_slug_no_longer_on_disk_is_left_alone(session: AsyncSession) -> None:
    """Its rows are history either way.

    Rewriting them would claim something about a directory that is not there,
    and the sync report already carries `missing` for the screens that care.
    """
    orphan = await add(session, "imported-mini", "1.0.0")
    await _mark_current(session, {"ocr-mini": "2.0.0"})

    assert orphan.is_current


async def test_marking_is_idempotent(session: AsyncSession) -> None:
    """It runs on every sync, and a sync runs on every dataset listing."""
    old = await add(session, "ocr-mini", "1.0.0")
    new = await add(session, "ocr-mini", "2.0.0")

    for _ in range(3):
        await _mark_current(session, {"ocr-mini": "2.0.0"})

    assert not old.is_current
    assert new.is_current


async def test_a_version_can_be_rolled_back(session: AsyncSession) -> None:
    """Disk decides, every time — not "highest version wins".

    Regenerating an older version, or restoring one from a backup, has to make
    that the current one again. A rule based on ordering would refuse.
    """
    old = await add(session, "ocr-mini", "1.0.0")
    new = await add(session, "ocr-mini", "2.0.0")

    await _mark_current(session, {"ocr-mini": "2.0.0"})
    await _mark_current(session, {"ocr-mini": "1.0.0"})

    assert old.is_current
    assert not new.is_current
    assert await current_dataset(session, "ocr-mini") is old
