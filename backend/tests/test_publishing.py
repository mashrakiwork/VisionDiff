"""Publishing a Report to the simulated object store.

The simulation is only worth anything if the parts that are *not* simulated are
real: the ETag has to be the MD5 a client would compute over the bytes it
received, the version has to advance rather than overwrite, and the presigned URL
has to actually stop working. Each of those is asserted here, because "looks like
S3" is not a property a reader can check by eye.
"""

from __future__ import annotations

import hashlib
from collections.abc import AsyncGenerator
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from sqlalchemy import event, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import Settings, get_settings
from app.db import Base
from app.db.models import Report
from app.db.session import get_db
from app.main import create_app
from app.reporting.cloud import (
    CloudObjectError,
    LocalObjectStore,
    display_uri,
    object_key,
    sign,
    verify,
)
from tests.test_reporting import seed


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
def artifacts(tmp_path: Path) -> AsyncGenerator[Settings]:
    """Point the whole app's artifacts directory at a temporary one.

    Overridden through the settings singleton rather than passed in, because the
    route builds its own store — and a test that injected a store would not be
    exercising the wiring that decides where a publish actually lands.
    """
    get_settings.cache_clear()
    settings = Settings(artifacts_dir=tmp_path / "artifacts", datasets_dir=tmp_path / "datasets")
    get_settings.cache_clear()
    yield settings
    get_settings.cache_clear()


@pytest.fixture
def client(session: AsyncSession, artifacts: Settings, monkeypatch: Any) -> httpx.AsyncClient:
    monkeypatch.setattr("app.core.config.get_settings", lambda: artifacts)
    monkeypatch.setattr("app.reporting.cloud.get_settings", lambda: artifacts)
    monkeypatch.setattr("app.reporting.images.get_settings", lambda: artifacts)
    monkeypatch.setattr("app.reporting.html.get_settings", lambda: artifacts)

    app = create_app()

    async def _session() -> AsyncGenerator[AsyncSession]:
        yield session

    app.dependency_overrides[get_db] = _session
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://visiondiff.test"
    )


# --- the object store ----------------------------------------------------------


def test_the_etag_is_the_md5_a_client_would_compute(artifacts: Settings) -> None:
    """Not decoration. It is what makes a downloaded copy verifiable."""
    body = b"<html>report</html>"
    store = LocalObjectStore(artifacts)

    result = store.put("visiondiff-reports/abc/v1/report.html", body, version=1)

    assert result.etag == f'"{hashlib.md5(body).hexdigest()}"'
    assert result.size_bytes == len(body)
    assert result.path.read_bytes() == body


def test_the_version_lives_in_the_key_so_an_object_is_immutable(artifacts: Settings) -> None:
    """A link already shared must keep pointing at the bytes it pointed at."""
    store = LocalObjectStore(artifacts)

    first = store.put(object_key("abc", 1, "html"), b"one", version=1)
    second = store.put(object_key("abc", 2, "html"), b"two", version=2)

    assert first.key != second.key
    assert first.path.read_bytes() == b"one"
    assert second.path.read_bytes() == b"two"
    assert display_uri(second.key) == "s3://visiondiff-reports/abc/v2/report.html"


def test_a_key_cannot_escape_the_store(artifacts: Settings) -> None:
    """The join that turns a key into a file read re-checks containment."""
    store = LocalObjectStore(artifacts)

    with pytest.raises(CloudObjectError, match="outside the store"):
        store.put("../../etc/passwd", b"x", version=1)


def test_reading_a_key_that_was_never_written_says_so(artifacts: Settings) -> None:
    with pytest.raises(CloudObjectError, match="No object at"):
        LocalObjectStore(artifacts).read("visiondiff-reports/nope/v1/report.html")


# --- the simulated presigned URL -----------------------------------------------


def test_a_signed_link_verifies(artifacts: Settings) -> None:
    key = object_key("abc", 1, "html")
    params = sign(key, artifacts)

    verify(key, params["expires"], params["signature"], artifacts)


def test_an_expired_link_is_refused_and_says_it_expired(artifacts: Settings) -> None:
    """The property the whole simulation exists to demonstrate."""
    key = object_key("abc", 1, "html")
    params = sign(key, artifacts, ttl=timedelta(seconds=-1))

    with pytest.raises(CloudObjectError, match="expired"):
        verify(key, params["expires"], params["signature"], artifacts)


def test_editing_the_key_invalidates_the_signature(artifacts: Settings) -> None:
    """An expired link is re-signable; a tampered one is not, and they differ."""
    params = sign(object_key("abc", 1, "html"), artifacts)

    with pytest.raises(CloudObjectError, match="signature"):
        verify(object_key("other", 1, "html"), params["expires"], params["signature"], artifacts)


def test_extending_the_deadline_invalidates_the_signature(artifacts: Settings) -> None:
    key = object_key("abc", 1, "html")
    params = sign(key, artifacts)
    later = str(int(params["expires"]) + 86_400)

    with pytest.raises(CloudObjectError, match="signature"):
        verify(key, later, params["signature"], artifacts)


# --- the API -------------------------------------------------------------------


async def test_publishing_writes_an_object_and_records_it(
    session: AsyncSession, client: httpx.AsyncClient
) -> None:
    comparison = await seed(session)

    response = await client.post(f"/api/v1/comparisons/{comparison.id}/publish")

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["simulated"] is True
    assert body["version"] == 1
    assert body["key"] == f"visiondiff-reports/{comparison.id}/v1/report.html"
    assert body["uri"].startswith("s3://")
    assert body["etag"].startswith('"') and body["etag"].endswith('"')
    assert body["size_bytes"] > 0

    stored = (await session.execute(select(Report))).scalar_one()
    assert stored.cloud_key == body["key"]
    assert Path(stored.file_path).is_file()


async def test_publishing_twice_takes_the_next_version(
    session: AsyncSession, client: httpx.AsyncClient
) -> None:
    comparison = await seed(session)

    first = (await client.post(f"/api/v1/comparisons/{comparison.id}/publish")).json()
    second = (await client.post(f"/api/v1/comparisons/{comparison.id}/publish")).json()

    assert (first["version"], second["version"]) == (1, 2)
    assert first["key"] != second["key"]
    assert Path(first["key"]).name == Path(second["key"]).name == "report.html"
    assert (await session.execute(select(func.count()).select_from(Report))).scalar_one() == 2


async def test_the_presigned_url_serves_the_bytes_that_were_published(
    session: AsyncSession, client: httpx.AsyncClient
) -> None:
    """End to end: publish, then fetch through the link the UI would hand over."""
    comparison = await seed(session)
    published = (await client.post(f"/api/v1/comparisons/{comparison.id}/publish")).json()

    fetched = await client.get(published["url"])

    assert fetched.status_code == 200
    assert fetched.headers["content-type"].startswith("text/html")
    assert fetched.text.startswith("<!doctype html>")
    assert f'"{hashlib.md5(fetched.content).hexdigest()}"' == published["etag"]


async def test_a_tampered_presigned_url_is_refused(
    session: AsyncSession, client: httpx.AsyncClient
) -> None:
    comparison = await seed(session)
    published = (await client.post(f"/api/v1/comparisons/{comparison.id}/publish")).json()

    # The key is percent-encoded in the query string, so the edit has to be made
    # there. Asserted rather than assumed: a replace that silently matched
    # nothing would fetch the untampered URL and pass for the wrong reason.
    assert "%2Fv1%2F" in published["url"]
    tampered = published["url"].replace("%2Fv1%2F", "%2Fv2%2F")

    response = await client.get(tampered)

    assert response.status_code == 400
    assert response.json()["code"] == "cloud_object_error"
    assert "signature" in response.json()["message"]


async def test_publications_are_listed_newest_first(
    session: AsyncSession, client: httpx.AsyncClient
) -> None:
    """Two publishes in quick succession still list v2 above v1.

    Caught this for real: ``datetime.now`` resolves to about 15 ms on Windows,
    so both rows took the *same* ``created_at`` and SQLite returned them in
    whatever order it liked. Ordering by time alone was a coin flip.
    """
    comparison = await seed(session)
    await client.post(f"/api/v1/comparisons/{comparison.id}/publish")
    await client.post(f"/api/v1/comparisons/{comparison.id}/publish")

    body = (await client.get(f"/api/v1/comparisons/{comparison.id}/publications")).json()

    assert body["total"] == 2
    assert [row["version"] for row in body["publications"]] == [2, 1]
    # Re-signed on read, so a listed URL is always usable rather than expired.
    assert all("signature=" in row["url"] for row in body["publications"])


async def test_an_unfinished_comparison_cannot_be_published(
    session: AsyncSession, client: httpx.AsyncClient
) -> None:
    """The same refusal as the export. A verdict is what is being published."""
    from app.core.glossary import ComparisonStatus

    comparison = await seed(session, status=ComparisonStatus.CANCELLED, verdict=None)

    response = await client.post(f"/api/v1/comparisons/{comparison.id}/publish")

    assert response.status_code == 409
    assert response.json()["code"] == "report_not_available"
    assert (await session.execute(select(func.count()).select_from(Report))).scalar_one() == 0


# --- the cached-fingerprint lookup ---------------------------------------------


async def test_a_preview_over_two_finished_runs_finds_the_comparison_they_made(
    session: AsyncSession, client: httpx.AsyncClient
) -> None:
    """The banner's whole job: recognise work already on disk before it is redone.

    Driven through the two-reused-runs path, which is the one that needs no
    LM Studio — the fingerprint of a reused side is the one its run was executed
    under, read straight off the row.
    """
    comparison = await seed(session)

    response = await client.post(
        "/api/v1/comparisons/preview",
        json={
            "baseline": {"run_id": comparison.baseline_run_id},
            "candidate": {"run_id": comparison.candidate_run_id},
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["fingerprint"] == comparison.fingerprint
    assert [row["id"] for row in body["cached"]] == [comparison.id]
    assert body["cached"][0]["verdict"] == "no_change"
    assert "n=4" in body["cached"][0]["verdict_summary"]
    # A match never blocks a re-run; it says what the next one would be numbered.
    assert body["next_run_seq"] == 2


async def test_swapping_the_sides_is_a_different_fingerprint(
    session: AsyncSession, client: httpx.AsyncClient
) -> None:
    """A versus B and B versus A are opposite questions, so they must not collide."""
    comparison = await seed(session)

    swapped = (
        await client.post(
            "/api/v1/comparisons/preview",
            json={
                "baseline": {"run_id": comparison.candidate_run_id},
                "candidate": {"run_id": comparison.baseline_run_id},
            },
        )
    ).json()

    assert swapped["fingerprint"] != comparison.fingerprint
    assert swapped["cached"] == []


async def test_a_preview_creates_nothing(session: AsyncSession, client: httpx.AsyncClient) -> None:
    """It is a question, not an instruction. No row, no GPU, no lock."""
    from app.db.models import Comparison, Run

    comparison = await seed(session)
    before = (
        (await session.execute(select(func.count()).select_from(Comparison))).scalar_one(),
        (await session.execute(select(func.count()).select_from(Run))).scalar_one(),
    )

    await client.post(
        "/api/v1/comparisons/preview",
        json={
            "baseline": {"run_id": comparison.baseline_run_id},
            "candidate": {"run_id": comparison.candidate_run_id},
        },
    )

    after = (
        (await session.execute(select(func.count()).select_from(Comparison))).scalar_one(),
        (await session.execute(select(func.count()).select_from(Run))).scalar_one(),
    )
    assert before == after


async def test_a_preview_of_an_unpairable_selection_is_refused(
    session: AsyncSession, client: httpx.AsyncClient
) -> None:
    """The same vetting as a create, so the banner cannot promise a bad pairing."""
    comparison = await seed(session)

    response = await client.post(
        "/api/v1/comparisons/preview",
        json={
            "baseline": {"run_id": comparison.baseline_run_id},
            "candidate": {"run_id": comparison.baseline_run_id},
        },
    )

    assert response.status_code == 422
    assert response.json()["code"] == "run_not_comparable"
