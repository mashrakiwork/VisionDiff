"""Syncing Dataset directories into the database.

Uses a real SQLite database and real directories. The interesting behaviour here
is what happens on the *second* sync — unchanged, changed, disappeared — and none
of that is observable against a mock.
"""

from __future__ import annotations

import json
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.datasets.loader import sync_datasets
from app.datasets.schema import MANIFEST_FILENAME, SAMPLES_FILENAME, compute_content_hash
from app.db.models import Dataset, Sample
from tests.test_dataset_registry import build_dataset


def settings_for(tmp_path: Path) -> Settings:
    return Settings(datasets_dir=tmp_path)


async def test_sync_inserts_datasets_and_samples(db_session: AsyncSession, tmp_path: Path) -> None:
    build_dataset(tmp_path, "demo-mini")

    report = await sync_datasets(db_session, settings_for(tmp_path))

    assert report.added == ["demo-mini"]
    row = (await db_session.execute(select(Dataset))).scalar_one()
    assert row.sample_count == 3
    assert row.task_types == ["ocr_text"]

    samples = (await db_session.execute(select(Sample).order_by(Sample.ordinal))).scalars().all()
    assert [s.external_id for s in samples] == ["s-0", "s-1", "s-2"]
    assert [s.ordinal for s in samples] == [0, 1, 2]


async def test_syncing_twice_changes_nothing(db_session: AsyncSession, tmp_path: Path) -> None:
    """The gallery syncs on every load, so a no-op sync must really be a no-op."""
    build_dataset(tmp_path, "demo-mini")
    settings = settings_for(tmp_path)

    await sync_datasets(db_session, settings)
    second = await sync_datasets(db_session, settings)

    assert second.unchanged == ["demo-mini"]
    assert second.added == [] and second.updated == []


async def test_a_changed_dataset_replaces_its_samples(
    db_session: AsyncSession, tmp_path: Path
) -> None:
    """Removed Samples must disappear, or a Report's denominator would be wrong."""
    directory = build_dataset(tmp_path, "demo-mini")
    settings = settings_for(tmp_path)
    await sync_datasets(db_session, settings)

    rows = [
        json.loads(line)
        for line in (directory / SAMPLES_FILENAME).read_text(encoding="utf-8").splitlines()
    ][:2]
    (directory / SAMPLES_FILENAME).write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n", encoding="utf-8"
    )
    _rewrite_manifest(directory, rows)

    report = await sync_datasets(db_session, settings)

    assert report.updated == ["demo-mini"]
    row = (await db_session.execute(select(Dataset))).scalar_one()
    assert row.sample_count == 2
    assert len((await db_session.execute(select(Sample))).scalars().all()) == 2


async def test_a_dataset_removed_from_disk_is_reported_not_deleted(
    db_session: AsyncSession, tmp_path: Path
) -> None:
    """Runs hold a foreign key to a Dataset.

    Deleting the row to tidy up an index would either orphan or cascade into
    historical Runs, so a vanished directory is reported instead.
    """
    import shutil

    directory = build_dataset(tmp_path, "demo-mini")
    settings = settings_for(tmp_path)
    await sync_datasets(db_session, settings)

    shutil.rmtree(directory)
    report = await sync_datasets(db_session, settings)

    assert report.missing == ["demo-mini"]
    assert (await db_session.execute(select(Dataset))).scalar_one().slug == "demo-mini"


async def test_a_broken_dataset_is_reported_with_its_reason(
    db_session: AsyncSession, tmp_path: Path
) -> None:
    build_dataset(tmp_path, "good-mini")
    broken = tmp_path / "broken-mini"
    broken.mkdir()
    (broken / MANIFEST_FILENAME).write_text("slug: broken-mini\n", encoding="utf-8")

    report = await sync_datasets(db_session, settings_for(tmp_path))

    assert report.added == ["good-mini"]
    assert "broken-mini" in report.rejected


def _rewrite_manifest(directory: Path, rows: list[dict[str, object]]) -> None:
    """Update sample_count and content_hash after editing samples.jsonl."""
    import yaml

    from app.datasets.schema import DatasetManifest, SampleRecord

    raw = yaml.safe_load((directory / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    manifest = DatasetManifest.model_validate(raw)
    records = [SampleRecord.model_validate(row) for row in rows]
    manifest.sample_count = len(records)
    manifest.content_hash = ""
    manifest.content_hash = compute_content_hash(manifest, records)
    (directory / MANIFEST_FILENAME).write_text(
        yaml.safe_dump(manifest.model_dump(mode="json"), sort_keys=True), encoding="utf-8"
    )
