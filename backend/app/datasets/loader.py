"""Bringing verified Dataset packages into the database.

Disk is the source of truth; the database is an index over it. That direction
matters, because a Run holds a foreign key to a Dataset row and a Report must
still describe what it measured years later.

Two consequences follow, and both are deliberate:

* **Re-import is keyed on the content hash.** Same hash, no writes. A changed
  hash rewrites the Samples in place, so a Dataset whose Ground Truth was
  corrected stops matching cached Runs instead of quietly invalidating them.
* **A Dataset that disappears from disk is not deleted.** Its row is marked
  missing. Deleting it would either orphan or cascade into historical Runs, and
  destroying evidence to tidy up an index is the wrong trade.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.datasets.registry import DatasetPackage, discover
from app.db.models import Dataset, Sample

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class SyncReport:
    """What a sync changed. Returned to the UI so a refresh is not a black box."""

    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    rejected: dict[str, str] = field(default_factory=dict)

    #: ``slug`` to the version currently on disk.
    #:
    #: A Dataset row is never deleted — historical Runs point at it — so bumping a
    #: version leaves the old row in the index beside the new one, and a gallery
    #: listing every row would show the same Dataset twice. This is what tells the
    #: two apart: the version on disk is the current one, and every other row for
    #: that slug is history that only a stored Run still refers to.
    current: dict[str, str] = field(default_factory=dict)

    @property
    def total_on_disk(self) -> int:
        return len(self.added) + len(self.updated) + len(self.unchanged)


async def sync_datasets(session: AsyncSession, settings: Settings | None = None) -> SyncReport:
    """Reconcile the database with the Dataset directories on disk."""
    settings = settings or get_settings()
    discovery = discover(settings=settings)

    added: list[str] = []
    updated: list[str] = []
    unchanged: list[str] = []

    for package in discovery.packages:
        outcome = await _upsert(session, package)
        {"added": added, "updated": updated, "unchanged": unchanged}[outcome].append(package.slug)

    await _mark_current(session, {p.manifest.slug: p.manifest.version for p in discovery.packages})
    await session.commit()

    on_disk = {p.slug for p in discovery.packages}
    known = (await session.execute(select(Dataset.slug))).scalars().all()
    missing = sorted({slug for slug in known if slug not in on_disk})

    report = SyncReport(
        current={p.manifest.slug: p.manifest.version for p in discovery.packages},
        added=added,
        updated=updated,
        unchanged=unchanged,
        missing=missing,
        rejected=discovery.rejected,
    )
    log.info(
        "datasets_synced",
        added=len(added),
        updated=len(updated),
        unchanged=len(unchanged),
        missing=len(missing),
        rejected=len(discovery.rejected),
    )
    return report


async def _mark_current(session: AsyncSession, on_disk: dict[str, str]) -> None:
    """Flag the version of each slug that disk actually holds.

    The one place that knows, so the only place that decides. Every lookup by
    slug alone then has exactly one answer again — which stopped being true the
    moment a bundled Dataset was widened and its version moved, leaving two rows
    under ``ocr-mini`` and a ``MultipleResultsFound`` behind every screen that
    resolved one.

    A slug no longer on disk keeps whatever it had. Its rows are history either
    way, and rewriting them would be pretending to know something about a
    directory that is not there.
    """
    for row in (await session.execute(select(Dataset))).scalars().all():
        if row.slug not in on_disk:
            continue
        row.is_current = row.version == on_disk[row.slug]


async def _upsert(session: AsyncSession, package: DatasetPackage) -> str:
    manifest = package.manifest
    content_hash = manifest.content_hash or _recompute(package)

    existing = (
        await session.execute(
            select(Dataset).where(
                Dataset.slug == manifest.slug,
                Dataset.version == manifest.version,
            )
        )
    ).scalar_one_or_none()

    if existing is not None and existing.content_hash == content_hash:
        return "unchanged"

    if existing is None:
        dataset = Dataset(slug=manifest.slug, version=manifest.version)
        session.add(dataset)
        outcome = "added"
    else:
        dataset = existing
        # Replacing rather than merging: a Sample removed from the file must
        # disappear from the Dataset, or the sample count in a Report would be a
        # lie. The cascade on the relationship handles the deletes.
        dataset.samples.clear()
        await session.flush()
        outcome = "updated"

    dataset.name = manifest.name
    dataset.description = manifest.description
    dataset.task_types = sorted({str(s.task_type) for s in package.samples})
    dataset.sample_count = len(package.samples)
    dataset.license_name = manifest.license_name
    dataset.license_url = manifest.license_url
    dataset.attribution = manifest.attribution
    dataset.source_url = manifest.source_url
    dataset.content_hash = content_hash
    dataset.is_builtin = manifest.builtin
    dataset.thumbnail_path = manifest.thumbnail

    dataset.samples = [
        Sample(
            external_id=record.sample_id,
            ordinal=ordinal,
            task_type=record.task_type,
            prompt=record.prompt,
            image_paths=list(record.images),
            ground_truth=record.ground_truth,
            choices=record.choices,
            tags=list(record.tags),
            difficulty=record.difficulty,
        )
        for ordinal, record in enumerate(package.samples)
    ]

    await session.flush()
    return outcome


def _recompute(package: DatasetPackage) -> str:
    """Hash a package whose manifest omitted the hash.

    Only reachable for hand-written Datasets: everything VisionDiff generates or
    imports writes the hash at creation time.
    """
    from app.datasets.schema import compute_content_hash

    return compute_content_hash(package.manifest, package.samples)


async def sync_on_startup() -> SyncReport:
    """Sync using a short-lived session of its own.

    Called from the application lifespan, where there is no request and therefore
    no injected session. Failure is logged and swallowed: a malformed Dataset
    directory must not stop the server from booting, and the Datasets screen
    reports the rejection with its reason.
    """
    from app.core.errors import VisionDiffError
    from app.db.session import get_session_factory

    try:
        async with get_session_factory()() as session:
            return await sync_datasets(session)
    except (VisionDiffError, OSError) as exc:
        log.error("dataset_sync_failed", error=str(exc))
        return SyncReport()


async def current_dataset(session: AsyncSession, slug: str) -> Dataset | None:
    """The Dataset row for a slug, at the version on disk.

    Every lookup by slug goes through here. Superseded rows stay in the index —
    Runs point at them and a Report must still describe what it measured — so
    "the dataset called X" is only well defined once the current version is
    named, and leaving each call site to remember that is how one of them
    forgets.
    """
    return (
        await session.execute(
            select(Dataset).where(Dataset.slug == slug, Dataset.is_current.is_(True))
        )
    ).scalar_one_or_none()
