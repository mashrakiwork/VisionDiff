"""Dataset catalog: gallery, Sample browser, images and import.

Reads come from the database, which is an index over the directories on disk;
the disk is authoritative, and ``POST /datasets/sync`` reconciles the two.

Image bytes are served through this API rather than by mounting the datasets
directory as static files. Mounting it would expose every file under the root,
including a manifest naming a local path, and would bypass the containment check
that turns a Sample's relative path into a real one.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, Query, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import (
    ConfirmationRequiredError,
    DatasetInvalidError,
    DatasetNotEditableError,
    DatasetNotFoundError,
)
from app.core.glossary import TaskType
from app.core.logging import get_logger
from app.datasets import importer, maintenance
from app.datasets.loader import current_dataset, sync_datasets
from app.datasets.registry import find_package
from app.db.models import Comparison, Dataset, Run, Sample
from app.db.session import get_db

log = get_logger(__name__)

router = APIRouter(tags=["datasets"])

#: Content types served for Sample images. Anything else is refused rather than
#: guessed: this endpoint returns bytes from disk, and a wrong or absent type is
#: how a stored file ends up being interpreted as something executable.
#: Ceiling on one page of Samples. Chosen so "show the whole Dataset at once" is
#: possible for anything of a sensible size — every bundled Dataset is 120 or
#: fewer — while still refusing to serialise a five-thousand-Sample import into a
#: single response. Past this, paging is the right answer and saying so beats
#: hanging the browser.
MAX_SAMPLES_PER_REQUEST = 1000

_IMAGE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
}


class DatasetOut(BaseModel):
    slug: str
    version: str
    name: str
    description: str
    task_types: list[str]
    sample_count: int
    license_name: str
    license_url: str
    attribution: str
    source_url: str
    content_hash: str
    is_builtin: bool
    thumbnail: str

    #: Runs and Comparisons recorded against this Dataset. Nonzero locks it: its
    #: identity is inside their Fingerprints, so changing it would leave a stored
    #: measurement describing a Dataset that no longer exists.
    measurement_count: int = 0
    #: Whether the UI should offer Edit and Delete at all, and why not.
    is_editable: bool = False
    not_editable_reason: str = ""

    @classmethod
    def from_row(cls, row: Dataset, measurement_count: int = 0) -> DatasetOut:
        return cls(
            slug=row.slug,
            version=row.version,
            name=row.name,
            description=row.description,
            task_types=list(row.task_types or []),
            sample_count=row.sample_count,
            license_name=row.license_name,
            license_url=row.license_url,
            attribution=row.attribution,
            source_url=row.source_url,
            content_hash=row.content_hash,
            is_builtin=row.is_builtin,
            thumbnail=row.thumbnail_path,
            measurement_count=measurement_count,
            is_editable=not row.is_builtin and measurement_count == 0,
            not_editable_reason=_not_editable_reason(row, measurement_count),
        )


def _not_editable_reason(row: Dataset, measurement_count: int) -> str:
    """Why a Dataset is locked, in the words the tooltip shows.

    Stated rather than left to the UI to infer from two booleans: the two reasons
    are unrelated, and which one applies is the whole content of the message.
    """
    if row.is_builtin:
        return (
            "Built-in datasets are generated from a fixed seed, so a run over one is "
            "comparable with a run taken on another machine. Import a copy to change it."
        )
    if measurement_count:
        one = measurement_count == 1
        return (
            f"{measurement_count} {'measurement was' if one else 'measurements were'} taken "
            "against this dataset. Its content hash is part of "
            f"{'its fingerprint' if one else 'their fingerprints'}, so editing or deleting it "
            f"would leave {'it' if one else 'them'} describing a dataset that no longer exists. "
            f"Delete {'that run or comparison' if one else 'those runs and comparisons'} first."
        )
    return ""


class DatasetListOut(BaseModel):
    datasets: list[DatasetOut]
    total_samples: int
    #: Directory name to the reason it could not be loaded. A Dataset that fails
    #: validation must be visible as a failure, not simply absent.
    rejected: dict[str, str] = Field(default_factory=dict)


class SampleOut(BaseModel):
    sample_id: str
    ordinal: int
    task_type: str
    prompt: str
    images: list[str]
    ground_truth: Any
    choices: list[str] | None
    tags: list[str]
    difficulty: str


class SampleListOut(BaseModel):
    slug: str
    samples: list[SampleOut]
    total: int
    offset: int
    limit: int


@router.get("/datasets", response_model=DatasetListOut)
async def list_datasets(session: AsyncSession = Depends(get_db)) -> DatasetListOut:
    """Every Dataset available for a Comparison.

    Syncs from disk first. Datasets are generated by a script and imported by
    hand, so the directory can change without the server knowing, and a gallery
    that needed a restart to notice would be a bug report waiting to happen.
    """
    report = await sync_datasets(session)
    # One card per Dataset, at the version on disk. A row is never deleted —
    # historical Runs hold a foreign key to it — so a version bump leaves the
    # previous version in the index, and listing every row would show the same
    # Dataset twice with only a version string between them. The superseded row
    # stays reachable through the Runs that measured it, which is the only place
    # it means anything.
    rows = [
        row
        for row in (await session.execute(select(Dataset).order_by(Dataset.slug))).scalars().all()
        if row.is_current and row.slug not in report.missing
    ]
    usage = await _measurement_counts(session)

    return DatasetListOut(
        datasets=[DatasetOut.from_row(row, usage.get(row.id, 0)) for row in rows],
        total_samples=sum(row.sample_count for row in rows),
        rejected=report.rejected,
    )


async def _measurement_counts(session: AsyncSession) -> dict[str, int]:
    """Runs plus Comparisons per Dataset id, in two queries rather than per row.

    Both are counted because both hold a foreign key to the Dataset and both are
    measurements: a Comparison's Verdict is as much a statement about this
    Dataset as a Run's Scorecard is.
    """
    counts: dict[str, int] = {}
    for table in (Run, Comparison):
        rows = await session.execute(
            select(table.dataset_id, func.count()).group_by(table.dataset_id)
        )
        for dataset_id, count in rows.all():
            counts[dataset_id] = counts.get(dataset_id, 0) + int(count)
    return counts


@router.post("/datasets/sync", response_model=DatasetListOut)
async def sync(session: AsyncSession = Depends(get_db)) -> DatasetListOut:
    """Re-read the datasets directory. Same response as the listing."""
    return await list_datasets(session)


@router.get("/datasets/{slug}", response_model=DatasetOut)
async def get_dataset(slug: str, session: AsyncSession = Depends(get_db)) -> DatasetOut:
    row = await _require_dataset(session, slug)
    return DatasetOut.from_row(row, (await _measurement_counts(session)).get(row.id, 0))


@router.get("/datasets/{slug}/samples", response_model=SampleListOut)
async def list_samples(
    slug: str,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=MAX_SAMPLES_PER_REQUEST)] = 24,
    task_type: Annotated[TaskType | None, Query()] = None,
    difficulty: Annotated[str, Query(max_length=16)] = "",
    session: AsyncSession = Depends(get_db),
) -> SampleListOut:
    """A page of Samples, in evaluation order.

    Paged rather than returned whole: a Dataset is a few hundred Samples with
    Ground Truth objects attached, and the browser only ever shows a screenful.
    """
    dataset = await _require_dataset(session, slug)

    conditions = [Sample.dataset_id == dataset.id]
    if task_type is not None:
        conditions.append(Sample.task_type == task_type)
    if difficulty:
        conditions.append(Sample.difficulty == difficulty)

    total = (
        await session.execute(select(func.count()).select_from(Sample).where(*conditions))
    ).scalar_one()

    rows = (
        (
            await session.execute(
                select(Sample)
                .where(*conditions)
                .order_by(Sample.ordinal)
                .offset(offset)
                .limit(limit)
            )
        )
        .scalars()
        .all()
    )

    return SampleListOut(
        slug=slug,
        total=int(total),
        offset=offset,
        limit=limit,
        samples=[
            SampleOut(
                sample_id=row.external_id,
                ordinal=row.ordinal,
                task_type=str(row.task_type),
                prompt=row.prompt,
                images=list(row.image_paths or []),
                ground_truth=row.ground_truth,
                choices=row.choices,
                tags=list(row.tags or []),
                difficulty=row.difficulty,
            )
            for row in rows
        ],
    )


@router.get("/datasets/{slug}/image", response_class=FileResponse)
async def get_sample_image(
    slug: str,
    path: Annotated[str, Query(description="Sample image path, relative to the dataset.")],
) -> Response:
    """Serve one Sample image.

    The path is resolved by :meth:`DatasetPackage.image_path`, which re-checks
    containment inside the Dataset directory, and the extension must be one this
    API is willing to serve. Both guards matter: this is a user-supplied string
    being turned into a file read.
    """
    package = find_package(slug)
    resolved = package.image_path(path)

    media_type = _IMAGE_TYPES.get(resolved.suffix.lower())
    if media_type is None:
        raise DatasetInvalidError(f"'{resolved.name}' is not a supported image format.")
    if not resolved.is_file():
        raise DatasetNotFoundError(f"Image '{path}' is not in dataset '{slug}'.")

    # Immutable: a Sample image is content-addressed by the Dataset's hash, and a
    # changed image means a new Dataset version rather than a new file at the
    # same path.
    return FileResponse(
        resolved, media_type=media_type, headers={"Cache-Control": "public, max-age=86400"}
    )


# --- import ------------------------------------------------------------------


class ImportRequest(BaseModel):
    #: A directory on this machine. VisionDiff runs locally against the user's own
    #: filesystem — the same assumption that lets it delete Models from disk — so
    #: a path is the honest interface here, not a file upload of a folder.
    path: str = Field(min_length=1)
    slug: str = Field(min_length=1, max_length=128)
    name: str = ""
    description: str = ""
    license_name: str = "unknown"
    license_url: str = ""
    attribution: str = ""


class RowErrorOut(BaseModel):
    line: int
    message: str


class ImportReportOut(BaseModel):
    slug: str
    source: str
    ok: bool
    valid_samples: int
    task_types: list[str]
    errors: list[RowErrorOut]
    error_count: int
    warnings: list[str]
    total_image_mb: float
    imported: bool = False

    @classmethod
    def from_report(
        cls, report: importer.ImportReport, *, imported: bool = False
    ) -> ImportReportOut:
        return cls(
            slug=report.slug,
            source=str(report.source),
            ok=report.ok,
            valid_samples=report.valid_samples,
            task_types=report.task_types,
            errors=[RowErrorOut(line=e.line, message=e.message) for e in report.errors],
            error_count=report.error_count,
            warnings=report.warnings,
            total_image_mb=round(report.total_image_bytes / 1024**2, 2),
            imported=imported,
        )


@router.post("/datasets/validate", response_model=ImportReportOut)
async def validate_import(request: Annotated[ImportRequest, Body()]) -> ImportReportOut:
    """Check a candidate directory. Writes nothing, ever.

    Separate from the import itself so the UI can show every bad row before the
    user commits to anything.
    """
    return ImportReportOut.from_report(importer.inspect(Path(request.path), request.slug))


@router.post("/datasets/import", response_model=ImportReportOut)
async def import_dataset(
    request: Annotated[ImportRequest, Body()],
    session: AsyncSession = Depends(get_db),
) -> ImportReportOut:
    """Validate, copy in, and register a Dataset. Refuses to overwrite."""
    report = importer.import_dataset(
        Path(request.path),
        request.slug,
        name=request.name,
        description=request.description,
        license_name=request.license_name,
        license_url=request.license_url,
        attribution=request.attribution,
    )
    await sync_datasets(session)
    return ImportReportOut.from_report(report, imported=True)


async def _require_dataset(session: AsyncSession, slug: str) -> Dataset:
    row = await current_dataset(session, slug)
    if row is None:
        raise DatasetNotFoundError(f"Dataset '{slug}' does not exist.")
    return row


# --- editing and removing an import -------------------------------------------


class DatasetEditRequest(BaseModel):
    """What an edit may change: the description, never the data.

    Ground Truth, Samples and images are absent on purpose. They are what a Run
    measured, and the case for a Verdict rests on their not moving underneath it.
    A Dataset whose answers are wrong is deleted and re-imported from a corrected
    source, which is honestly a different Dataset because it produces different
    Scores.
    """

    name: str = Field(min_length=1, max_length=256)
    description: str = Field(default="", max_length=4000)
    license_name: str = Field(default="unknown", max_length=128)
    license_url: str = Field(default="", max_length=512)
    attribution: str = Field(default="", max_length=2000)


@router.patch("/datasets/{slug}", response_model=DatasetOut)
async def edit_dataset(
    slug: str,
    request: Annotated[DatasetEditRequest, Body()],
    session: AsyncSession = Depends(get_db),
) -> DatasetOut:
    """Rewrite an imported Dataset's manifest.

    Refused for a built-in, and refused once anything has been measured against
    it — the content hash covers the manifest, so a rename really does change the
    Dataset's identity, and a stored Run's Fingerprint carries the old one.
    """
    await _require_unlocked(session, slug)

    maintenance.edit_dataset(
        slug,
        name=request.name,
        description=request.description,
        license_name=request.license_name,
        license_url=request.license_url,
        attribution=request.attribution,
    )
    # Through the ordinary sync, so the row is updated by the same code path that
    # notices a dataset changed on disk for any other reason.
    await sync_datasets(session)
    return await get_dataset(slug, session)


class DatasetDeletedOut(BaseModel):
    slug: str
    deleted: bool
    samples_deleted: int
    path: str


@router.delete("/datasets/{slug}", response_model=DatasetDeletedOut)
async def delete_dataset(
    slug: str,
    confirm: Annotated[bool, Query(description="Required. This removes files from disk.")] = False,
    session: AsyncSession = Depends(get_db),
) -> DatasetDeletedOut:
    """Remove an imported Dataset from disk and from the index.

    Real files, so it takes the same shape as deleting a Model: an explicit
    ``confirm``, a containment re-check immediately before the removal, and a
    flat refusal for anything the app did not import.
    """
    row = await _require_unlocked(session, slug)
    if not confirm:
        raise ConfirmationRequiredError(
            f"Deleting '{row.name}' removes {row.sample_count} samples and their images from disk.",
            remedy="Re-send with confirm=true.",
        )

    sample_count = row.sample_count
    path = maintenance.delete_dataset(slug)

    # The row goes after the directory, not before: a failed removal must leave
    # the index describing what is still there. Samples cascade with it.
    await session.delete(row)
    await session.commit()

    return DatasetDeletedOut(slug=slug, deleted=True, samples_deleted=sample_count, path=str(path))


async def _require_unlocked(session: AsyncSession, slug: str) -> Dataset:
    """The Dataset, if it may be changed at all. Otherwise the reason it may not.

    Checked here rather than in :mod:`app.datasets.maintenance` because "has
    anything measured this?" is a database question, and the disk layer has no
    business knowing about Runs.
    """
    row = await _require_dataset(session, slug)
    measurements = (await _measurement_counts(session)).get(row.id, 0)
    if row.is_builtin or measurements:
        raise DatasetNotEditableError(
            f"'{row.name}' cannot be changed.",
            remedy=_not_editable_reason(row, measurements),
        )
    return row
