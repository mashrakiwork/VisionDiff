"""Importing somebody else's data as a Dataset.

The whole value of this path is the error report. Anyone can write a loop that
reads a JSONL file; what makes an import usable is being told *which line* is
wrong and *why*, all of them at once, before anything has been written. So
inspection and import are two separate calls: :func:`inspect` never writes, and
the UI shows its report before offering to proceed.

The accepted layout is deliberately the obvious one — a directory holding
``images/`` and ``ground_truth.jsonl`` — and the field names are accepted in
their common spellings (``id`` or ``sample_id``, ``image`` or ``images``) rather
than demanding VisionDiff's internal ones. Strictness belongs on the Ground
Truth, which has to be scoreable, not on the key someone happened to use.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.core.config import Settings, get_settings
from app.core.errors import DatasetInvalidError
from app.core.logging import get_logger
from app.datasets.builtin.writer import write_manifest, write_samples
from app.datasets.registry import is_valid_slug, read_package
from app.datasets.schema import (
    IMAGES_DIRNAME,
    MANIFEST_FILENAME,
    SAMPLES_FILENAME,
    DatasetManifest,
    SampleRecord,
    compute_content_hash,
    describe_validation_error,
    sha256_file,
)

log = get_logger(__name__)

#: The file an import is read from. ``samples.jsonl`` is accepted too, so a
#: Dataset exported by VisionDiff can be re-imported without being renamed.
GROUND_TRUTH_FILENAMES = ("ground_truth.jsonl", "samples.jsonl")

#: Past this many, an import is almost certainly a mistake — a full benchmark
#: rather than a mini-dataset — and every Run over it would take hours.
MAX_SAMPLES = 5_000

#: Errors beyond this are counted but not listed. Twenty is enough to see the
#: pattern; two thousand is a wall of text nobody reads.
MAX_REPORTED_ERRORS = 20


@dataclass(frozen=True, slots=True)
class RowError:
    line: int
    message: str


@dataclass(frozen=True, slots=True)
class ImportReport:
    """The outcome of inspecting a candidate directory. Written by nobody."""

    source: Path
    slug: str
    valid_samples: int = 0
    task_types: list[str] = field(default_factory=list)
    errors: list[RowError] = field(default_factory=list)
    error_count: int = 0
    warnings: list[str] = field(default_factory=list)
    total_image_bytes: int = 0

    @property
    def ok(self) -> bool:
        return self.error_count == 0 and self.valid_samples > 0


def _ground_truth_path(source: Path) -> Path:
    for name in GROUND_TRUTH_FILENAMES:
        candidate = source / name
        if candidate.exists():
            return candidate
    raise DatasetInvalidError(
        f"'{source}' has no {GROUND_TRUTH_FILENAMES[0]}.",
        remedy=(
            f"An importable dataset is a directory containing {IMAGES_DIRNAME}/ and "
            f"{GROUND_TRUTH_FILENAMES[0]} — one JSON object per line."
        ),
    )


def _normalise_row(payload: dict[str, Any]) -> dict[str, Any]:
    """Accept the common spellings of each field before strict validation."""
    row = dict(payload)

    if "sample_id" not in row:
        for alias in ("id", "sampleId", "sample"):
            if alias in row:
                row["sample_id"] = row.pop(alias)
                break

    if "images" not in row:
        for alias in ("image", "image_path", "file"):
            if alias in row:
                value = row.pop(alias)
                row["images"] = value if isinstance(value, list) else [value]
                break
    elif isinstance(row.get("images"), str):
        row["images"] = [row["images"]]

    if "ground_truth" not in row:
        for alias in ("answer", "groundTruth", "label"):
            if alias in row:
                row["ground_truth"] = row.pop(alias)
                break

    # Anything else the author carried along is theirs, not ours; dropping it is
    # friendlier than refusing the import over an unrecognised key.
    known = set(SampleRecord.model_fields)
    return {key: value for key, value in row.items() if key in known}


def inspect(source: Path, slug: str, settings: Settings | None = None) -> ImportReport:
    """Validate a candidate directory without writing anything.

    Every row is checked, not just the first failure, so one round trip tells the
    user everything they have to fix.
    """
    settings = settings or get_settings()
    source = source.expanduser()

    if not source.is_dir():
        raise DatasetInvalidError(f"'{source}' is not a directory.")
    if not is_valid_slug(slug):
        raise DatasetInvalidError(
            f"'{slug}' is not a valid dataset slug.",
            remedy="Use lowercase letters, digits, dots, dashes and underscores.",
        )
    if (settings.datasets_dir / slug).exists():
        raise DatasetInvalidError(
            f"A dataset called '{slug}' already exists.",
            remedy="Pick a different slug. Existing datasets are never overwritten.",
        )

    errors: list[RowError] = []
    warnings: list[str] = []
    records: list[SampleRecord] = []
    seen: set[str] = set()
    image_bytes = 0

    with _ground_truth_path(source).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            if len(records) + len(errors) >= MAX_SAMPLES:
                warnings.append(
                    f"Stopped after {MAX_SAMPLES} rows. Split the dataset into smaller ones."
                )
                break

            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                _add(errors, line_number, f"not valid JSON ({exc.msg})")
                continue
            if not isinstance(payload, dict):
                _add(errors, line_number, "each line must be a JSON object")
                continue

            try:
                record = SampleRecord.model_validate(_normalise_row(payload))
            except ValidationError as exc:
                _add(errors, line_number, describe_validation_error(exc))
                continue

            if record.sample_id in seen:
                _add(errors, line_number, f"duplicate sample id '{record.sample_id}'")
                continue
            seen.add(record.sample_id)

            missing = [rel for rel in record.images if not _safe_source_path(source, rel)]
            if missing:
                _add(errors, line_number, f"image not found: {', '.join(missing)}")
                continue

            image_bytes += sum(
                path.stat().st_size
                for path in (_safe_source_path(source, rel) for rel in record.images)
                if path is not None
            )
            records.append(record)

    if not records and not errors:
        errors.append(RowError(line=0, message="the file contains no samples"))

    if records and len(records) < 30:
        warnings.append(
            f"{len(records)} samples is a small dataset. A confidence interval on a "
            "score delta will be wide, and most comparisons will come back NO CHANGE."
        )

    return ImportReport(
        source=source,
        slug=slug,
        valid_samples=len(records),
        task_types=sorted({str(r.task_type) for r in records}),
        errors=errors[:MAX_REPORTED_ERRORS],
        error_count=len(errors),
        warnings=warnings,
        total_image_bytes=image_bytes,
    )


def _add(errors: list[RowError], line: int, message: str) -> None:
    errors.append(RowError(line=line, message=message))


def _safe_source_path(source: Path, relative: str) -> Path | None:
    """Resolve an image path inside the source directory, or return ``None``.

    Containment is checked here as well as in the schema: this is the join that
    decides which bytes get copied into the datasets directory, and a symlink
    pointing outside would otherwise pull an arbitrary file in.
    """
    root = source.resolve()
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None
    return candidate if candidate.is_file() else None


def import_dataset(
    source: Path,
    slug: str,
    *,
    name: str = "",
    description: str = "",
    license_name: str = "unknown",
    license_url: str = "",
    attribution: str = "",
    version: str = "1.0.0",
    settings: Settings | None = None,
) -> ImportReport:
    """Copy a validated directory in as a Dataset.

    Images are copied rather than referenced. A Dataset that pointed at a folder
    somewhere else on the machine would change whenever that folder changed, and
    every Run recorded against it would become unreproducible without anything
    appearing to be wrong.
    """
    settings = settings or get_settings()
    report = inspect(source, slug, settings)
    if not report.ok:
        raise DatasetInvalidError(
            f"'{slug}' has {report.error_count} invalid "
            f"{'row' if report.error_count == 1 else 'rows'} and was not imported.",
            remedy="Fix the reported rows and try again. Nothing has been written.",
        )

    source = source.expanduser()
    target = settings.datasets_dir / slug
    (target / IMAGES_DIRNAME).mkdir(parents=True)

    try:
        records = _copy_samples(source, target)
        manifest = DatasetManifest(
            slug=slug,
            version=version,
            name=name or slug,
            description=description,
            task_types=sorted({r.task_type for r in records}),
            sample_count=len(records),
            license_name=license_name or "unknown",
            license_url=license_url,
            attribution=attribution,
            source_url=str(source),
            builtin=False,
            thumbnail=records[0].images[0],
        )
        manifest.content_hash = compute_content_hash(manifest, records)
        write_samples(target / SAMPLES_FILENAME, records)
        write_manifest(target / MANIFEST_FILENAME, manifest)

        # Read it back through the ordinary path. An import that cannot be loaded
        # by the same code that loads a built-in Dataset is not an import, and
        # the moment to find that out is now, not at the next startup.
        read_package(target)
    except Exception:
        # A half-copied dataset would be discovered on the next sync and rejected
        # with a confusing hash error. Leave nothing behind.
        shutil.rmtree(target, ignore_errors=True)
        raise

    log.info("dataset_imported", slug=slug, samples=len(records), source=str(source))
    return report


def _copy_samples(source: Path, target: Path) -> list[SampleRecord]:
    """Copy images under canonical names and return the rewritten records.

    Names are reassigned from the Sample id so an imported Dataset has the same
    shape as a generated one, and so a source directory with awkward filenames
    does not leak into a path that later gets served over HTTP.
    """
    records: list[SampleRecord] = []

    with _ground_truth_path(source).open(encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            record = SampleRecord.model_validate(_normalise_row(json.loads(text)))

            copied: list[str] = []
            hashes: list[str] = []
            for index, relative in enumerate(record.images):
                origin = _safe_source_path(source, relative)
                if origin is None:  # pragma: no cover - inspect() already rejected these
                    raise DatasetInvalidError(f"image '{relative}' disappeared during import")
                suffix = origin.suffix.lower() or ".png"
                name = f"{record.sample_id}{'' if index == 0 else f'-{index}'}{suffix}"
                destination = target / IMAGES_DIRNAME / name
                shutil.copyfile(origin, destination)
                copied.append(f"{IMAGES_DIRNAME}/{name}")
                hashes.append(sha256_file(destination))

            records.append(record.model_copy(update={"images": copied, "image_sha256": hashes}))

    return records
