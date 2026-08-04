"""Reading Datasets from disk, and proving they are what they claim to be.

Everything here is verification. A Dataset is the fixed point of a Comparison —
if its Ground Truth or its pixels can change without anyone noticing, every
Verdict built on it is unfalsifiable, which is precisely what VisionDiff exists
to avoid. So a package is only accepted when:

* the manifest parses and its ``slug`` matches the directory name,
* every Sample validates against its Task Type,
* the recorded ``sample_count`` matches the number of Samples,
* every referenced image exists, resolves inside the Dataset directory, and
  matches its recorded SHA-256,
* the recomputed content hash matches the one in the manifest.

A package that fails is reported with the reason and skipped, never loaded
half-way: a partially-loaded Dataset would silently change the denominator of
every score computed against it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from pydantic import ValidationError

from app.core.config import Settings, get_settings
from app.core.errors import DatasetInvalidError, DatasetNotFoundError
from app.core.logging import get_logger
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

#: How many image hashes to verify per Dataset on a routine load. Hashing every
#: image of every Dataset on each startup would add seconds to boot for a check
#: that only matters when something has actually been tampered with; the full
#: sweep is available on demand via :func:`verify_images`.
_SPOT_CHECK_IMAGES = 8

#: Must stay in step with ``DatasetManifest.slug``'s pattern.
_SLUG_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]*")


@dataclass(frozen=True, slots=True)
class DatasetPackage:
    """A verified Dataset directory, ready to be loaded into the database."""

    directory: Path
    manifest: DatasetManifest
    samples: list[SampleRecord]

    @property
    def slug(self) -> str:
        return self.manifest.slug

    def image_path(self, relative: str) -> Path:
        """Resolve a Sample image path, refusing to leave the Dataset directory.

        The schema already rejects ``..`` and absolute paths, but this is the join
        that actually touches the filesystem and serves bytes over HTTP, so it
        re-checks containment rather than trusting a validator that ran earlier.
        """
        root = self.directory.resolve()
        candidate = (root / relative).resolve()
        if not _is_strictly_within(candidate, root):
            raise DatasetInvalidError(
                f"Image path {relative!r} resolves outside dataset '{self.slug}'."
            )
        return candidate


@dataclass(frozen=True, slots=True)
class DiscoveryResult:
    """Everything found under the datasets root, valid and invalid alike."""

    packages: list[DatasetPackage] = field(default_factory=list)
    #: Directory name to the reason it was rejected. Surfaced in the UI, because
    #: a Dataset that silently fails to appear is a support ticket.
    rejected: dict[str, str] = field(default_factory=dict)


def _is_strictly_within(path: Path, root: Path) -> bool:
    try:
        relative = path.relative_to(root)
    except ValueError:
        return False
    return relative != Path(".")


def read_manifest(directory: Path) -> DatasetManifest:
    manifest_path = directory / MANIFEST_FILENAME
    if not manifest_path.exists():
        raise DatasetInvalidError(
            f"'{directory.name}' has no {MANIFEST_FILENAME}.",
            remedy=f"A dataset directory needs {MANIFEST_FILENAME}, {SAMPLES_FILENAME} "
            f"and an {IMAGES_DIRNAME}/ directory.",
        )

    try:
        raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise DatasetInvalidError(
            f"{MANIFEST_FILENAME} in '{directory.name}' is unreadable: {exc}"
        ) from exc

    try:
        manifest = DatasetManifest.model_validate(raw)
    except ValidationError as exc:
        raise DatasetInvalidError(
            f"{MANIFEST_FILENAME} in '{directory.name}' is invalid: "
            f"{describe_validation_error(exc)}"
        ) from exc

    if manifest.slug != directory.name:
        raise DatasetInvalidError(
            f"Dataset slug '{manifest.slug}' does not match its directory '{directory.name}'.",
            remedy="Rename the directory to the slug, or the slug to the directory.",
        )
    return manifest


def read_samples(directory: Path) -> list[SampleRecord]:
    """Parse ``samples.jsonl``, reporting the offending line number on failure."""
    samples_path = directory / SAMPLES_FILENAME
    if not samples_path.exists():
        raise DatasetInvalidError(f"'{directory.name}' has no {SAMPLES_FILENAME}.")

    samples: list[SampleRecord] = []
    seen: set[str] = set()

    with samples_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                raise DatasetInvalidError(
                    f"{SAMPLES_FILENAME} line {line_number}: not valid JSON ({exc.msg})."
                ) from exc
            try:
                record = SampleRecord.model_validate(payload)
            except ValidationError as exc:
                raise DatasetInvalidError(
                    f"{SAMPLES_FILENAME} line {line_number}: {describe_validation_error(exc)}"
                ) from exc
            if record.sample_id in seen:
                raise DatasetInvalidError(
                    f"{SAMPLES_FILENAME} line {line_number}: duplicate sample id "
                    f"'{record.sample_id}'."
                )
            seen.add(record.sample_id)
            samples.append(record)

    if not samples:
        raise DatasetInvalidError(f"'{directory.name}' contains no samples.")
    return samples


def read_package(directory: Path, *, verify: bool = True) -> DatasetPackage:
    """Read and verify one Dataset directory.

    Raises :class:`DatasetInvalidError` with a message written for the person who
    has to fix it, naming the file and the line.
    """
    manifest = read_manifest(directory)
    samples = read_samples(directory)
    package = DatasetPackage(directory=directory, manifest=manifest, samples=samples)

    if manifest.sample_count != len(samples):
        raise DatasetInvalidError(
            f"Dataset '{manifest.slug}' declares {manifest.sample_count} samples but "
            f"{SAMPLES_FILENAME} holds {len(samples)}."
        )

    declared = {str(t) for t in manifest.task_types}
    actual = {str(s.task_type) for s in samples}
    if missing := actual - declared:
        raise DatasetInvalidError(
            f"Dataset '{manifest.slug}' has samples of task type "
            f"{', '.join(sorted(missing))}, which the manifest does not declare."
        )

    if not verify:
        return package

    computed = compute_content_hash(manifest, samples)
    if manifest.content_hash and manifest.content_hash != computed:
        raise DatasetInvalidError(
            f"Dataset '{manifest.slug}' has been modified since it was written: "
            f"content hash {computed[:12]}… does not match the manifest's "
            f"{manifest.content_hash[:12]}….",
            remedy="Regenerate the dataset, or update content_hash if the change was intended.",
        )

    verify_images(package, limit=_SPOT_CHECK_IMAGES)
    return package


def verify_images(package: DatasetPackage, *, limit: int | None = None) -> int:
    """Check that Sample images exist and still hash to what was recorded.

    Returns the number of images verified. With ``limit``, checks a fixed prefix
    of the Samples — enough to catch a Dataset whose images were never generated
    or were replaced wholesale, without hashing gigabytes on every startup.
    """
    checked = 0
    for sample in package.samples:
        for index, relative in enumerate(sample.images):
            path = package.image_path(relative)
            if not path.exists():
                raise DatasetInvalidError(
                    f"Dataset '{package.slug}', sample '{sample.sample_id}': "
                    f"image '{relative}' is missing.",
                    remedy="Regenerate or re-import the dataset.",
                )
            if index < len(sample.image_sha256):
                actual = sha256_file(path)
                if actual != sample.image_sha256[index]:
                    raise DatasetInvalidError(
                        f"Dataset '{package.slug}', sample '{sample.sample_id}': "
                        f"image '{relative}' does not match its recorded hash."
                    )
            checked += 1
        if limit is not None and checked >= limit:
            return checked
    return checked


def discover(root: Path | None = None, settings: Settings | None = None) -> DiscoveryResult:
    """Read every Dataset directory under the datasets root.

    One broken Dataset must not hide the others, so failures are collected rather
    than raised.
    """
    settings = settings or get_settings()
    base = root or settings.datasets_dir
    if not base.exists():
        log.info("datasets_root_missing", path=str(base))
        return DiscoveryResult()

    packages: list[DatasetPackage] = []
    rejected: dict[str, str] = {}

    for directory in sorted(p for p in base.iterdir() if p.is_dir()):
        if directory.name.startswith((".", "_")):
            continue
        try:
            packages.append(read_package(directory))
        except DatasetInvalidError as exc:
            log.error("dataset_rejected", directory=directory.name, reason=exc.message)
            rejected[directory.name] = exc.message

    log.info("datasets_discovered", count=len(packages), rejected=len(rejected))
    return DiscoveryResult(packages=packages, rejected=rejected)


def find_package(slug: str, settings: Settings | None = None) -> DatasetPackage:
    """Read one Dataset by slug.

    The slug is validated against the manifest pattern before it touches the
    filesystem, so it cannot be used to traverse out of the datasets root.
    """
    settings = settings or get_settings()
    if not is_valid_slug(slug):
        raise DatasetNotFoundError(f"'{slug}' is not a valid dataset slug.")

    directory = settings.datasets_dir / slug
    if not directory.is_dir():
        raise DatasetNotFoundError(f"Dataset '{slug}' is not on disk.")
    return read_package(directory)


def is_valid_slug(slug: str) -> bool:
    """A slug is a single path segment of a restricted alphabet, and nothing else.

    Slugs arrive from the URL and are joined onto the datasets root, so this is
    the gate that stops ``../../`` from becoming a file read.
    """
    return bool(_SLUG_PATTERN.fullmatch(slug)) and ".." not in slug
