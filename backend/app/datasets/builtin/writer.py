"""Turning a :class:`DatasetSpec` into a Dataset directory on disk.

Generated rather than committed. The images are a deterministic function of the
seed, so checking in four hundred PNGs would be storing a cache in version
control: it would bloat every clone, produce unreadable diffs, and still have to
be regenerated whenever a generator changed. ``setup.bat`` builds them instead,
and the content hash written here is what proves two machines produced the same
bytes.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import yaml

from app.core.config import Settings, get_settings
from app.core.errors import DatasetInvalidError
from app.core.logging import get_logger
from app.datasets.builtin.spec import DatasetSpec
from app.datasets.registry import read_package
from app.datasets.schema import (
    IMAGES_DIRNAME,
    MANIFEST_FILENAME,
    SAMPLES_FILENAME,
    DatasetManifest,
    SampleRecord,
    compute_content_hash,
    sha256_file,
)

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class GenerationResult:
    slug: str
    directory: Path
    sample_count: int
    content_hash: str
    #: True when a verified Dataset from the same generator was already in place
    #: and nothing was rewritten.
    skipped: bool


def generator_signature(spec: DatasetSpec) -> str:
    """Identify the generator configuration that produced a Dataset.

    Covers what is declared — slug, version, seed, sample count, Task Type — and
    deliberately not the drawing code itself, which cannot be hashed usefully.
    Editing a generator therefore needs ``--force``; that is documented on the
    script's flag rather than hidden behind a stale-cache heuristic.
    """
    payload = f"{spec.slug}|{spec.version}|{spec.seed}|{spec.sample_count}|{spec.task_type}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def write_dataset(
    spec: DatasetSpec,
    root: Path | None = None,
    *,
    force: bool = False,
    settings: Settings | None = None,
) -> GenerationResult:
    """Generate ``spec`` into ``root/<slug>/``.

    Re-running is cheap and safe: a Dataset already on disk from the same
    generator configuration, which still verifies against its own content hash,
    is left exactly as it is.
    """
    settings = settings or get_settings()
    base = root or settings.datasets_dir
    directory = base / spec.slug

    if not force and (existing := _verified_hash(directory, spec)) is not None:
        log.info("dataset_up_to_date", slug=spec.slug, hash=existing[:12])
        return GenerationResult(spec.slug, directory, spec.sample_count, existing, skipped=True)

    if directory.exists():
        # A stale image left behind by an earlier generator would still match its
        # own recorded hash and would never be noticed. Start clean.
        shutil.rmtree(directory)
    (directory / IMAGES_DIRNAME).mkdir(parents=True)

    records: list[SampleRecord] = []
    for index in range(spec.sample_count):
        sample = spec.build(spec.rng_for(index), index)
        relative = f"{IMAGES_DIRNAME}/{sample.sample_id}.png"
        image_path = directory / relative
        # optimize=True is deterministic and shaves roughly a third off a flat
        # synthetic image. Pillow writes no timestamp chunk, so bytes stay stable.
        sample.image.save(image_path, format="PNG", optimize=True)

        records.append(
            SampleRecord(
                sample_id=sample.sample_id,
                task_type=sample.task_type,
                prompt=sample.prompt,
                images=[relative],
                image_sha256=[sha256_file(image_path)],
                ground_truth=sample.ground_truth,
                choices=sample.choices,
                tags=list(sample.tags),
                difficulty=sample.difficulty,
            )
        )

    manifest = DatasetManifest(
        slug=spec.slug,
        version=spec.version,
        name=spec.name,
        description=spec.description,
        task_types=sorted({r.task_type for r in records}),
        sample_count=len(records),
        license_name=spec.license_name,
        license_url=spec.license_url,
        attribution=spec.attribution,
        builtin=True,
        generator=generator_signature(spec),
        seed=spec.seed,
        thumbnail=records[0].images[0],
    )
    manifest.content_hash = compute_content_hash(manifest, records)

    write_samples(directory / SAMPLES_FILENAME, records)
    write_manifest(directory / MANIFEST_FILENAME, manifest)

    log.info(
        "dataset_generated", slug=spec.slug, samples=len(records), hash=manifest.content_hash[:12]
    )
    return GenerationResult(
        spec.slug, directory, len(records), manifest.content_hash, skipped=False
    )


def _verified_hash(directory: Path, spec: DatasetSpec) -> str | None:
    """The content hash of an existing Dataset, if it is this generator's output.

    Returns ``None`` — meaning "regenerate" — whenever anything is off: no
    directory, a different generator configuration, or a package that no longer
    verifies against its own hashes.
    """
    if not (directory / MANIFEST_FILENAME).exists():
        return None
    try:
        package = read_package(directory)
    except DatasetInvalidError as exc:
        log.info("dataset_regenerating", slug=spec.slug, reason=exc.message)
        return None
    if package.manifest.generator != generator_signature(spec):
        return None
    return package.manifest.content_hash


def write_samples(path: Path, records: list[SampleRecord]) -> None:
    """One JSON object per line, keys sorted, LF endings.

    The byte layout is fixed on purpose: this file is hashed, and a change of
    separator or key order would be indistinguishable from a change in Ground
    Truth.
    """
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            payload = record.model_dump(mode="json", exclude_none=False)
            handle.write(json.dumps(payload, sort_keys=True, ensure_ascii=False))
            handle.write("\n")


def write_manifest(path: Path, manifest: DatasetManifest) -> None:
    path.write_text(
        yaml.safe_dump(
            manifest.model_dump(mode="json"),
            sort_keys=True,
            allow_unicode=True,
            default_flow_style=False,
        ),
        encoding="utf-8",
        newline="\n",
    )


def write_all(
    root: Path | None = None, *, force: bool = False, settings: Settings | None = None
) -> list[GenerationResult]:
    """Generate every built-in Dataset."""
    from app.datasets.builtin import SPECS

    return [write_dataset(spec, root, force=force, settings=settings) for spec in SPECS]
