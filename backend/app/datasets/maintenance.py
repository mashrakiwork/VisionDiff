"""Changing and removing an imported Dataset on disk.

An import is somebody else's data taken on trust, and it can be wrong: the wrong
licence, a name that says nothing, a slug chosen in a hurry. Import is the only
way that data arrives, so without these two operations the only correction
available is deleting the directory by hand and importing it again — which the
app would then have to be told about.

Both operations are narrow on purpose.

**Only the description changes, never the data.** Ground Truth, Samples and
images are immutable once imported: they are what a Run measured, and the whole
argument for a Verdict is that the inputs cannot move underneath it. A Dataset
whose answers are wrong is not edited, it is deleted and re-imported from a
corrected source — which is a new Dataset, correctly, because it would produce
different Scores.

**Neither touches a built-in.** Those are generated from a fixed seed, so they
are byte-identical on every machine and a Run over one is comparable with a Run
someone else took. Editing one in place would break that silently; deleting one
is undone by re-running the generator, so there is nothing to offer.

The caller is responsible for the second gate — that no Run or Comparison
references the Dataset — because that lives in the database and this module
deals with the disk. :mod:`app.api.v1.datasets` applies it before calling here.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from app.core.config import Settings, get_settings
from app.core.errors import DatasetNotEditableError
from app.core.logging import get_logger
from app.datasets.builtin.writer import write_manifest
from app.datasets.registry import DatasetPackage, find_package, read_package
from app.datasets.schema import MANIFEST_FILENAME, compute_content_hash

log = get_logger(__name__)


def _require_imported(slug: str, settings: Settings | None = None) -> DatasetPackage:
    package = find_package(slug, settings)
    if package.manifest.builtin:
        raise DatasetNotEditableError(
            f"'{package.manifest.name}' is a built-in dataset.",
            remedy=(
                "Built-in datasets are generated from a fixed seed so they are identical "
                "on every machine. Import a copy under a new slug to change one."
            ),
        )
    return package


def edit_dataset(
    slug: str,
    *,
    name: str,
    description: str,
    license_name: str,
    license_url: str,
    attribution: str,
    settings: Settings | None = None,
) -> DatasetPackage:
    """Rewrite an imported Dataset's manifest, and nothing else.

    The content hash covers the manifest as well as the Samples, so renaming a
    Dataset genuinely changes its identity and the new hash is written with it.
    That is not a technicality to work around: a cached Run is served on a
    Fingerprint that includes this hash, and a Dataset that could be relabelled
    without the hash moving is one where two Runs could disagree about what they
    measured while claiming to be the same experiment.

    The version deliberately does *not* change. Bumping it would make the loader
    treat this as a second Dataset at the same slug — the database keys on
    ``(slug, version)`` — and the gallery would show the same import twice.

    Written and then read back through the ordinary loader, so an edit that
    produces a package this app cannot load fails here rather than at the next
    startup.
    """
    settings = settings or get_settings()
    package = _require_imported(slug, settings)

    manifest = package.manifest.model_copy(
        update={
            "name": name.strip() or package.manifest.name,
            "description": description.strip(),
            "license_name": license_name.strip() or "unknown",
            "license_url": license_url.strip(),
            "attribution": attribution.strip(),
        }
    )
    manifest.content_hash = compute_content_hash(manifest, package.samples)
    write_manifest(package.directory / MANIFEST_FILENAME, manifest)

    try:
        edited = read_package(package.directory)
    except Exception:
        # Put the manifest that was verifiably loadable back, so a rejected edit
        # leaves a working dataset rather than one the gallery reports as broken.
        write_manifest(package.directory / MANIFEST_FILENAME, package.manifest)
        raise

    log.info("dataset_edited", slug=slug, content_hash=manifest.content_hash[:12])
    return edited


def delete_dataset(slug: str, settings: Settings | None = None) -> Path:
    """Remove an imported Dataset's directory. Returns the path removed.

    Guarded the way Model deletion is, and for the same reason — this is one of
    the two places the app removes real files. The slug is pattern-checked before
    it is joined to anything, the directory is resolved, and containment inside
    the datasets root is re-checked immediately before the removal rather than
    trusted from the caller.
    """
    settings = settings or get_settings()
    package = _require_imported(slug, settings)

    root = settings.datasets_dir.resolve()
    directory = package.directory.resolve()
    if directory.parent != root or directory == root:
        raise DatasetNotEditableError(
            f"Dataset '{slug}' does not sit directly inside the datasets directory.",
            remedy="Remove it by hand if this is intentional.",
        )

    shutil.rmtree(directory)
    log.info("dataset_deleted", slug=slug, path=str(directory))
    return directory
