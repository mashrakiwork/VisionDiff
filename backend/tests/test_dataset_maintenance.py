"""Editing and deleting an imported Dataset.

Against real directories, like every other test in this layer. The point of
these two operations is what they do to the disk — a manifest rewritten with a
new hash, a tree removed — and a mocked filesystem cannot be checked for either.

The invariants worth holding onto:

* a built-in is refused, both ways;
* an edit changes the content hash, because the manifest is inside it;
* an edit that would produce an unloadable package leaves the old one intact;
* a delete removes the directory and nothing above it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from app.core.config import Settings
from app.core.errors import (
    DatasetInvalidError,
    DatasetNotEditableError,
    DatasetNotFoundError,
)
from app.datasets import importer, maintenance
from app.datasets.registry import find_package
from app.datasets.schema import IMAGES_DIRNAME, MANIFEST_FILENAME
from tests.test_dataset_importer import good_rows, make_source


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(datasets_dir=tmp_path / "datasets")


@pytest.fixture
def imported(tmp_path: Path, settings: Settings) -> str:
    """One imported Dataset on disk, returned by slug."""
    source = make_source(tmp_path, good_rows(3), images=["pic-0.png", "pic-1.png", "pic-2.png"])
    importer.import_dataset(
        source,
        "incoming-mini",
        name="Incoming Mini",
        license_name="unknown",
        settings=settings,
    )
    return "incoming-mini"


def edit(slug: str, settings: Settings, **overrides: str) -> None:
    fields = {
        "name": "Incoming Mini",
        "description": "",
        "license_name": "unknown",
        "license_url": "",
        "attribution": "",
    }
    fields.update(overrides)
    maintenance.edit_dataset(slug, settings=settings, **fields)  # type: ignore[arg-type]


# --- editing ------------------------------------------------------------------


def test_an_edit_rewrites_the_manifest_and_the_hash(imported: str, settings: Settings) -> None:
    """The manifest is inside the content hash, so a rename moves it.

    That is the property the whole caching story rests on: a Dataset that could
    be relabelled without its hash changing is one where a cached Run could be
    served for an experiment that is not the same experiment.
    """
    before = find_package(imported, settings)

    edit(
        imported,
        settings,
        name="Renamed Mini",
        description="Now with a description.",
        license_name="CC-BY-4.0",
        license_url="https://example.invalid/licence",
        attribution="Somebody else",
    )

    after = find_package(imported, settings)
    assert after.manifest.name == "Renamed Mini"
    assert after.manifest.description == "Now with a description."
    assert after.manifest.license_name == "CC-BY-4.0"
    assert after.manifest.attribution == "Somebody else"
    assert after.manifest.content_hash != before.manifest.content_hash

    # And it survives a reload: the hash written is the hash the loader
    # recomputes, or every later read would reject the dataset as tampered with.
    assert find_package(imported, settings).manifest.content_hash == after.manifest.content_hash


def test_an_edit_does_not_touch_the_samples(imported: str, settings: Settings) -> None:
    """Ground Truth is what a Run measured. Nothing here may move it."""
    before = find_package(imported, settings).samples
    edit(imported, settings, name="Renamed Mini")
    assert find_package(imported, settings).samples == before


def test_the_version_is_left_alone(imported: str, settings: Settings) -> None:
    """The index keys on (slug, version); a bump would list the import twice."""
    before = find_package(imported, settings).manifest.version
    edit(imported, settings, name="Renamed Mini")
    assert find_package(imported, settings).manifest.version == before


def test_a_failed_edit_leaves_a_loadable_dataset(imported: str, settings: Settings) -> None:
    """A rejected rewrite must not leave the gallery reporting a broken dataset.

    Exercised through a real rejection rather than a patched failure: the
    manifest is rebuilt with ``model_copy``, which does not re-validate, so a
    name past the schema's 256-character limit writes cleanly and then fails on
    the read-back. The API layer rejects that length before it gets here, which
    is exactly why this asserts the layer *underneath* it still recovers.
    """
    package = find_package(imported, settings)
    before = (package.directory / MANIFEST_FILENAME).read_text(encoding="utf-8")

    with pytest.raises(DatasetInvalidError):
        edit(imported, settings, name="x" * 300)

    assert (package.directory / MANIFEST_FILENAME).read_text(encoding="utf-8") == before
    # Not merely byte-identical — still loadable, which is the property that matters.
    assert find_package(imported, settings).manifest.name == "Incoming Mini"


def test_a_builtin_is_refused(tmp_path: Path, settings: Settings) -> None:
    _write_builtin(settings, "builtin-mini")
    with pytest.raises(DatasetNotEditableError):
        edit("builtin-mini", settings, name="Renamed")


# --- deleting -----------------------------------------------------------------


def test_delete_removes_the_directory(imported: str, settings: Settings) -> None:
    directory = find_package(imported, settings).directory
    assert directory.is_dir()

    removed = maintenance.delete_dataset(imported, settings)

    assert removed == directory.resolve()
    assert not directory.exists()
    # The root above it is untouched — this removes one dataset, not the shelf.
    assert settings.datasets_dir.is_dir()


def test_delete_refuses_a_builtin(settings: Settings) -> None:
    _write_builtin(settings, "builtin-mini")
    with pytest.raises(DatasetNotEditableError):
        maintenance.delete_dataset("builtin-mini", settings)
    assert (settings.datasets_dir / "builtin-mini").is_dir()


@pytest.mark.parametrize("slug", ["../escape", "..", "not-here"])
def test_delete_refuses_anything_it_cannot_resolve_to_a_dataset(
    slug: str, settings: Settings
) -> None:
    """The slug arrives from a URL and is joined to the datasets root.

    A traversal attempt has to fail at the slug check rather than at a path
    comparison further in, so this asserts the outcome for a malformed slug and
    for one that is well formed but absent alike.
    """
    settings.datasets_dir.mkdir(parents=True, exist_ok=True)
    with pytest.raises(DatasetNotFoundError):
        maintenance.delete_dataset(slug, settings)


def _write_builtin(settings: Settings, slug: str) -> None:
    """A minimal built-in package: enough to load, flagged `builtin: true`."""
    from app.datasets.schema import DatasetManifest, SampleRecord, compute_content_hash, sha256_file
    from tests.test_dataset_registry import write_png

    directory = settings.datasets_dir / slug
    (directory / IMAGES_DIRNAME).mkdir(parents=True)
    image = directory / IMAGES_DIRNAME / "one.png"
    write_png(image, 40)

    record = SampleRecord(
        sample_id="one",
        task_type="ocr_text",
        prompt="Transcribe the text.",
        images=[f"{IMAGES_DIRNAME}/one.png"],
        image_sha256=[sha256_file(image)],
        ground_truth="VALUE",
    )
    manifest = DatasetManifest(
        slug=slug,
        version="1.0.0",
        name="Builtin Mini",
        task_types=["ocr_text"],
        sample_count=1,
        builtin=True,
        thumbnail=f"{IMAGES_DIRNAME}/one.png",
    )
    manifest.content_hash = compute_content_hash(manifest, [record])

    (directory / "samples.jsonl").write_text(
        json.dumps(record.model_dump(mode="json")) + "\n", encoding="utf-8"
    )
    (directory / MANIFEST_FILENAME).write_text(
        yaml.safe_dump(manifest.model_dump(mode="json"), sort_keys=True), encoding="utf-8"
    )
