"""Reading Datasets off a real filesystem, and refusing tampered ones.

These tests write actual directories to ``tmp_path`` rather than mocking the
reader. The whole job of this layer is detecting that what is on disk is not what
the manifest says, and a mocked filesystem cannot be tampered with.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.errors import DatasetInvalidError, DatasetNotFoundError
from app.core.glossary import TaskType
from app.datasets.builtin.writer import write_manifest, write_samples
from app.datasets.registry import discover, find_package, is_valid_slug, read_package
from app.datasets.schema import (
    IMAGES_DIRNAME,
    MANIFEST_FILENAME,
    SAMPLES_FILENAME,
    DatasetManifest,
    SampleRecord,
    compute_content_hash,
    sha256_file,
)


def write_png(path: Path, shade: int) -> None:
    """A real 4x4 PNG, distinct per shade.

    Real images rather than placeholder bytes: the registry hashes what it finds,
    and a test whose fixtures are not images would not notice if it started
    decoding them.
    """
    from PIL import Image

    Image.new("RGB", (4, 4), (shade, shade, shade)).save(path, format="PNG")


def build_dataset(root: Path, slug: str = "demo-mini", *, samples: int = 3) -> Path:
    """Write a small but genuinely valid Dataset directory."""
    directory = root / slug
    (directory / IMAGES_DIRNAME).mkdir(parents=True)

    records: list[SampleRecord] = []
    for index in range(samples):
        relative = f"{IMAGES_DIRNAME}/s-{index}.png"
        write_png(directory / relative, 10 + index * 30)
        records.append(
            SampleRecord(
                sample_id=f"s-{index}",
                task_type=TaskType.OCR_TEXT,
                prompt="Transcribe the text.",
                images=[relative],
                image_sha256=[sha256_file(directory / relative)],
                ground_truth=f"CODE-{index}",
            )
        )

    manifest = DatasetManifest(
        slug=slug,
        version="1.0.0",
        name="Demo Mini",
        task_types=[TaskType.OCR_TEXT],
        sample_count=len(records),
        thumbnail=records[0].images[0],
    )
    manifest.content_hash = compute_content_hash(manifest, records)

    write_samples(directory / SAMPLES_FILENAME, records)
    write_manifest(directory / MANIFEST_FILENAME, manifest)
    return directory


def test_a_valid_dataset_round_trips(tmp_path: Path) -> None:
    package = read_package(build_dataset(tmp_path))
    assert package.slug == "demo-mini"
    assert len(package.samples) == 3
    assert package.samples[0].ground_truth == "CODE-0"


def test_edited_ground_truth_is_detected(tmp_path: Path) -> None:
    """The failure this whole layer exists to catch.

    An answer key edited in place would otherwise make new Runs incomparable to
    cached ones while everything appeared fine.
    """
    directory = build_dataset(tmp_path)
    path = directory / SAMPLES_FILENAME
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[1]["ground_truth"] = "CODE-TAMPERED"
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n", encoding="utf-8"
    )

    with pytest.raises(DatasetInvalidError, match="modified since it was written"):
        read_package(directory)


def test_a_replaced_image_is_detected(tmp_path: Path) -> None:
    directory = build_dataset(tmp_path)
    write_png(directory / IMAGES_DIRNAME / "s-0.png", 200)

    with pytest.raises(DatasetInvalidError, match="does not match its recorded hash"):
        read_package(directory)


def test_a_missing_image_is_detected(tmp_path: Path) -> None:
    directory = build_dataset(tmp_path)
    (directory / IMAGES_DIRNAME / "s-1.png").unlink()

    with pytest.raises(DatasetInvalidError, match="is missing"):
        read_package(directory)


def test_sample_count_must_match_the_file(tmp_path: Path) -> None:
    directory = build_dataset(tmp_path)
    with (directory / SAMPLES_FILENAME).open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "sample_id": "s-extra",
                    "task_type": "ocr_text",
                    "prompt": "Transcribe the text.",
                    "images": ["images/s-0.png"],
                    "image_sha256": [],
                    "ground_truth": "EXTRA",
                    "choices": None,
                    "tags": [],
                    "difficulty": "",
                }
            )
            + "\n"
        )

    with pytest.raises(DatasetInvalidError, match="declares 3 samples"):
        read_package(directory)


def test_slug_must_match_the_directory(tmp_path: Path) -> None:
    directory = build_dataset(tmp_path)
    renamed = directory.parent / "renamed-mini"
    directory.rename(renamed)

    with pytest.raises(DatasetInvalidError, match="does not match its directory"):
        read_package(renamed)


def test_a_bad_line_names_its_line_number(tmp_path: Path) -> None:
    directory = build_dataset(tmp_path)
    path = directory / SAMPLES_FILENAME
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[1] = "{not json"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(DatasetInvalidError, match="line 2"):
        read_package(directory)


def test_discovery_reports_bad_datasets_without_hiding_good_ones(tmp_path: Path) -> None:
    """One broken Dataset must not make the others disappear from the gallery."""
    build_dataset(tmp_path, "good-mini")
    broken = tmp_path / "broken-mini"
    broken.mkdir()
    (broken / MANIFEST_FILENAME).write_text("slug: broken-mini\n", encoding="utf-8")

    result = discover(tmp_path)

    assert [p.slug for p in result.packages] == ["good-mini"]
    assert "broken-mini" in result.rejected


def test_image_path_cannot_escape_the_dataset(tmp_path: Path) -> None:
    package = read_package(build_dataset(tmp_path))
    with pytest.raises(DatasetInvalidError, match="outside dataset"):
        package.image_path("../../../etc/passwd")


@pytest.mark.parametrize(
    "slug", ["../escape", "..", "a/b", "C:/windows", "Upper", "", ".hidden", "with space"]
)
def test_invalid_slugs_are_refused(slug: str) -> None:
    assert not is_valid_slug(slug)


def test_find_package_refuses_a_traversing_slug(tmp_path: Path) -> None:
    settings = Settings(datasets_dir=tmp_path)
    with pytest.raises(DatasetNotFoundError):
        find_package("../../../etc", settings=settings)
