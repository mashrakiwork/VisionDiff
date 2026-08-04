"""Importing a user-supplied directory.

The contract is that :func:`inspect` writes nothing and reports *every* bad row,
and that a failed import leaves no trace. Both are asserted against the real
filesystem.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.errors import DatasetInvalidError
from app.datasets import importer
from app.datasets.registry import read_package
from app.datasets.schema import IMAGES_DIRNAME
from tests.test_dataset_registry import write_png


def make_source(root: Path, rows: list[dict[str, object]], *, images: list[str]) -> Path:
    source = root / "incoming"
    (source / IMAGES_DIRNAME).mkdir(parents=True)
    for index, name in enumerate(images):
        write_png(source / IMAGES_DIRNAME / name, 40 + index * 20)
    (source / "ground_truth.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    return source


def good_rows(count: int = 3) -> list[dict[str, object]]:
    return [
        {
            "id": f"row-{index}",
            "task_type": "ocr_text",
            "prompt": "Transcribe the text.",
            "image": f"images/pic-{index}.png",
            "ground_truth": f"VALUE-{index}",
        }
        for index in range(count)
    ]


def test_common_field_spellings_are_accepted(tmp_path: Path) -> None:
    """``id``/``image``/``answer`` are what people actually write."""
    rows = good_rows()
    rows[0] = {**rows[0]}
    rows[0].pop("ground_truth")
    rows[0]["answer"] = "VALUE-0"

    source = make_source(tmp_path, rows, images=["pic-0.png", "pic-1.png", "pic-2.png"])
    report = importer.inspect(source, "incoming-mini", Settings(datasets_dir=tmp_path / "datasets"))

    assert report.ok
    assert report.valid_samples == 3
    assert report.task_types == ["ocr_text"]


def test_every_bad_row_is_reported_at_once(tmp_path: Path) -> None:
    """One round trip must tell the user everything they have to fix."""
    rows: list[dict[str, object]] = [
        *good_rows(1),
        {"id": "bad-json-placeholder"},  # replaced below with malformed text
        {
            "id": "row-9",
            "task_type": "counting",
            "prompt": "How many?",
            "image": "images/pic-1.png",
            "ground_truth": "three",  # not numeric
        },
        {
            "id": "row-10",
            "task_type": "ocr_text",
            "prompt": "Transcribe.",
            "image": "images/missing.png",  # not on disk
            "ground_truth": "X",
        },
        {**good_rows(1)[0], "id": "row-0"},  # duplicate id
    ]
    source = make_source(tmp_path, rows, images=["pic-0.png", "pic-1.png"])

    lines = (source / "ground_truth.jsonl").read_text(encoding="utf-8").splitlines()
    lines[1] = "{ this is not json"
    (source / "ground_truth.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    report = importer.inspect(source, "incoming-mini", Settings(datasets_dir=tmp_path / "datasets"))

    assert not report.ok
    assert report.error_count == 4
    assert [error.line for error in report.errors] == [2, 3, 4, 5]
    assert "not valid JSON" in report.errors[0].message
    assert "non-negative integer" in report.errors[1].message
    assert "image not found" in report.errors[2].message
    assert "duplicate" in report.errors[3].message


def test_inspect_writes_nothing(tmp_path: Path) -> None:
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    source = make_source(tmp_path, good_rows(), images=["pic-0.png", "pic-1.png", "pic-2.png"])

    importer.inspect(source, "incoming-mini", Settings(datasets_dir=datasets))

    assert list(datasets.iterdir()) == []


def test_import_copies_images_and_loads_like_any_dataset(tmp_path: Path) -> None:
    """A Dataset that pointed at a folder elsewhere would change under our feet."""
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    settings = Settings(datasets_dir=datasets)
    source = make_source(tmp_path, good_rows(), images=["pic-0.png", "pic-1.png", "pic-2.png"])

    importer.import_dataset(source, "incoming-mini", name="Incoming", settings=settings)

    package = read_package(datasets / "incoming-mini")
    assert package.manifest.sample_count == 3
    assert package.manifest.builtin is False
    assert all(record.image_sha256 for record in package.samples)

    # Deleting the source must not affect the imported copy.
    import shutil

    shutil.rmtree(source)
    read_package(datasets / "incoming-mini")


def test_a_failed_import_leaves_nothing_behind(tmp_path: Path) -> None:
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    rows = good_rows()
    rows[1]["ground_truth"] = ""  # empty ocr_text answer
    source = make_source(tmp_path, rows, images=["pic-0.png", "pic-1.png", "pic-2.png"])

    with pytest.raises(DatasetInvalidError):
        importer.import_dataset(source, "incoming-mini", settings=Settings(datasets_dir=datasets))

    assert list(datasets.iterdir()) == []


def test_an_existing_dataset_is_never_overwritten(tmp_path: Path) -> None:
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    settings = Settings(datasets_dir=datasets)
    source = make_source(tmp_path, good_rows(), images=["pic-0.png", "pic-1.png", "pic-2.png"])
    importer.import_dataset(source, "incoming-mini", settings=settings)

    with pytest.raises(DatasetInvalidError, match="already exists"):
        importer.import_dataset(source, "incoming-mini", settings=settings)


def test_images_outside_the_source_directory_are_refused(tmp_path: Path) -> None:
    """A relative path that escapes would pull an arbitrary file into the copy."""
    outside = tmp_path / "outside.png"
    write_png(outside, 90)
    rows = good_rows(1)
    rows[0]["image"] = "images/../../outside.png"
    source = make_source(tmp_path, rows, images=["pic-0.png"])

    report = importer.inspect(source, "incoming-mini", Settings(datasets_dir=tmp_path / "datasets"))
    assert not report.ok


def test_a_small_dataset_warns_about_confidence_intervals(tmp_path: Path) -> None:
    source = make_source(tmp_path, good_rows(), images=["pic-0.png", "pic-1.png", "pic-2.png"])
    report = importer.inspect(source, "incoming-mini", Settings(datasets_dir=tmp_path / "datasets"))

    assert report.ok
    assert any("NO CHANGE" in warning for warning in report.warnings)
