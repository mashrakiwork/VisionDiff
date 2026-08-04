"""The generated Datasets.

Two things are worth testing here and nothing else is: that a Sample's Ground
Truth is answerable from its own image, and that generation is deterministic. A
Dataset that changes between runs would silently invalidate every cached Run, and
a Sample whose answer is not on the page scores every Model wrong.

Generation is slow enough (hundreds of PNGs) that these use short specs derived
from the real ones rather than generating the shipped Datasets in full.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from app.core.glossary import TaskType
from app.datasets.builtin import SPECS, canvas
from app.datasets.builtin.spec import DatasetSpec
from app.datasets.builtin.writer import generator_signature, write_dataset
from app.datasets.registry import read_package
from app.datasets.schema import sha256_file


def shortened(spec: DatasetSpec, count: int = 6) -> DatasetSpec:
    return dataclasses.replace(spec, sample_count=count)


@pytest.mark.parametrize("spec", SPECS, ids=[s.slug for s in SPECS])
def test_generated_datasets_load_through_the_ordinary_reader(
    spec: DatasetSpec, tmp_path: Path
) -> None:
    """Everything the registry checks — hashes, images, counts — must hold."""
    result = write_dataset(shortened(spec), tmp_path)
    package = read_package(result.directory)

    assert package.manifest.sample_count == 6
    assert package.manifest.builtin is True
    assert package.manifest.license_name == "MIT"
    assert all(sample.task_type == spec.task_type for sample in package.samples)


@pytest.mark.parametrize("spec", SPECS, ids=[s.slug for s in SPECS])
def test_generation_is_deterministic(spec: DatasetSpec, tmp_path: Path) -> None:
    """Same seed, same bytes.

    This is what lets two people compare their results at all: a Run's Fingerprint
    includes the Dataset's content hash, so a generator that drifted would make
    every cross-machine comparison meaningless.
    """
    short = shortened(spec, 4)
    first = write_dataset(short, tmp_path / "a")
    second = write_dataset(short, tmp_path / "b")

    assert first.content_hash == second.content_hash

    for sample in read_package(first.directory).samples:
        left = first.directory / sample.images[0]
        right = second.directory / sample.images[0]
        assert sha256_file(left) == sha256_file(right), sample.sample_id


@pytest.mark.parametrize("spec", SPECS, ids=[s.slug for s in SPECS])
def test_regeneration_is_skipped_when_nothing_changed(spec: DatasetSpec, tmp_path: Path) -> None:
    short = shortened(spec, 3)
    write_dataset(short, tmp_path)
    again = write_dataset(short, tmp_path)

    assert again.skipped is True


@pytest.mark.parametrize("spec", SPECS, ids=[s.slug for s in SPECS])
def test_a_changed_seed_forces_regeneration(spec: DatasetSpec, tmp_path: Path) -> None:
    write_dataset(shortened(spec, 3), tmp_path)
    changed = dataclasses.replace(shortened(spec, 3), seed=spec.seed + 1)

    assert write_dataset(changed, tmp_path).skipped is False
    assert generator_signature(changed) != generator_signature(shortened(spec, 3))


def test_counting_ground_truth_matches_what_was_drawn(tmp_path: Path) -> None:
    """Count the target-coloured pixels back out of the image.

    An independent check rather than a restatement of the generator: it counts
    connected blobs of the target colour, which is what a human would do, and it
    would catch a scene where two shapes were drawn overlapping.
    """
    from PIL import Image

    from app.datasets.builtin import count_mini

    result = write_dataset(shortened(count_mini.SPEC, 9), tmp_path)
    package = read_package(result.directory)

    for sample in package.samples:
        colour_name = next(tag for tag in sample.tags if tag in canvas.COUNT_COLORS)
        shape_name = next(tag for tag in sample.tags if tag not in canvas.COUNT_COLORS)
        target = canvas.COUNT_COLORS[colour_name]

        image = Image.open(result.directory / sample.images[0]).convert("RGB")
        blobs = _count_blobs(image, target)

        # Blobs of the target colour include same-colour distractors of another
        # shape, so this is an upper bound on the answer — but it must never be
        # *below* it, which is what an overlap bug would produce.
        assert blobs >= int(sample.ground_truth), f"{sample.sample_id} ({shape_name})"


def _count_blobs(image: object, colour: tuple[int, int, int], tolerance: int = 12) -> int:
    """Flood-fill count of connected regions matching ``colour``."""
    from PIL import Image

    assert isinstance(image, Image.Image)
    width, height = image.size
    pixels = image.load()
    assert pixels is not None

    def matches(x: int, y: int) -> bool:
        r, g, b = pixels[x, y][:3]
        return (
            abs(r - colour[0]) <= tolerance
            and abs(g - colour[1]) <= tolerance
            and abs(b - colour[2]) <= tolerance
        )

    seen: set[tuple[int, int]] = set()
    blobs = 0
    # Sampled on a coarse grid: shapes are 20+ pixels across, so a 4-pixel stride
    # cannot miss one, and a full scan of 120 images would dominate the suite.
    for y in range(0, height, 4):
        for x in range(0, width, 4):
            if (x, y) in seen or not matches(x, y):
                continue
            blobs += 1
            stack = [(x, y)]
            while stack:
                cx, cy = stack.pop()
                if (cx, cy) in seen or not (0 <= cx < width and 0 <= cy < height):
                    continue
                if not matches(cx, cy):
                    continue
                seen.add((cx, cy))
                stack.extend(((cx + 4, cy), (cx - 4, cy), (cx, cy + 4), (cx, cy - 4)))
    return blobs


def test_no_sample_asks_for_a_character_the_font_cannot_draw(tmp_path: Path) -> None:
    """The bug this guard exists for.

    A price tag rendered with a euro sign produced an image showing an empty box
    and Ground Truth containing '€' — a Sample no Model could ever answer.
    """
    from app.datasets.builtin import ocr_mini

    result = write_dataset(shortened(ocr_mini.SPEC, 12), tmp_path)
    for sample in read_package(result.directory).samples:
        assert str(sample.ground_truth).isascii(), sample.ground_truth


def test_drawing_non_ascii_is_refused() -> None:
    from PIL import Image, ImageDraw

    draw = ImageDraw.Draw(Image.new("RGB", (40, 20)))
    with pytest.raises(ValueError, match="outside ASCII"):
        canvas.draw_text(draw, (0, 0), "€10", 12, (0, 0, 0))


def test_every_spec_declares_a_single_known_task_type() -> None:
    for spec in SPECS:
        assert spec.task_type in set(TaskType)
    assert len({spec.slug for spec in SPECS}) == len(SPECS)
