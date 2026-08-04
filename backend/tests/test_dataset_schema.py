"""Ground Truth validation and content hashing.

The Sample schema is the gate that keeps unscoreable Ground Truth out of a Run,
so every Task Type is exercised in both directions here — what it accepts and
what it must reject.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.glossary import TaskType
from app.datasets.schema import (
    DatasetManifest,
    SampleRecord,
    compute_content_hash,
)


def make_sample(**overrides: object) -> SampleRecord:
    payload: dict[str, object] = {
        "sample_id": "s-1",
        "task_type": TaskType.OCR_TEXT,
        "prompt": "Transcribe the text.",
        "images": ["images/s-1.png"],
        "ground_truth": "AB-1234-C",
    }
    payload.update(overrides)
    return SampleRecord.model_validate(payload)


def make_manifest(**overrides: object) -> DatasetManifest:
    payload: dict[str, object] = {
        "slug": "demo-mini",
        "version": "1.0.0",
        "name": "Demo Mini",
        "task_types": [TaskType.OCR_TEXT],
        "sample_count": 1,
    }
    payload.update(overrides)
    return DatasetManifest.model_validate(payload)


# --- ground truth ------------------------------------------------------------


@pytest.mark.parametrize(
    ("task_type", "ground_truth", "extra"),
    [
        (TaskType.OCR_TEXT, "PLATFORM 4B", {}),
        (TaskType.COUNTING, 0, {}),
        (TaskType.COUNTING, 7, {}),
        (TaskType.CHART_QA, 42, {}),
        (TaskType.CHART_QA, "Foxtrot", {}),
        (TaskType.DOC_VQA, ["12 March", "March 12"], {}),
        (TaskType.VQA_MCQ, "B", {"choices": ["A", "B", "C"]}),
        (TaskType.JSON_EXTRACT, {"total": "12.00"}, {}),
        (TaskType.GROUNDING_BBOX, [0.1, 0.1, 0.6, 0.8], {}),
    ],
)
def test_valid_ground_truth_is_accepted(
    task_type: TaskType, ground_truth: object, extra: dict[str, object]
) -> None:
    sample = make_sample(task_type=task_type, ground_truth=ground_truth, **extra)
    assert sample.ground_truth == ground_truth


@pytest.mark.parametrize(
    ("task_type", "ground_truth", "extra"),
    [
        # "three" cannot be compared numerically, which is the entire point of the
        # counting Scorer.
        (TaskType.COUNTING, "three", {}),
        (TaskType.COUNTING, -1, {}),
        # True is an int in Python and would otherwise sail through as the count 1.
        (TaskType.COUNTING, True, {}),
        (TaskType.OCR_TEXT, "   ", {}),
        (TaskType.OCR_TEXT, 42, {}),
        (TaskType.DOC_VQA, [], {}),
        (TaskType.JSON_EXTRACT, {}, {}),
        (TaskType.JSON_EXTRACT, "not an object", {}),
        # A choice the Model cannot pick means the Sample can never be answered.
        (TaskType.VQA_MCQ, "D", {"choices": ["A", "B", "C"]}),
        (TaskType.VQA_MCQ, "A", {}),
        (TaskType.GROUNDING_BBOX, [0.1, 0.1, 0.6], {}),
        (TaskType.GROUNDING_BBOX, [10, 10, 60, 80], {}),
        # Zero-width box: nothing can overlap it, so IoU is always 0.
        (TaskType.GROUNDING_BBOX, [0.5, 0.1, 0.5, 0.8], {}),
    ],
)
def test_unscoreable_ground_truth_is_rejected(
    task_type: TaskType, ground_truth: object, extra: dict[str, object]
) -> None:
    with pytest.raises(ValidationError):
        make_sample(task_type=task_type, ground_truth=ground_truth, **extra)


# --- image paths -------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "../../../etc/passwd",
        "/etc/passwd",
        "C:/Windows/System32/config/SAM",
        "images/../../secrets.png",
        "images//nested.png",
        "",
    ],
)
def test_image_paths_that_escape_the_dataset_are_rejected(path: str) -> None:
    """Sample paths are joined onto a directory and served over HTTP.

    Every one of these would be a file-disclosure bug if it reached the join, so
    the schema refuses them before anything downstream has to be careful.
    """
    with pytest.raises(ValidationError):
        make_sample(images=[path])


def test_backslashes_are_normalised() -> None:
    """A dataset authored on Windows must load on Linux and vice versa."""
    assert make_sample(images=["images\\s-1.png"]).images == ["images/s-1.png"]


def test_image_hashes_must_align_with_images() -> None:
    with pytest.raises(ValidationError):
        make_sample(images=["images/a.png", "images/b.png"], image_sha256=["abc"])


# --- content hash ------------------------------------------------------------


def test_hash_changes_when_ground_truth_changes() -> None:
    """The whole point of the hash: an edited answer key invalidates cached Runs."""
    manifest = make_manifest()
    before = compute_content_hash(manifest, [make_sample()])
    after = compute_content_hash(manifest, [make_sample(ground_truth="AB-1234-X")])
    assert before != after


def test_hash_changes_when_sample_order_changes() -> None:
    """Order is part of identity: the first Sample is the discarded warm-up."""
    manifest = make_manifest(sample_count=2)
    first, second = make_sample(sample_id="a"), make_sample(sample_id="b")
    assert compute_content_hash(manifest, [first, second]) != compute_content_hash(
        manifest, [second, first]
    )


def test_hash_ignores_presentation_only_fields() -> None:
    """A different thumbnail is not a different Dataset."""
    samples = [make_sample()]
    assert compute_content_hash(make_manifest(thumbnail="images/a.png"), samples) == (
        compute_content_hash(make_manifest(thumbnail="images/b.png"), samples)
    )


def test_hash_is_stable_across_calls() -> None:
    samples = [make_sample()]
    assert compute_content_hash(make_manifest(), samples) == compute_content_hash(
        make_manifest(), samples
    )


def test_manifest_rejects_a_slug_that_could_traverse() -> None:
    with pytest.raises(ValidationError):
        make_manifest(slug="../escape")
