"""The Scorer registry is total, versioned, and pinned.

A Scorer that changes behaviour without a version bump is the worst kind of bug
this project can have: two Runs claim the same Fingerprint, the cache serves one
for the other, and the Comparison is silently wrong. The manifest below is
therefore written out in full. Changing a metric fails this test, and the fix is
to bump the Scorer's version and update the pin — deliberately, in the same
commit.
"""

from __future__ import annotations

import pytest

from app.core.glossary import SCORER_REGISTRY_VERSION, TaskType
from app.scoring import SCORERS, get_scorer, registry_manifest, registry_version

#: Task Type to (scorer name, scorer version). See the module docstring before
#: editing this.
EXPECTED_MANIFEST: dict[str, tuple[str, int]] = {
    "caption": ("caption_ngram_f1", 1),
    "chart_qa": ("relaxed_accuracy", 1),
    "counting": ("numeric_exact", 1),
    "doc_vqa": ("anls", 1),
    "grounding_bbox": ("iou", 1),
    "json_extract": ("json_field_f1", 1),
    "ocr_text": ("normalized_exact_match", 1),
    "vqa_mcq": ("choice_accuracy", 1),
    "vqa_open": ("open_answer_f1", 1),
}


def test_manifest_is_pinned() -> None:
    assert registry_manifest() == EXPECTED_MANIFEST


@pytest.mark.parametrize("task_type", list(TaskType))
def test_every_task_type_has_a_scorer(task_type: TaskType) -> None:
    """A Task Type in the glossary with no metric would fail at the first Sample.

    The registry raises at import instead, so this is really a check that the
    guard is still wired up.
    """
    scorer = get_scorer(task_type)
    assert task_type in scorer.task_types


def test_no_task_type_has_two_scorers() -> None:
    claimed = [task for scorer in SCORERS for task in scorer.task_types]
    assert len(claimed) == len(set(claimed))


def test_scorer_names_are_unique() -> None:
    names = [scorer.name for scorer in SCORERS]
    assert len(names) == len(set(names))


def test_pass_thresholds_are_within_range() -> None:
    for scorer in SCORERS:
        assert 0.0 < scorer.pass_threshold <= 1.0, scorer.name


def test_registry_version_is_the_one_mixed_into_fingerprints() -> None:
    """The Fingerprint reads the glossary constant; nothing else may disagree."""
    assert registry_version() == SCORER_REGISTRY_VERSION
