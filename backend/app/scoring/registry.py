"""Which Scorer evaluates which Task Type.

One Scorer per Task Type, resolved here and nowhere else. The mapping is total:
every value of :class:`app.core.glossary.TaskType` has a Scorer, checked at import
so a Task Type added to the glossary without a metric fails immediately rather
than at the point some Run reaches its first Sample.

**Versioning.** Every Scorer carries a version, and
:data:`app.core.glossary.SCORER_REGISTRY_VERSION` is mixed into every Run
Fingerprint. Changing how a metric behaves without bumping both would leave two
Runs claiming the same Fingerprint while measuring different things — a cached
Comparison would then be quietly wrong, which is the exact failure the Fingerprint
exists to prevent. ``tests/test_scorer_registry.py`` pins the whole manifest, so
that mistake fails the build.
"""

from __future__ import annotations

from typing import Any

from app.core.glossary import SCORER_REGISTRY_VERSION, TaskType
from app.scoring.anls import AnlsScorer
from app.scoring.base import Scorer, ScoreResult, ScoringInput
from app.scoring.exact_match import NormalizedExactMatchScorer
from app.scoring.iou import IouScorer
from app.scoring.json_f1 import JsonFieldF1Scorer
from app.scoring.mcq import ChoiceAccuracyScorer
from app.scoring.numeric import NumericExactScorer
from app.scoring.open_ended import CaptionScorer, OpenAnswerScorer
from app.scoring.relaxed_acc import RelaxedAccuracyScorer

SCORERS: tuple[Scorer, ...] = (
    NormalizedExactMatchScorer(),
    AnlsScorer(),
    RelaxedAccuracyScorer(),
    NumericExactScorer(),
    ChoiceAccuracyScorer(),
    OpenAnswerScorer(),
    CaptionScorer(),
    JsonFieldF1Scorer(),
    IouScorer(),
)

_BY_TASK: dict[TaskType, Scorer] = {
    task_type: scorer for scorer in SCORERS for task_type in scorer.task_types
}

_MISSING = sorted(str(task) for task in TaskType if task not in _BY_TASK)
if _MISSING:  # pragma: no cover - a failed import is the test.
    raise RuntimeError(
        f"No Scorer is registered for task type(s): {', '.join(_MISSING)}. "
        "Every TaskType in the glossary needs a metric before a Run can score it."
    )


def get_scorer(task_type: TaskType) -> Scorer:
    """The Scorer bound to a Task Type. Never returns ``None``; see the module note."""
    return _BY_TASK[task_type]


def score_prediction(
    *,
    task_type: TaskType,
    raw_output: str,
    ground_truth: Any,
    choices: list[str] | None = None,
) -> ScoreResult:
    """Score one Prediction. The entry point the executor uses."""
    return get_scorer(task_type).score(
        ScoringInput(raw_output=raw_output, ground_truth=ground_truth, choices=choices)
    )


def registry_manifest() -> dict[str, tuple[str, int]]:
    """Task Type to ``(scorer name, scorer version)``.

    Pinned by a test and reported in a Comparison's provenance block, so a Report
    states exactly which metrics produced its numbers.
    """
    return {str(task): (scorer.name, scorer.version) for task, scorer in sorted(_BY_TASK.items())}


def registry_version() -> int:
    """The version mixed into Run Fingerprints."""
    return SCORER_REGISTRY_VERSION
