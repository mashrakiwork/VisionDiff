"""Multiple choice, scored on which option was selected.

The metric for ``vqa_mcq``. The interesting work is not the comparison — that is
string equality against the Ground Truth option — but deciding which option the
Model chose, which is :func:`app.scoring.extract.extract_choice`'s job.

A reply that resolves to no option scores zero and is recorded as unresolved
rather than as a wrong answer. The two are different: one Model picked the wrong
car, the other did not answer the question, and a Report that showed them
identically would hide a broken prompt template.
"""

from __future__ import annotations

from typing import ClassVar

from app.core.glossary import TaskType
from app.scoring.base import Scorer, ScoreResult, ScoringInput
from app.scoring.extract import extract_choice
from app.scoring.text import normalize_text


class ChoiceAccuracyScorer(Scorer):
    """1.0 when the resolved option matches the Ground Truth option."""

    name: ClassVar[str] = "choice_accuracy"
    version: ClassVar[int] = 1
    task_types: ClassVar[tuple[TaskType, ...]] = (TaskType.VQA_MCQ,)
    pass_threshold: ClassVar[float] = 1.0

    def _score(self, item: ScoringInput) -> ScoreResult:
        choices = item.choices or []
        expected = str(item.ground_truth)

        if not choices:
            # The Sample schema refuses a vqa_mcq Sample without choices, so this
            # is only reachable when a Scorer is called directly. Failing loudly
            # in the detail beats scoring against an empty option set.
            return self.result(0.0, detail={"reason": "sample carries no choices"})

        selected = extract_choice(item.raw_output, choices)
        if selected is None:
            return self.result(
                0.0,
                detail={"reason": "no option could be resolved", "expected": expected},
            )

        matched = normalize_text(selected) == normalize_text(expected)
        return self.result(
            1.0 if matched else 0.0,
            parsed=selected,
            detail={
                "expected": expected,
                "selected_index": choices.index(selected),
                "option_count": len(choices),
            },
        )
