"""Exact counting, with an off-by-one diagnostic.

The metric for ``counting``. There is no tolerance: a Model that answers seven
when there are six has miscounted, and a metric that forgave it would be
measuring something other than counting.

The off-by-one flag in the detail is the interesting part. Miscounting by exactly
one is the characteristic failure of a Model that found the objects and lost
track at the edge of the image or double-counted an overlap, and it is a
different finding from a Model that answered three when the answer was eleven.
Both score zero — the Report can tell them apart.
"""

from __future__ import annotations

from typing import ClassVar

from app.core.glossary import TaskType
from app.scoring.base import Scorer, ScoreResult, ScoringInput
from app.scoring.extract import extract_integer


class NumericExactScorer(Scorer):
    """Integer equality, plus a diagnostic for how far off a wrong count was."""

    name: ClassVar[str] = "numeric_exact"
    version: ClassVar[int] = 1
    task_types: ClassVar[tuple[TaskType, ...]] = (TaskType.COUNTING,)
    pass_threshold: ClassVar[float] = 1.0

    def _score(self, item: ScoringInput) -> ScoreResult:
        expected = int(item.ground_truth)
        predicted = extract_integer(item.raw_output)

        if predicted is None:
            return self.result(
                0.0,
                detail={"reason": "no whole number in output", "expected": expected},
            )

        error = predicted - expected
        return self.result(
            1.0 if error == 0 else 0.0,
            parsed=predicted,
            detail={
                "expected": expected,
                "error": error,
                "absolute_error": abs(error),
                "off_by_one": abs(error) == 1,
            },
        )
