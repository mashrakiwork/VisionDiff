"""Relaxed accuracy — the ChartQA standard metric.

The metric for ``chart_qa``. Reading a value off a bar chart is estimation: when
the axis is unlabelled, the honest answer to "what is the value of March" is
"about forty". ChartQA's convention is to accept a numeric answer within 5% of
the truth, and that is what this implements, so the numbers here mean the same
thing as published ChartQA numbers.

The tolerance applies to numeric answers only. A question whose answer is a
category name — *"which category has the highest value"* — has no near-miss:
either the Model named the right bar or it named a different one. Those are
compared as text, exactly.

Zero is special-cased. Five percent of zero is zero, so a relative tolerance
would silently become exact match; that is the correct behaviour, and it is
written down rather than left to fall out of the arithmetic.
"""

from __future__ import annotations

from typing import ClassVar

from app.core.glossary import TaskType
from app.scoring.base import Scorer, ScoreResult, ScoringInput
from app.scoring.extract import clean_answer_text, extract_number
from app.scoring.text import normalize_text

#: ChartQA's tolerance: 5% of the reference value.
RELAXED_TOLERANCE = 0.05


class RelaxedAccuracyScorer(Scorer):
    """Numeric answers within 5%; text answers by normalised exact match."""

    name: ClassVar[str] = "relaxed_accuracy"
    version: ClassVar[int] = 1
    task_types: ClassVar[tuple[TaskType, ...]] = (TaskType.CHART_QA,)
    #: Binary by construction: the tolerance is inside the comparison, not in the
    #: threshold.
    pass_threshold: ClassVar[float] = 1.0

    def _score(self, item: ScoringInput) -> ScoreResult:
        expected = _as_number(item.ground_truth)
        return (
            self._score_numeric(item, expected) if expected is not None else self._score_text(item)
        )

    def _score_numeric(self, item: ScoringInput, expected: float) -> ScoreResult:
        predicted = extract_number(item.raw_output)
        if predicted is None:
            return self.result(
                0.0,
                detail={"reason": "no number in output", "expected": expected},
            )

        absolute_error = abs(predicted - expected)
        tolerance = abs(expected) * RELAXED_TOLERANCE
        within = absolute_error <= tolerance if expected else predicted == expected

        return self.result(
            1.0 if within else 0.0,
            parsed=predicted,
            detail={
                "comparison": "numeric",
                "expected": expected,
                "absolute_error": round(absolute_error, 6),
                "relative_error": (round(absolute_error / abs(expected), 6) if expected else None),
                "tolerance": round(tolerance, 6),
            },
        )

    def _score_text(self, item: ScoringInput) -> ScoreResult:
        prediction = clean_answer_text(item.raw_output)
        normalized_prediction = normalize_text(prediction)
        normalized_reference = normalize_text(str(item.ground_truth))

        return self.result(
            1.0 if normalized_prediction == normalized_reference else 0.0,
            parsed=prediction,
            detail={
                "comparison": "text",
                "normalized_prediction": normalized_prediction,
                "normalized_reference": normalized_reference,
            },
        )


def _as_number(ground_truth: object) -> float | None:
    """Ground Truth as a number, if it is one.

    A Dataset may record a numeric answer as a string — ``"40"`` from a
    hand-written import — and that is still a numeric question. ``bool`` is
    excluded explicitly because it is an ``int`` in Python and ``True`` is not a
    chart reading.
    """
    if isinstance(ground_truth, bool):
        return None
    if isinstance(ground_truth, int | float):
        return float(ground_truth)
    if isinstance(ground_truth, str):
        try:
            return float(ground_truth.strip().replace(",", ""))
        except ValueError:
            return None
    return None
