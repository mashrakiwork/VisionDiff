"""Field-level F1 for structured extraction.

The metric for ``json_extract``. Pulling five fields off an invoice is five
questions in a trench coat, and a single right-or-wrong answer would throw away
which of the five a Model got. So each field is scored, and the Score is the F1
over them: recall punishes fields the Model missed, precision punishes fields it
invented.

Values are compared leniently in *representation* and strictly in *content*.
``"1,234.50"`` and ``"1234.50"`` are the same total written two ways, so numeric
values are compared as numbers; everything else is compared as normalised text.
A Model that returned the wrong total is wrong however it formatted it.

A reply with no parseable JSON scores zero and is flagged. That is a different
failure from getting the fields wrong — it usually means the Model ignored the
output format instruction — and it is the first thing to look at when a Score
collapses.
"""

from __future__ import annotations

from typing import Any, ClassVar

from app.core.glossary import TaskType
from app.scoring.base import Scorer, ScoreResult, ScoringInput
from app.scoring.extract import extract_json_object
from app.scoring.text import normalize_text


class JsonFieldF1Scorer(Scorer):
    """Per-field precision, recall and F1 against a Ground Truth object."""

    name: ClassVar[str] = "json_field_f1"
    version: ClassVar[int] = 1
    task_types: ClassVar[tuple[TaskType, ...]] = (TaskType.JSON_EXTRACT,)
    #: Every field correct. A four-of-five extraction still needs a human to find
    #: and fix the fifth, so it is not a usable record and should not read as a
    #: pass in the Regression Matrix. The partial credit is not lost — it is the
    #: continuous Score, which is what the Verdict's confidence interval uses.
    pass_threshold: ClassVar[float] = 1.0

    def _score(self, item: ScoringInput) -> ScoreResult:
        expected = item.ground_truth if isinstance(item.ground_truth, dict) else {}
        predicted = extract_json_object(item.raw_output)

        if predicted is None:
            return self.result(
                0.0,
                detail={
                    "reason": "no JSON object in output",
                    "parse_failed": True,
                    "expected_fields": sorted(expected),
                },
            )

        fields: dict[str, dict[str, Any]] = {}
        hits = 0
        for key, expected_value in expected.items():
            actual_value = predicted.get(key)
            matched = key in predicted and _values_match(actual_value, expected_value)
            hits += matched
            fields[key] = {
                "expected": expected_value,
                "got": actual_value,
                "hit": matched,
            }

        extra = sorted(set(predicted) - set(expected))
        precision = hits / len(predicted) if predicted else 0.0
        recall = hits / len(expected) if expected else 0.0
        score = 2 * precision * recall / (precision + recall) if hits else 0.0

        return self.result(
            score,
            parsed=predicted,
            detail={
                "parse_failed": False,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "fields": fields,
                "missing_fields": sorted(key for key in expected if key not in predicted),
                "extra_fields": extra,
            },
        )


def _values_match(actual: Any, expected: Any) -> bool:
    """Compare one field. Numbers numerically, everything else as normalised text."""
    if actual is None:
        return expected is None

    actual_number, expected_number = _as_number(actual), _as_number(expected)
    if actual_number is not None and expected_number is not None:
        return actual_number == expected_number

    return normalize_text(str(actual)) == normalize_text(str(expected))


def _as_number(value: Any) -> float | None:
    """A field value as a number, if it reads as one.

    ``bool`` is refused: it is an ``int`` in Python, and treating ``True`` as
    ``1`` would let a Model match a quantity of one with a boolean.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip().replace(",", "").replace(" ", ""))
        except ValueError:
            return None
    return None
