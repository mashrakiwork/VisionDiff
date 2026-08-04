"""Normalised exact match, with character error rate as the diagnostic.

The metric for ``ocr_text``. Transcription has exactly one right answer, so the
Score is binary — but "wrong by one character" and "wrong entirely" are both
zero, and the difference between them is most of what a Comparison is for. CER
rides along in the detail so the Report can show near-misses, and so a Model that
transcribed correctly but wrapped the result in a sentence is distinguishable
from one that could not read the image at all.
"""

from __future__ import annotations

from typing import ClassVar

from app.core.glossary import TaskType
from app.scoring.base import Scorer, ScoreResult, ScoringInput
from app.scoring.extract import clean_answer_text
from app.scoring.text import character_error_rate, normalize_text


class NormalizedExactMatchScorer(Scorer):
    """Exact match after :func:`app.scoring.text.normalize_text`."""

    name: ClassVar[str] = "normalized_exact_match"
    version: ClassVar[int] = 1
    task_types: ClassVar[tuple[TaskType, ...]] = (TaskType.OCR_TEXT,)
    #: Binary by construction; the threshold is stated for uniformity.
    pass_threshold: ClassVar[float] = 1.0

    def _score(self, item: ScoringInput) -> ScoreResult:
        prediction = clean_answer_text(item.raw_output)
        reference = str(item.ground_truth)

        normalized_prediction = normalize_text(prediction)
        normalized_reference = normalize_text(reference)
        matched = normalized_prediction == normalized_reference

        return self.result(
            1.0 if matched else 0.0,
            parsed=prediction,
            detail={
                "normalized_prediction": normalized_prediction,
                "normalized_reference": normalized_reference,
                # Computed on the normalised strings so casing and a trailing
                # full stop are not counted as transcription errors.
                "character_error_rate": round(
                    character_error_rate(normalized_prediction, normalized_reference), 4
                ),
            },
        )
