"""Average Normalised Levenshtein Similarity — the DocVQA standard metric.

The metric for ``doc_vqa``. Reading an answer off a document page is a
transcription task with a tolerance: a Model that returns ``"Dr. Jane Smith"``
where the page says ``"Dr Jane Smith"`` has read it correctly, and exact match
would call that a failure.

ANLS grants that tolerance and no more. Similarity is ``1 - NL``, where ``NL`` is
edit distance over the longer string — but only when ``NL`` is below the
threshold τ. Past τ the score is zero outright, so a Model cannot farm partial
credit by emitting text that vaguely resembles the answer. τ = 0.5 is the value
fixed by the DocVQA benchmark, kept here so numbers are comparable with published
ones.

Ground Truth may be a list of equally-correct answers; the best is taken, because
a Dataset that records several human-authored answers is asserting that all of
them are right.
"""

from __future__ import annotations

from typing import ClassVar

from app.core.glossary import TaskType
from app.scoring.base import Scorer, ScoreResult, ScoringInput
from app.scoring.extract import clean_answer_text
from app.scoring.text import as_alternatives, normalize_text, normalized_levenshtein

#: The DocVQA threshold. Answers further than this from the reference score zero.
ANLS_THRESHOLD = 0.5


class AnlsScorer(Scorer):
    """ANLS at τ=0.5, maximised over the accepted answers."""

    name: ClassVar[str] = "anls"
    version: ClassVar[int] = 1
    task_types: ClassVar[tuple[TaskType, ...]] = (TaskType.DOC_VQA,)
    #: A non-zero ANLS already means the answer is within τ, so this threshold and
    #: "scored at all" are the same test. Stated explicitly rather than left at
    #: the 1.0 default, which would demand a character-perfect answer and discard
    #: the tolerance the metric exists to provide.
    pass_threshold: ClassVar[float] = ANLS_THRESHOLD

    def _score(self, item: ScoringInput) -> ScoreResult:
        prediction = normalize_text(clean_answer_text(item.raw_output))
        references = as_alternatives(item.ground_truth)

        best_score = 0.0
        best_reference = ""
        best_distance = 1.0

        for reference in references:
            distance = normalized_levenshtein(prediction, normalize_text(reference))
            score = 1.0 - distance if distance < ANLS_THRESHOLD else 0.0
            if score > best_score or not best_reference:
                best_score, best_reference, best_distance = score, reference, distance

        return self.result(
            best_score,
            parsed=prediction,
            detail={
                "threshold": ANLS_THRESHOLD,
                "normalized_distance": round(best_distance, 4),
                "matched_reference": best_reference,
                "accepted_answers": len(references),
            },
        )
