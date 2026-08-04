"""Free-text answers and captions, scored without a judge.

Two Scorers live here because they share a problem: the Ground Truth is prose,
and prose has no single right spelling.

``vqa_open`` — :class:`OpenAnswerScorer`
    Passing requires matching one of the accepted answers exactly, after
    normalisation. Below that, bag-of-words F1 gives partial credit, which the
    confidence interval can use even though the Transition cannot.

``caption`` — :class:`CaptionScorer`
    N-gram overlap against the reference captions.

**Neither uses a judge model, and both are weaker for it.** ``docs/PLAN.md``
describes an optional LLM judge for exactly these two Task Types, with fixed-model
and order-randomisation fairness rules. It is not built: it would introduce a
third Model whose own behaviour drifts, and VisionDiff's claim is that its
Verdicts are reproducible from stored data alone. Until that is resolved, these
metrics are deterministic proxies, no bundled Dataset uses either Task Type, and
saying so here is better than implying a rigour the code does not have.
"""

from __future__ import annotations

from typing import ClassVar

from app.core.glossary import TaskType
from app.scoring.base import Scorer, ScoreResult, ScoringInput
from app.scoring.extract import clean_answer_text
from app.scoring.text import as_alternatives, ngram_f1, normalize_text, token_f1

#: The bar for a caption to count as a pass. A convention, not a standard: no
#: benchmark defines a pass/fail point for captioning, and captions are the Task
#: Type most in need of the judge this module does not have. Set where roughly
#: half the reference content has to be present, and stated as the arbitrary
#: choice it is.
CAPTION_PASS_THRESHOLD = 0.5


class OpenAnswerScorer(Scorer):
    """Normalised exact match over the accepted answers; token F1 as partial credit."""

    name: ClassVar[str] = "open_answer_f1"
    version: ClassVar[int] = 1
    task_types: ClassVar[tuple[TaskType, ...]] = (TaskType.VQA_OPEN,)
    #: Exact match against some accepted answer. Token F1 is real information
    #: about how close a wrong answer was, but "mostly the right words" is not
    #: the same as answering the question, and the Regression Matrix should not
    #: say it is.
    pass_threshold: ClassVar[float] = 1.0

    def _score(self, item: ScoringInput) -> ScoreResult:
        prediction = clean_answer_text(item.raw_output)
        normalized_prediction = normalize_text(prediction, strip_articles=True)
        references = as_alternatives(item.ground_truth)

        best_score = 0.0
        best_reference = references[0] if references else ""
        exact = False

        for reference in references:
            if normalized_prediction == normalize_text(reference, strip_articles=True):
                best_score, best_reference, exact = 1.0, reference, True
                break
            overlap = token_f1(prediction, reference)
            if overlap > best_score:
                best_score, best_reference = overlap, reference

        return self.result(
            best_score,
            parsed=prediction,
            detail={
                "exact_match": exact,
                "matched_reference": best_reference,
                "accepted_answers": len(references),
            },
        )


class CaptionScorer(Scorer):
    """Mean 1- to 4-gram F1 against the best reference caption."""

    name: ClassVar[str] = "caption_ngram_f1"
    version: ClassVar[int] = 1
    task_types: ClassVar[tuple[TaskType, ...]] = (TaskType.CAPTION,)
    pass_threshold: ClassVar[float] = CAPTION_PASS_THRESHOLD

    def _score(self, item: ScoringInput) -> ScoreResult:
        prediction = clean_answer_text(item.raw_output)
        references = as_alternatives(item.ground_truth)

        best_score = 0.0
        best_reference = references[0] if references else ""
        for reference in references:
            overlap = ngram_f1(prediction, reference)
            if overlap > best_score:
                best_score, best_reference = overlap, reference

        return self.result(
            best_score,
            parsed=prediction,
            detail={
                "matched_reference": best_reference,
                "accepted_answers": len(references),
                # Named so nobody reads this column as a CIDEr score. See
                # app.scoring.text.ngram_f1.
                "metric": "ngram_f1_1_to_4",
                "judged": False,
            },
        )
