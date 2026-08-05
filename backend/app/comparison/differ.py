"""Per-Sample Transitions: what changed, Sample by Sample.

The Regression Matrix is the hero visual of a Report, and this is what fills it.
Each Sample both Models answered lands in exactly one of four cells:

===============  ==========================================================
``both_pass``    Neither Model was troubled by it.
``both_fail``    A shared blind spot. Often the most informative cell — it is
                 where the Dataset is still discriminating and neither Model
                 has caught up.
``fixed``        The Candidate got it right where the Baseline did not.
``broke``        The Baseline got it right where the Candidate did not. The
                 cell the word *regression* refers to.
===============  ==========================================================

**Transitions are built from the pass/fail projection, not from the raw Score.**
A Transition needs a crisp notion of "right", and "the Score went from 0.62 to
0.71" is not one. The continuous Score is kept alongside — it is what the
bootstrap interval consumes, where partial credit carries real information — so
nothing is lost by projecting here.

**Only Samples both Runs answered are paired.** A Run cancelled at Sample 60
leaves Predictions for 60 Samples, and the honest thing to do with the other 60
is to exclude them and say how many were dropped, not to score a missing answer
as a failure. The pairing is by ``sample_id``, never by position: two Runs over
the same Dataset visit Samples in the same order today, and relying on that would
be a silent correctness bug the first time it stops being true.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from app.core.glossary import ScoreOutcome, Transition
from app.db.models import Prediction


@dataclass(frozen=True, slots=True)
class SampleTransition:
    """One Sample's outcome across both sides of a Comparison."""

    sample_id: str
    transition: Transition

    baseline_score: float
    candidate_score: float
    #: Candidate minus Baseline. Signed, so the Sample Explorer can sort by
    #: "what got worse" without recomputing it.
    score_delta: float

    #: Candidate minus Baseline, in milliseconds. Positive means the Candidate
    #: was slower. Kept per Sample because a Model that is uniformly slower is a
    #: different finding from one that is slow only where it thinks hardest.
    latency_delta_ms: float


def diff_predictions(
    baseline: Sequence[Prediction],
    candidate: Sequence[Prediction],
) -> tuple[list[SampleTransition], list[str]]:
    """Pair two Runs' Predictions by Sample and classify each pair.

    ``baseline`` sets the order of the result, so passing it in Dataset order —
    which is what the Sample Explorer wants — yields Transitions in evaluation
    order without a second sort.

    Returns:
        The paired Transitions, and the ids of Samples that appear on one side
        only. The caller reports that second list rather than discarding it: a
        Verdict computed over 60 of 120 Samples is a different claim from one
        computed over all of them, and the difference must be visible.
    """
    by_sample = {prediction.sample_id: prediction for prediction in candidate}

    transitions: list[SampleTransition] = []
    unpaired: list[str] = []

    for base in baseline:
        other = by_sample.pop(base.sample_id, None)
        if other is None:
            unpaired.append(base.sample_id)
            continue
        transitions.append(
            SampleTransition(
                sample_id=base.sample_id,
                transition=classify(base.outcome, other.outcome),
                baseline_score=base.score,
                candidate_score=other.score,
                score_delta=other.score - base.score,
                latency_delta_ms=other.latency_ms - base.latency_ms,
            )
        )

    # Anything left in the map was answered by the Candidate alone.
    unpaired.extend(by_sample)
    return transitions, unpaired


def classify(baseline_outcome: ScoreOutcome, candidate_outcome: ScoreOutcome) -> Transition:
    """The four cells themselves, written out rather than derived from a bit pattern."""
    baseline_passed = baseline_outcome == ScoreOutcome.PASS
    candidate_passed = candidate_outcome == ScoreOutcome.PASS

    if baseline_passed and candidate_passed:
        return Transition.BOTH_PASS
    if baseline_passed and not candidate_passed:
        return Transition.BROKE
    if candidate_passed:
        return Transition.FIXED
    return Transition.BOTH_FAIL


def matrix_counts(transitions: Iterable[SampleTransition]) -> dict[Transition, int]:
    """The Regression Matrix as counts, with every cell present.

    Every cell is initialised to zero so a Report never has to distinguish "no
    regressions" from "this cell was not computed" — an absent key reads as the
    second and would be rendered as a blank.
    """
    counts = dict.fromkeys(Transition, 0)
    for item in transitions:
        counts[item.transition] += 1
    return counts
