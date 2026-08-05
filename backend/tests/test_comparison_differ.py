"""Pairing two Runs into Transitions.

The Regression Matrix is only as trustworthy as this pairing. Two failure modes
are worth pinning specifically: matching Samples by position rather than by id,
which produces a plausible-looking matrix about the wrong pairs, and silently
dropping Samples one side never answered, which shrinks the denominator without
saying so.
"""

from __future__ import annotations

from app.comparison.differ import classify, diff_predictions, matrix_counts
from app.core.glossary import ScoreOutcome, Transition
from app.db.models import Prediction


def prediction(
    sample_id: str, *, score: float, passed: bool, latency_ms: float = 100.0
) -> Prediction:
    return Prediction(
        run_id="run",
        sample_id=sample_id,
        score=score,
        outcome=ScoreOutcome.PASS if passed else ScoreOutcome.FAIL,
        latency_ms=latency_ms,
    )


# --- the four cells -----------------------------------------------------------


def test_every_combination_lands_in_the_right_cell() -> None:
    assert classify(ScoreOutcome.PASS, ScoreOutcome.PASS) is Transition.BOTH_PASS
    assert classify(ScoreOutcome.FAIL, ScoreOutcome.FAIL) is Transition.BOTH_FAIL
    assert classify(ScoreOutcome.FAIL, ScoreOutcome.PASS) is Transition.FIXED
    assert classify(ScoreOutcome.PASS, ScoreOutcome.FAIL) is Transition.BROKE


def test_fixed_and_broke_are_not_interchangeable() -> None:
    """The one mistake here that inverts a Report's conclusion."""
    assert classify(ScoreOutcome.FAIL, ScoreOutcome.PASS) is not classify(
        ScoreOutcome.PASS, ScoreOutcome.FAIL
    )


# --- pairing ------------------------------------------------------------------


def test_samples_are_paired_by_id_not_by_position() -> None:
    """Two Runs visit Samples in the same order today. Relying on that is a bug.

    Here the Candidate's Predictions arrive in a different order, and every
    Transition must still describe the Sample it belongs to.
    """
    baseline = [
        prediction("a", score=1.0, passed=True),
        prediction("b", score=0.0, passed=False),
        prediction("c", score=0.0, passed=False),
    ]
    candidate = [
        prediction("c", score=1.0, passed=True),
        prediction("a", score=0.0, passed=False),
        prediction("b", score=0.0, passed=False),
    ]

    transitions, unpaired = diff_predictions(baseline, candidate)

    assert unpaired == []
    assert {item.sample_id: item.transition for item in transitions} == {
        "a": Transition.BROKE,
        "b": Transition.BOTH_FAIL,
        "c": Transition.FIXED,
    }


def test_the_baseline_sets_the_order() -> None:
    """Passing the Baseline in Dataset order yields Transitions in that order.

    Which is what the Sample Explorer opens on: evaluation order, matching what
    the Runs actually did.
    """
    baseline = [prediction(name, score=0.0, passed=False) for name in ("a", "b", "c")]
    candidate = [prediction(name, score=0.0, passed=False) for name in ("c", "b", "a")]

    transitions, _ = diff_predictions(baseline, candidate)

    assert [item.sample_id for item in transitions] == ["a", "b", "c"]


def test_a_sample_only_one_side_answered_is_reported_not_scored() -> None:
    """A cancelled Run leaves gaps. Scoring a missing answer as a failure would
    attribute a Model's absence to its accuracy."""
    baseline = [
        prediction("a", score=1.0, passed=True),
        prediction("b", score=1.0, passed=True),
    ]
    candidate = [prediction("a", score=1.0, passed=True)]

    transitions, unpaired = diff_predictions(baseline, candidate)

    assert [item.sample_id for item in transitions] == ["a"]
    assert unpaired == ["b"]


def test_a_sample_only_the_candidate_answered_is_reported_too() -> None:
    """The asymmetric case: it is not enough to iterate the Baseline."""
    baseline = [prediction("a", score=1.0, passed=True)]
    candidate = [
        prediction("a", score=1.0, passed=True),
        prediction("z", score=1.0, passed=True),
    ]

    transitions, unpaired = diff_predictions(baseline, candidate)

    assert [item.sample_id for item in transitions] == ["a"]
    assert unpaired == ["z"]


# --- what travels with a Transition -------------------------------------------


def test_the_continuous_scores_survive_the_projection() -> None:
    """The Transition is a projection; the Scores it was projected from remain.

    They are what the bootstrap consumes, and a partial-credit move that changes
    no Transition still has to reach the interval.
    """
    baseline = [prediction("a", score=0.62, passed=False)]
    candidate = [prediction("a", score=0.71, passed=False)]

    (transition,), _ = diff_predictions(baseline, candidate)

    assert transition.transition is Transition.BOTH_FAIL
    assert (transition.baseline_score, transition.candidate_score) == (0.62, 0.71)
    assert transition.score_delta == 0.71 - 0.62


def test_the_latency_delta_is_signed_candidate_minus_baseline() -> None:
    """Positive means the Candidate was slower — the same convention as the Score."""
    baseline = [prediction("a", score=1.0, passed=True, latency_ms=400.0)]
    candidate = [prediction("a", score=1.0, passed=True, latency_ms=1000.0)]

    (transition,), _ = diff_predictions(baseline, candidate)

    assert transition.latency_delta_ms == 600.0


# --- the matrix ---------------------------------------------------------------


def test_the_matrix_always_has_all_four_cells() -> None:
    """An absent key renders as a blank, which reads as "not computed"."""
    counts = matrix_counts([])

    assert set(counts) == set(Transition)
    assert sum(counts.values()) == 0


def test_the_cells_sum_to_the_paired_samples() -> None:
    baseline = [prediction(f"s{i}", score=1.0, passed=i % 2 == 0) for i in range(10)]
    candidate = [prediction(f"s{i}", score=1.0, passed=i % 3 == 0) for i in range(10)]

    transitions, _ = diff_predictions(baseline, candidate)
    counts = matrix_counts(transitions)

    assert sum(counts.values()) == 10
