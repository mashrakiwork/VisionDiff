"""The statistics that stop a Verdict from over-claiming.

This is the layer that decides whether a difference gets called a difference, so
the properties worth pinning are not "the arithmetic runs" but "a two-point gap
on 120 samples does not become an improvement" and "the interval is the same
number tomorrow". Both are asserted here against explicit data.
"""

from __future__ import annotations

import pytest

from app.comparison.stats import (
    BOOTSTRAP_SEED,
    bootstrap_paired_delta,
    mcnemar_exact_p,
)


def scores(passes: int, total: int) -> list[float]:
    """``passes`` ones followed by zeros. Binary, as most scorers are."""
    return [1.0] * passes + [0.0] * (total - passes)


# --- the interval -------------------------------------------------------------


def test_a_two_point_gap_on_120_samples_straddles_zero() -> None:
    """The case the whole milestone exists for.

    The Candidate is genuinely ahead on the point estimate — three Samples fixed
    against one broken — and that is still inside the noise. A tool that called
    this an improvement would name a different winner next week from the same two
    Models.
    """
    baseline = scores(60, 120)
    # Same 120 samples: three the Baseline failed and the Candidate passed, one
    # the other way, everything else identical.
    candidate = baseline.copy()
    candidate[60] = candidate[61] = candidate[62] = 1.0
    candidate[0] = 0.0

    interval = bootstrap_paired_delta(baseline, candidate)

    assert interval.delta == pytest.approx(2 / 120, abs=1e-9)
    assert interval.low < 0.0 < interval.high
    assert not interval.excludes_zero


def test_a_large_consistent_gain_clears_zero() -> None:
    """The interval must be capable of a positive finding, not merely cautious."""
    baseline = scores(40, 120)
    candidate = baseline.copy()
    for index in range(40, 80):  # forty Samples fixed
        candidate[index] = 1.0
    candidate[0] = 0.0  # one broken

    interval = bootstrap_paired_delta(baseline, candidate)

    assert interval.delta == pytest.approx(39 / 120, abs=1e-9)
    assert interval.low > 0.0
    assert interval.excludes_zero


def test_a_large_consistent_loss_is_symmetric() -> None:
    """Swapping the sides must flip the interval, not soften it."""
    baseline = scores(40, 120)
    candidate = baseline.copy()
    for index in range(40, 80):
        candidate[index] = 1.0
    candidate[0] = 0.0

    forward = bootstrap_paired_delta(baseline, candidate)
    reversed_ = bootstrap_paired_delta(candidate, baseline)

    assert reversed_.delta == pytest.approx(-forward.delta, abs=1e-9)
    assert reversed_.high < 0.0


def test_the_interval_brackets_the_point_estimate() -> None:
    """A percentile interval that excluded its own centre would be a bug."""
    baseline = [0.2, 0.9, 0.4, 1.0, 0.0, 0.55, 0.7, 0.3]
    candidate = [0.6, 0.9, 0.1, 1.0, 0.5, 0.55, 0.9, 0.2]

    interval = bootstrap_paired_delta(baseline, candidate)

    assert interval.low <= interval.delta <= interval.high


def test_the_same_data_gives_the_same_interval_every_time() -> None:
    """The claim a Report makes: re-derive it and get the identical bounds.

    An interval that moved in the third decimal on each recomputation would
    undermine exactly the precision it is quoted at.
    """
    baseline = scores(55, 120)
    candidate = scores(70, 120)

    first = bootstrap_paired_delta(baseline, candidate)
    second = bootstrap_paired_delta(baseline, candidate)

    assert (first.low, first.high) == (second.low, second.high)


def test_the_choice_of_seed_only_moves_the_bounds_within_the_noise() -> None:
    """Fixing the seed buys repeatability; it must not buy the answer.

    If the particular constant in ``BOOTSTRAP_SEED`` were visible in the third
    decimal, then choosing it would itself be a finding — so two seeds have to
    agree far more closely than the precision the interval is quoted at.
    Continuous Scores here rather than binary ones, because binary Scores make
    the resample means multiples of 1/n and the bounds land on the same discrete
    values for any seed, which would prove nothing.
    """
    baseline = [(index * 7 % 11) / 10 for index in range(90)]
    candidate = [(index * 13 % 11) / 10 for index in range(90)]

    default = bootstrap_paired_delta(baseline, candidate)
    other = bootstrap_paired_delta(baseline, candidate, seed=BOOTSTRAP_SEED + 1)

    # The experiment did not change, so the point estimate cannot move at all.
    assert default.delta == other.delta
    assert abs(default.low - other.low) < 0.01
    assert abs(default.high - other.high) < 0.01


def test_identical_models_give_a_zero_width_interval_flagged_as_such() -> None:
    """No difference at all is not a statistical finding, and says so.

    Every resample of a list of zeros is a list of zeros, so the interval is
    [0, 0]. Reporting that as "no statistically significant difference" would
    dress up "they were the same" as an inference.
    """
    identical = scores(70, 120)

    interval = bootstrap_paired_delta(identical, identical)

    assert (interval.low, interval.high) == (0.0, 0.0)
    assert interval.is_degenerate
    assert not interval.excludes_zero


def test_no_paired_samples_is_an_empty_interval_not_a_crash() -> None:
    """A Comparison whose Runs share no Samples has nothing to say."""
    interval = bootstrap_paired_delta([], [])

    assert interval.n == 0
    assert (interval.delta, interval.low, interval.high) == (0.0, 0.0, 0.0)


def test_one_sample_reports_its_delta_without_claiming_precision() -> None:
    """Resampling one value can only ever return that value."""
    interval = bootstrap_paired_delta([0.0], [1.0])

    assert interval.n == 1
    assert interval.delta == 1.0
    assert interval.is_degenerate


def test_misaligned_pairs_are_refused() -> None:
    """Truncating to the shorter side would compute a confident interval over a mismatch."""
    with pytest.raises(ValueError, match="must align"):
        bootstrap_paired_delta([1.0, 0.0, 1.0], [1.0, 0.0])


def test_partial_credit_survives_into_the_interval() -> None:
    """Continuous Scores are why the interval is computed on Scores, not passes.

    Every Sample moved by a tenth. No pass/fail Transition would register that at
    all, and the interval must.
    """
    baseline = [0.5] * 60
    candidate = [0.6] * 60

    interval = bootstrap_paired_delta(baseline, candidate)

    assert interval.delta == pytest.approx(0.1, abs=1e-9)
    assert interval.low > 0.0


# --- the discordant-pair test -------------------------------------------------


def test_no_disagreement_is_no_evidence() -> None:
    """Two Models that never differed give a p-value of 1, not of 0."""
    assert mcnemar_exact_p(0, 0) == 1.0


def test_a_single_disagreement_proves_nothing() -> None:
    """One coin flip landing heads is not a biased coin."""
    assert mcnemar_exact_p(1, 0) == 1.0


def test_a_one_sided_run_of_ten_is_significant() -> None:
    """Ten fixes and no regressions: two tails of (1/2)^10."""
    assert mcnemar_exact_p(10, 0) == pytest.approx(2 / 1024)


def test_an_even_split_is_capped_at_one() -> None:
    """The two tails overlap at the median and would otherwise sum above 1."""
    assert mcnemar_exact_p(5, 5) == 1.0


def test_the_test_is_symmetric_in_its_arguments() -> None:
    """It measures lopsidedness, not direction — the Verdict carries the sign."""
    assert mcnemar_exact_p(9, 2) == mcnemar_exact_p(2, 9)


def test_concordant_samples_cannot_change_it() -> None:
    """Only disagreements carry information, which is the point of the test.

    A thousand Samples both Models passed do not make three fixes any more or
    less convincing, and the signature reflects that by not accepting them.
    """
    assert mcnemar_exact_p(7, 1) == pytest.approx(0.0703125)
