"""The one word a Report leads with, and what it is allowed to be.

The rule under test is that the *interval* decides and the point estimate never
does. Every temptation to shortcut that — a clearly positive delta, a big
difference on a handful of Samples — is written out below as a case that must
still come back ``NO CHANGE``.
"""

from __future__ import annotations

from app.comparison.stats import Interval
from app.comparison.verdict import decide_verdict, describe_verdict
from app.core.glossary import Verdict


def interval(low: float, high: float, *, delta: float | None = None, n: int = 120) -> Interval:
    return Interval(
        delta=(low + high) / 2 if delta is None else delta,
        low=low,
        high=high,
        confidence=0.95,
        iterations=10_000,
        n=n,
    )


def test_an_interval_entirely_above_zero_is_an_improvement() -> None:
    assert decide_verdict(interval(0.02, 0.11)) is Verdict.IMPROVEMENT


def test_an_interval_entirely_below_zero_is_a_regression() -> None:
    assert decide_verdict(interval(-0.14, -0.03)) is Verdict.REGRESSION


def test_an_interval_straddling_zero_is_no_change() -> None:
    assert decide_verdict(interval(-0.03, 0.05)) is Verdict.NO_CHANGE


def test_a_positive_point_estimate_inside_a_straddling_interval_is_no_change() -> None:
    """The specific dishonesty this milestone exists to prevent.

    The Candidate is two points ahead. Calling that an improvement is how a
    benchmark ends up reporting a different winner each week from the same pair.
    """
    assert decide_verdict(interval(-0.016, 0.049, delta=0.0167)) is Verdict.NO_CHANGE


def test_a_bound_resting_exactly_on_zero_is_no_change() -> None:
    """Touching zero is not excluding it. The comparison is strict on purpose."""
    assert decide_verdict(interval(0.0, 0.08)) is Verdict.NO_CHANGE
    assert decide_verdict(interval(-0.08, 0.0)) is Verdict.NO_CHANGE


# --- the sentence -------------------------------------------------------------


def test_the_summary_carries_the_interval_and_the_denominator() -> None:
    """A Verdict quoted alone is the unfalsifiable claim this tool replaces."""
    summary = describe_verdict(Verdict.NO_CHANGE, interval(-0.03, 0.05, delta=0.012, n=120))

    assert "NO CHANGE" in summary
    assert "95% CI [-0.030, +0.050]" in summary
    assert "n=120" in summary


def test_an_improvement_reads_as_a_gain_with_its_bounds() -> None:
    summary = describe_verdict(Verdict.IMPROVEMENT, interval(0.02, 0.11, delta=0.065))

    assert summary.startswith("IMPROVEMENT")
    assert "+0.065" in summary
    assert "95% CI [+0.020, +0.110]" in summary


def test_identical_scores_are_described_as_identical_not_as_insignificant() -> None:
    """A zero-width interval means they agreed everywhere.

    Reporting that as "no statistically significant difference" would present the
    absence of any difference as a statistical inference about a small one.
    """
    summary = describe_verdict(Verdict.NO_CHANGE, interval(0.0, 0.0, delta=0.0, n=120))

    assert "identically" in summary
    assert "significant" not in summary


def test_no_paired_samples_says_so_rather_than_quoting_an_empty_interval() -> None:
    summary = describe_verdict(Verdict.NO_CHANGE, interval(0.0, 0.0, delta=0.0, n=0))

    assert "no samples" in summary
