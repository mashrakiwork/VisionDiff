"""Turning an interval into the one word the Report leads with.

The rule is deliberately mechanical, and it is the whole point of the milestone:

* ``IMPROVEMENT`` — the confidence interval lies entirely above zero.
* ``REGRESSION`` — it lies entirely below zero.
* ``NO CHANGE``  — it straddles zero.

**The point estimate never decides.** A Candidate two points ahead with an
interval of [-0.03, +0.05] is a ``NO CHANGE``, and calling it an improvement
because the mean moved the right way is the specific dishonesty this project was
built to avoid. That case is common rather than exotic: on 120 Samples a two-point
gap is inside the noise, and a benchmark that crowns a winner there will report a
different winner next week from the same two Models.

**NO CHANGE is not a claim of equivalence.** It says the data do not resolve the
difference — which on a small Dataset is also what a genuinely large difference
looks like when it lands on the handful of Samples that discriminate. The phrasing
carries the interval and the denominator so a reader can tell "these are alike"
from "this Dataset cannot tell".
"""

from __future__ import annotations

from app.comparison.stats import Interval
from app.core.glossary import Verdict


def decide_verdict(interval: Interval) -> Verdict:
    """Whichever side of zero the *whole* interval sits on, or NO CHANGE."""
    if interval.low > 0.0:
        return Verdict.IMPROVEMENT
    if interval.high < 0.0:
        return Verdict.REGRESSION
    return Verdict.NO_CHANGE


def describe_verdict(verdict: Verdict, interval: Interval) -> str:
    """One line stating the Verdict with the evidence attached.

    The interval and the denominator travel with the word everywhere it is shown.
    A Verdict quoted on its own is exactly the unfalsifiable claim the tool
    exists to replace.
    """
    if interval.n == 0:
        return "NO CHANGE — no samples were answered by both models."

    percent = round(interval.confidence * 100)
    bounds = f"{percent}% CI [{interval.low:+.3f}, {interval.high:+.3f}]"
    scope = f"n={interval.n}"

    if verdict == Verdict.NO_CHANGE and interval.is_degenerate:
        # A zero-width interval means every resample agreed, which happens when
        # the two Models scored identically on every Sample. Saying "no
        # statistically significant difference" would dress up "there was no
        # difference at all" as a statistical finding.
        return f"NO CHANGE — the two models scored identically on all {interval.n} samples."

    label = {
        Verdict.IMPROVEMENT: "IMPROVEMENT",
        Verdict.REGRESSION: "REGRESSION",
        Verdict.NO_CHANGE: "NO CHANGE",
    }[verdict]

    if verdict == Verdict.NO_CHANGE:
        return (
            f"NO CHANGE — no statistically significant difference "
            f"({scope}, {bounds}, point estimate {interval.delta:+.3f})"
        )
    return f"{label} — {interval.delta:+.3f} mean score ({scope}, {bounds})"
