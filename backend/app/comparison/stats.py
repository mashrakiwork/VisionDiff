"""How confident we are allowed to be about a score difference.

A Comparison produces two mean Scores and a gap between them. The gap on its own
is not a finding. On a 120-Sample Dataset, a Model that is genuinely no better
than another will still score two or three points apart most of the time, and a
tool that prints that difference next to the word "improvement" is manufacturing
certainty it does not have.

**The bootstrap, and why it is paired.** Both Runs answer the *same* Samples, so
the useful quantity is the per-Sample difference ``candidate - baseline`` rather
than two independent means. Pairing removes the Sample's own difficulty from the
estimate: a Sample both Models get right contributes a difference of zero and
therefore no uncertainty, where an unpaired test would carry its variance twice.
Resampling Samples with replacement then asks the question the Verdict needs —
*if I had drawn a different 120 Samples from the same generator, how far could
this mean difference have moved?*

**It is seeded, and that is load-bearing.** A confidence interval that shifted in
the third decimal every time a Report was re-derived would undermine the exact
claim the interval exists to support. The seed is a fixed constant rather than
the clock or the Comparison id, so two people re-deriving the same Comparison
from the same stored Predictions get identical bounds. Randomness here is a
computational device for approximating an integral, not a source of variety.

**What the interval does not cover.** It is uncertainty over *which Samples were
drawn*, not over the Model's run-to-run variance on a fixed Sample — that
variance is real (see :mod:`app.runs.fingerprint`) and is measured by re-running
a Model against itself, which is why re-runs take a new ``run_seq`` instead of
being served from cache. A Verdict resting on a delta smaller than a Model's own
flakiness is not a finding, and no amount of resampling would reveal that.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

#: Resamples per bootstrap. 10,000 puts the Monte-Carlo error on a 95% bound
#: well below the third decimal place the UI prints, which is the precision the
#: interval is quoted at.
BOOTSTRAP_ITERATIONS = 10_000

#: Fixed, so the interval is a property of the stored Predictions rather than of
#: when it happened to be computed. Not derived from the Comparison id either:
#: that would make two Comparisons over identical data disagree in the third
#: decimal for no reason a reader could act on.
BOOTSTRAP_SEED = 20260804

#: Two-sided coverage. 95% is the convention the surrounding literature reports
#: at, and matching it is what lets these numbers be read beside published ones.
CONFIDENCE = 0.95


@dataclass(frozen=True, slots=True)
class Interval:
    """A bootstrap estimate of the mean paired score delta."""

    #: Candidate mean minus Baseline mean, over the paired Samples. The point
    #: estimate — reported, but never the basis of the Verdict on its own.
    delta: float
    low: float
    high: float
    confidence: float
    iterations: int
    #: Paired Samples the interval was computed over. The denominator belongs
    #: beside the interval: [-0.03, +0.05] means something different at n=12.
    n: int

    @property
    def excludes_zero(self) -> bool:
        """Whether the whole interval sits on one side of zero."""
        return self.low > 0.0 or self.high < 0.0

    @property
    def is_degenerate(self) -> bool:
        """True when every resample gave the same answer.

        Happens when the two Models agreed on every Sample, and when there is
        nothing to resample at all. Both are honest ``NO CHANGE`` results, but
        they are not evidence of equivalence and the Report says so rather than
        presenting a zero-width interval as precision.
        """
        return self.low == self.high


def bootstrap_paired_delta(
    baseline_scores: Sequence[float],
    candidate_scores: Sequence[float],
    *,
    iterations: int = BOOTSTRAP_ITERATIONS,
    confidence: float = CONFIDENCE,
    seed: int = BOOTSTRAP_SEED,
) -> Interval:
    """Percentile bootstrap CI on the mean of ``candidate - baseline``.

    The two sequences are positionally paired, so the caller is responsible for
    aligning them by Sample — :func:`app.comparison.differ.diff_predictions` does
    that and is the only intended caller.

    Raises:
        ValueError: if the sequences are of different lengths, which would mean
            the pairing was lost somewhere upstream. Silently truncating to the
            shorter one would compute a confident interval over a mismatch.
    """
    if len(baseline_scores) != len(candidate_scores):
        raise ValueError(
            f"Paired scores must align: {len(baseline_scores)} baseline vs "
            f"{len(candidate_scores)} candidate."
        )

    deltas = [c - b for b, c in zip(baseline_scores, candidate_scores, strict=True)]
    n = len(deltas)
    if n == 0:
        return Interval(delta=0.0, low=0.0, high=0.0, confidence=confidence, iterations=0, n=0)

    observed = sum(deltas) / n

    # A single resample of one value is that value, so the interval would be a
    # zero-width claim of perfect precision from one Sample. Report the point
    # estimate with an interval spanning it and let `is_degenerate` speak.
    if n == 1:
        return Interval(
            delta=observed,
            low=observed,
            high=observed,
            confidence=confidence,
            iterations=0,
            n=1,
        )

    rng = random.Random(seed)
    means = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(iterations))

    tail = (1.0 - confidence) / 2.0
    return Interval(
        delta=observed,
        low=_percentile(means, tail),
        high=_percentile(means, 1.0 - tail),
        confidence=confidence,
        iterations=iterations,
        n=n,
    )


def _percentile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolated percentile over an already-sorted list.

    Interpolated rather than nearest-rank so the bound moves smoothly as
    resamples are added, which keeps the reported interval stable against the
    iteration count instead of stepping between two neighbouring resample means.
    """
    if not sorted_values:  # pragma: no cover - callers guarantee a non-empty list.
        return 0.0

    position = q * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]

    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def mcnemar_exact_p(fixed: int, broke: int) -> float:
    """Two-sided exact McNemar p-value over the discordant cells.

    The Regression Matrix's own significance test, and a different question from
    the bootstrap above: that one asks how far the mean *Score* could have moved,
    this one asks whether the split between Samples the Candidate **fixed** and
    Samples it **broke** is more lopsided than a coin would produce.

    Only the discordant pairs carry information — a Sample both Models pass says
    nothing about which is better — so under the null hypothesis each of the
    ``fixed + broke`` disagreements is an independent coin flip. That makes the
    exact binomial test with p=0.5 the whole computation, with no chi-square
    approximation to break down on the small counts this tool routinely produces.

    Exact rather than the usual continuity-corrected chi-square because a
    120-Sample Dataset can easily produce three disagreements, where the
    approximation is simply wrong; ``math.comb`` handles these sizes instantly.

    Returns 1.0 when the Models never disagreed, which is the correct reading:
    no discordant evidence at all is no evidence of a difference.
    """
    discordant = fixed + broke
    if discordant == 0:
        return 1.0

    smaller = min(fixed, broke)
    one_tail = sum(math.comb(discordant, k) for k in range(smaller + 1)) / (2.0**discordant)
    # The null distribution is symmetric, so doubling the smaller tail is exact
    # rather than an approximation — and it is capped because at an even split
    # the two tails overlap in the middle and would otherwise sum above 1.
    return min(1.0, 2.0 * one_tail)
