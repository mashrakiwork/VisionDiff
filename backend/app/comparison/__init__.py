"""Comparing two Runs: Transitions, the Regression Matrix, and the Verdict.

Everything in this package is **pure and deterministic**. It reads Predictions
that are already stored and derives numbers from them, touching neither the GPU
nor the network. That is what lets a Report claim to be reproducible from stored
data alone: re-deriving a Verdict from the same rows on another machine, a year
later, produces the identical interval.

The one place randomness enters — the bootstrap resample — is seeded from a fixed
constant for exactly that reason. See :mod:`app.comparison.stats`.
"""

from __future__ import annotations

from app.comparison.differ import SampleTransition, diff_predictions, matrix_counts
from app.comparison.stats import Interval, bootstrap_paired_delta, mcnemar_exact_p
from app.comparison.verdict import decide_verdict, describe_verdict

__all__ = [
    "Interval",
    "SampleTransition",
    "bootstrap_paired_delta",
    "decide_verdict",
    "describe_verdict",
    "diff_predictions",
    "matrix_counts",
    "mcnemar_exact_p",
]
