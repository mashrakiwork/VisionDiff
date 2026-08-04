"""Deterministic metrics, one per Task Type.

A Scorer takes one Model's raw text and the Sample's Ground Truth and returns a
Score between 0 and 1 plus a pass/fail outcome. Nothing here reaches the network,
reads the clock, or knows which Model produced the text — the same Prediction
scores the same way on any machine, which is what makes a cached Comparison
trustworthy.

Start at :func:`app.scoring.registry.score_prediction`.
"""

from app.scoring.base import Scorer, ScoreResult, ScoringInput
from app.scoring.registry import (
    SCORERS,
    get_scorer,
    registry_manifest,
    registry_version,
    score_prediction,
)

__all__ = [
    "SCORERS",
    "ScoreResult",
    "Scorer",
    "ScoringInput",
    "get_scorer",
    "registry_manifest",
    "registry_version",
    "score_prediction",
]
