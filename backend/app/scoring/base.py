"""What a Scorer is, and what it is allowed to see.

A Scorer turns one Model's raw text into a number between 0 and 1, plus the
pass/fail projection that builds the Regression Matrix. Every Scorer is bound to
a Task Type and is deterministic: the same output and the same Ground Truth
always produce the same Score, on any machine, forever.

**Parsing is part of scoring, and it is deliberately strict.**
A Model asked for "a single number and nothing else" often replies with a
sentence. Something has to pull the answer out of that sentence, and that
something is a fairness mechanism: a parser tuned to rescue one Model's favourite
phrasing would flatter it against a Model that answered tersely. So the
extraction rules live in :mod:`app.scoring.extract`, are narrow, are versioned
alongside the Scorer, and are applied identically to the Baseline and the
Candidate.

**Scores are continuous; outcomes are a projection.**
The Score feeds the bootstrap confidence interval, where partial credit carries
real information. The outcome is a threshold over it, because a Transition
(`fixed` / `broke`) needs a crisp notion of "got it right". Each Scorer declares
its own :attr:`Scorer.pass_threshold` and justifies it in its docstring.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

from app.core.glossary import ScoreOutcome, TaskType


@dataclass(frozen=True, slots=True)
class ScoringInput:
    """Everything a Scorer may look at.

    Deliberately small. A Scorer sees the Model's output, the Ground Truth and —
    for multiple choice — the options, and nothing else. It cannot see which
    Model produced the output, which side of the Comparison it is on, or what the
    other side answered, so it cannot treat them differently.
    """

    raw_output: str
    ground_truth: Any
    choices: list[str] | None = None


@dataclass(frozen=True, slots=True)
class ScoreResult:
    """One Prediction, evaluated."""

    score: float
    """0.0-1.0. Feeds the Scorecard mean and the bootstrap confidence interval."""

    outcome: ScoreOutcome
    """Pass/fail projection of :attr:`score`. Builds the Regression Matrix."""

    scorer_name: str
    scorer_version: int

    parsed: Any = None
    """The answer as the Scorer understood it: a number, a choice, a JSON object.

    Stored beside the raw text so the Report can show both. When a Model is marked
    wrong, the first question is always whether it answered wrong or was parsed
    wrong, and this is what answers it.
    """

    detail: dict[str, Any] = field(default_factory=dict)
    """Scorer-specific diagnostics — edit distance, per-field hits, off-by-one."""


class Scorer(ABC):
    """Base class for every metric. Subclasses implement :meth:`_score`."""

    name: ClassVar[str]
    """Stable identifier, recorded on every Prediction."""

    version: ClassVar[int]
    """Bumped whenever the metric's behaviour changes.

    Pinned by ``tests/test_scorer_registry.py``: changing a Scorer without
    bumping its version fails the build, because a silent change would make two
    Runs incomparable while both claimed the same Fingerprint.
    """

    task_types: ClassVar[tuple[TaskType, ...]]
    """Which Task Types this Scorer is the metric for."""

    pass_threshold: ClassVar[float] = 1.0
    """Minimum Score that counts as a pass. Justified per Scorer."""

    def score(self, item: ScoringInput) -> ScoreResult:
        """Evaluate one Prediction.

        An empty output is short-circuited here rather than in every subclass: it
        is the single most common failure — a Model that refused, timed out mid
        stream, or returned only whitespace — and each parser would otherwise have
        to invent its own answer for it.
        """
        if not item.raw_output.strip():
            return self.result(0.0, detail={"reason": "empty output"})
        return self._score(item)

    @abstractmethod
    def _score(self, item: ScoringInput) -> ScoreResult:
        """Evaluate a non-empty output."""

    def result(
        self,
        score: float,
        *,
        parsed: Any = None,
        detail: dict[str, Any] | None = None,
    ) -> ScoreResult:
        """Build a :class:`ScoreResult`, clamping and projecting to an outcome."""
        clamped = min(1.0, max(0.0, float(score)))
        return ScoreResult(
            score=clamped,
            outcome=ScoreOutcome.PASS if clamped >= self.pass_threshold else ScoreOutcome.FAIL,
            scorer_name=self.name,
            scorer_version=self.version,
            parsed=parsed,
            detail=detail or {},
        )
