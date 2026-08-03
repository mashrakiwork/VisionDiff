"""Terminology guard.

VisionDiff promises one vocabulary across the database, the API, the report and
the README. These tests make that promise mechanical: a stray synonym or a renamed
enum value breaks the build rather than quietly creating a second dialect.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from app.core import glossary
from app.core.glossary import (
    ComparisonStatus,
    FitVerdict,
    Role,
    RunStatus,
    TaskType,
    Transition,
    Verdict,
)

PLAN = Path(__file__).resolve().parents[2] / "docs" / "PLAN.md"


def test_transition_has_exactly_the_four_regression_matrix_cells() -> None:
    assert {t.value for t in Transition} == {"both_pass", "both_fail", "fixed", "broke"}


def test_verdict_covers_improvement_regression_and_no_change() -> None:
    assert {v.value for v in Verdict} == {"improvement", "regression", "no_change"}


def test_roles_are_baseline_and_candidate() -> None:
    """The framing that makes 'regression or improvement' well defined."""
    assert {r.value for r in Role} == {"baseline", "candidate"}


def test_terminal_statuses_are_marked() -> None:
    assert RunStatus.COMPLETED.is_terminal
    assert RunStatus.FAILED.is_terminal
    assert RunStatus.CANCELLED.is_terminal
    assert not RunStatus.INFERRING.is_terminal

    assert ComparisonStatus.COMPLETED.is_terminal
    assert not ComparisonStatus.DIFFING.is_terminal


@pytest.mark.parametrize("enum_cls", [TaskType, RunStatus, ComparisonStatus, Verdict, FitVerdict])
def test_enum_values_are_lower_snake_case(enum_cls: type) -> None:
    """Wire values stay snake_case so JSON, DB rows and TS types agree."""
    for member in enum_cls:
        assert member.value == member.value.lower()
        assert " " not in member.value
        assert "-" not in member.value


def test_every_enum_member_is_documented() -> None:
    """A term without a definition is how a second vocabulary starts."""
    undocumented: list[str] = []
    for name, obj in vars(glossary).items():
        if not (inspect.isclass(obj) and issubclass(obj, str) and hasattr(obj, "__members__")):
            continue
        if obj.__module__ != glossary.__name__:
            continue
        if not (obj.__doc__ or "").strip():
            undocumented.append(name)

    assert undocumented == []


def test_plan_glossary_lists_every_task_type() -> None:
    """docs/PLAN.md is the human-facing copy of this module; keep them in step."""
    plan_text = PLAN.read_text(encoding="utf-8")
    missing = [t.value for t in TaskType if t.value not in plan_text]

    assert missing == [], f"Task Types missing from docs/PLAN.md: {missing}"


def test_versioned_constants_are_positive_integers() -> None:
    """These feed the Fingerprint; a zero or a string would poison cache identity."""
    for const in (
        glossary.SCORER_REGISTRY_VERSION,
        glossary.IMAGE_NORMALIZATION_VERSION,
        glossary.PROMPT_TEMPLATE_VERSION,
    ):
        assert isinstance(const, int)
        assert const >= 1
