"""Choosing what each side of a Comparison is, and what must be refused.

Two capabilities meet here and both can produce something that looks like a
comparison without being one: a side may reuse a Run finished earlier, and a side
may decode under conditions of its own. Every rejection below corresponds to a
Verdict that would otherwise have been computed over an invalid pairing, and
every *acceptance* corresponds to a confound the Report has to disclose.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.comparisons import (
    ComparisonSide,
    CreateComparisonRequest,
    _condition_differences,
    _resolve_dataset,
    _resolve_reused_runs,
)
from app.core.errors import DatasetNotFoundError, RunNotComparableError, RunNotFoundError
from app.core.glossary import ReasoningEffort, Role, RunStatus, TaskType
from app.db.models import Dataset, Run, Sample


async def make_dataset(session: AsyncSession, slug: str) -> Dataset:
    dataset = Dataset(slug=slug, version="1.0.0", name=slug, content_hash="a" * 64)
    dataset.samples = [
        Sample(
            external_id=f"{slug}-0000",
            ordinal=0,
            task_type=TaskType.COUNTING,
            prompt="How many?",
            ground_truth=1,
        )
    ]
    session.add(dataset)
    await session.flush()
    return dataset


async def make_run(
    session: AsyncSession,
    dataset: Dataset,
    *,
    status: RunStatus = RunStatus.COMPLETED,
    **fields: object,
) -> Run:
    run = Run(
        fingerprint="f" * 64,
        dataset_id=dataset.id,
        model_key="qwen/qwen3-vl-2b",
        status=status,
        **fields,  # type: ignore[arg-type]
    )
    session.add(run)
    await session.flush()
    return run


def request(
    baseline: ComparisonSide, candidate: ComparisonSide, **rest: object
) -> CreateComparisonRequest:
    return CreateComparisonRequest(baseline=baseline, candidate=candidate, **rest)  # type: ignore[arg-type]


# --- a side is one thing or the other -----------------------------------------


def test_a_side_needs_a_model_or_a_run() -> None:
    with pytest.raises(ValidationError, match="Not both, and not neither"):
        ComparisonSide()


def test_a_side_cannot_be_both() -> None:
    """Which would it be? Guessing here silently discards the user's other choice."""
    with pytest.raises(ValidationError, match="Not both, and not neither"):
        ComparisonSide(model_key="qwen/qwen3-vl-2b", run_id="abc")


# --- reusing a finished Run ---------------------------------------------------


async def test_a_finished_run_can_be_a_side(db_session: AsyncSession) -> None:
    dataset = await make_dataset(db_session, "count-mini")
    run = await make_run(db_session, dataset)

    reused = await _resolve_reused_runs(
        db_session,
        request(ComparisonSide(run_id=run.id), ComparisonSide(model_key="m")),
    )

    assert list(reused) == [Role.BASELINE]
    assert reused[Role.BASELINE].id == run.id


async def test_a_missing_run_is_a_404_not_a_silent_new_run(db_session: AsyncSession) -> None:
    with pytest.raises(RunNotFoundError):
        await _resolve_reused_runs(
            db_session,
            request(ComparisonSide(run_id="nope"), ComparisonSide(model_key="m")),
        )


@pytest.mark.parametrize("status", [RunStatus.CANCELLED, RunStatus.FAILED, RunStatus.INFERRING])
async def test_an_unfinished_run_is_refused(db_session: AsyncSession, status: RunStatus) -> None:
    """It did not measure the whole dataset, so it is not the dataset's result.

    A cancelled Run holding 60 of 120 Samples would produce a Verdict quietly
    computed over half the evidence.
    """
    dataset = await make_dataset(db_session, "count-mini")
    run = await make_run(db_session, dataset, status=status)

    with pytest.raises(RunNotComparableError, match="did not measure the whole dataset"):
        await _resolve_reused_runs(
            db_session,
            request(ComparisonSide(run_id=run.id), ComparisonSide(model_key="m")),
        )


async def test_a_run_cannot_be_compared_against_itself(db_session: AsyncSession) -> None:
    """It looks like the self-consistency check and is the opposite of it.

    A Run agrees with itself on every Sample by construction, so the matrix is
    all-concordant and the delta is exactly zero — which reads as "these are
    equivalent" while having measured nothing. Measuring a Model's own variance
    needs two *separate* runs of it.
    """
    dataset = await make_dataset(db_session, "count-mini")
    run = await make_run(db_session, dataset)

    with pytest.raises(RunNotComparableError, match="same run"):
        await _resolve_reused_runs(
            db_session,
            request(ComparisonSide(run_id=run.id), ComparisonSide(run_id=run.id)),
        )


async def test_two_runs_over_different_datasets_cannot_be_paired(
    db_session: AsyncSession,
) -> None:
    """Pairing is by Sample id, so disjoint datasets pair nothing at all."""
    counting = await make_dataset(db_session, "count-mini")
    ocr = await make_dataset(db_session, "ocr-mini")
    first = await make_run(db_session, counting)
    second = await make_run(db_session, ocr)

    with pytest.raises(RunNotComparableError, match="different datasets"):
        await _resolve_reused_runs(
            db_session,
            request(ComparisonSide(run_id=first.id), ComparisonSide(run_id=second.id)),
        )


# --- which Dataset the Comparison is over -------------------------------------


async def test_a_reused_run_supplies_the_dataset(db_session: AsyncSession) -> None:
    """So the UI does not have to ask for something already determined."""
    dataset = await make_dataset(db_session, "count-mini")
    run = await make_run(db_session, dataset)
    body = request(ComparisonSide(run_id=run.id), ComparisonSide(model_key="m"))

    resolved = await _resolve_dataset(
        db_session, body, await _resolve_reused_runs(db_session, body)
    )

    assert resolved.slug == "count-mini"


async def test_a_conflicting_dataset_is_an_error_not_an_override(
    db_session: AsyncSession,
) -> None:
    """The Run measured what it measured; honouring the request would be a lie."""
    counting = await make_dataset(db_session, "count-mini")
    await make_dataset(db_session, "ocr-mini")
    run = await make_run(db_session, counting)
    body = request(
        ComparisonSide(run_id=run.id), ComparisonSide(model_key="m"), dataset_slug="ocr-mini"
    )

    with pytest.raises(RunNotComparableError, match="measured 'count-mini'"):
        await _resolve_dataset(db_session, body, await _resolve_reused_runs(db_session, body))


async def test_two_fresh_sides_need_a_dataset_named(db_session: AsyncSession) -> None:
    body = request(ComparisonSide(model_key="a"), ComparisonSide(model_key="b"))

    with pytest.raises(DatasetNotFoundError, match="No dataset was given"):
        await _resolve_dataset(db_session, body, {})


# --- per-side conditions ------------------------------------------------------


def test_matching_conditions_report_no_differences() -> None:
    left = Run(fingerprint="f", dataset_id="d", model_key="a", max_tokens=4096, temperature=0.0)
    right = Run(fingerprint="g", dataset_id="d", model_key="b", max_tokens=4096, temperature=0.0)

    assert _condition_differences(left, right) == []


def test_a_different_budget_is_named() -> None:
    """The confound the Verdict has to be read against, so it is not merely a flag.

    Naming the parameter is what lets the banner say *which* knob differed — a
    bare "conditions differ" leaves the reader to go and diff two provenance
    blocks by eye.
    """
    left = Run(fingerprint="f", dataset_id="d", model_key="a", max_tokens=512)
    right = Run(fingerprint="g", dataset_id="d", model_key="b", max_tokens=8192)

    assert _condition_differences(left, right) == ["max_tokens"]


def test_several_differences_come_back_in_a_stable_order() -> None:
    """Stable so the banner does not reshuffle between polls of the same row."""
    left = Run(
        fingerprint="f",
        dataset_id="d",
        model_key="a",
        max_tokens=512,
        reasoning_effort=ReasoningEffort.NONE,
    )
    right = Run(
        fingerprint="g",
        dataset_id="d",
        model_key="b",
        max_tokens=8192,
        reasoning_effort=ReasoningEffort.HIGH,
    )

    assert _condition_differences(left, right) == ["max_tokens", "reasoning_effort"]


def test_the_model_itself_is_not_a_condition_difference() -> None:
    """It is the one thing a Comparison is supposed to vary.

    A naive row diff would flag the Model, the Fingerprint and the timestamps on
    every honest Comparison, and a warning that fires every time is one nobody
    reads.
    """
    left = Run(fingerprint="f", dataset_id="d", model_key="qwen/qwen3-vl-2b", run_seq=1)
    right = Run(fingerprint="g", dataset_id="d", model_key="google/gemma-4-26b", run_seq=7)

    assert _condition_differences(left, right) == []


def test_a_side_may_override_the_shared_conditions() -> None:
    """Allowed on purpose: a reasoning model held to a terse model's budget is cut
    off before it answers, which measures the budget rather than the model."""
    body = request(
        ComparisonSide(model_key="terse"),
        ComparisonSide(
            model_key="thinker", conditions={"max_tokens": 16384, "context_length": 32768}
        ),  # type: ignore[arg-type]
        max_tokens=1024,
        context_length=8192,
    )

    assert body.max_tokens == 1024
    assert body.candidate.conditions is not None
    assert body.candidate.conditions.max_tokens == 16384


def test_an_overriding_side_is_still_validated() -> None:
    """A per-side budget the per-side context cannot grant is refused too.

    The check lives on RunConditions, so it applies wherever conditions are
    given — an override is not a way around it.
    """
    with pytest.raises(ValidationError, match="leaves no room for the prompt"):
        request(
            ComparisonSide(model_key="a"),
            ComparisonSide(model_key="b", conditions={"max_tokens": 8192, "context_length": 8192}),  # type: ignore[arg-type]
        )
