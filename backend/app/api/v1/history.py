"""History: everything ever measured, in one timeline.

The Runs page and the Compare page are for *starting* work and watching it. This
is for finding work that already happened — which is a different question and
deserves a different screen, because the answer to *"have I already measured
this?"* is what stops a machine spending twenty minutes re-deriving a number
already on disk.

**Comparisons and Runs are interleaved by time, not stacked in two lists.** A
Comparison and the two Runs it created happened within seconds of each other, and
splitting them into separate lists makes the reader reconstruct that ordering by
comparing timestamps across two scrollbars. One timeline, filterable to either
kind.

**The union is paged in SQL, not in Python.** Fetching fifty Comparisons and
fifty Runs and merging them client-side gives a "page 2" that skips rows, because
the two lists interleave differently at every offset. So the identity columns of
both tables are unioned, ordered and paged as one set, and only the surviving ids
are hydrated.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy import func, literal, or_, select, union_all
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from app.api.v1.comparisons import ComparisonOut
from app.api.v1.runs import RunOut
from app.db.models import Comparison, Dataset, Run
from app.db.session import get_db

router = APIRouter(tags=["history"])

#: What a history row can be. ``all`` is the default and the interesting view;
#: the other two exist because "just the verdicts" and "just the measurements"
#: are both real ways to read this list.
HistoryKind = Literal["all", "comparison", "run"]


class HistoryEntry(BaseModel):
    """One row: a Comparison or a Run, with the timestamp they are ordered by."""

    kind: Literal["comparison", "run"]
    id: str
    #: ``created_at``, not ``completed_at``. A row that is still executing has no
    #: completion time and would otherwise sort to the bottom or vanish — exactly
    #: the row someone opening this page is most likely looking for.
    at: str

    comparison: ComparisonOut | None = None
    run: RunOut | None = None


class HistoryOut(BaseModel):
    entries: list[HistoryEntry]
    #: Rows matching the current filter, for paging.
    total: int
    offset: int
    limit: int
    #: Totals across the whole archive, ignoring the filter. These label the kind
    #: buttons, so they must not change as the filter narrows — a count that moved
    #: when you clicked it would be describing the result rather than the choice.
    comparison_count: int
    run_count: int


@router.get("/history", response_model=HistoryOut)
async def list_history(
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    kind: Annotated[HistoryKind, Query()] = "all",
    q: Annotated[
        str, Query(max_length=200, description="Match model, dataset, verdict or id.")
    ] = "",
    session: AsyncSession = Depends(get_db),
) -> HistoryOut:
    """One page of the archive, newest first."""
    needle = q.strip().lower()

    comparison_keys = _comparison_keys(needle)
    run_keys = _run_keys(needle)

    if kind == "comparison":
        combined = comparison_keys
    elif kind == "run":
        combined = run_keys
    else:
        combined = union_all(comparison_keys, run_keys)

    paged = combined.subquery("history")
    rows = (
        await session.execute(
            select(paged.c.id, paged.c.at, paged.c.kind)
            .order_by(paged.c.at.desc())
            .offset(offset)
            .limit(limit)
        )
    ).all()

    total = (
        await session.execute(select(func.count()).select_from(combined.subquery("counted")))
    ).scalar_one()

    comparisons = await _load_comparisons(
        session, [row.id for row in rows if row.kind == "comparison"]
    )
    runs = await _load_runs(session, [row.id for row in rows if row.kind == "run"])

    entries = [
        HistoryEntry(
            kind=row.kind,
            id=row.id,
            # SQLite hands back a naive string here rather than a datetime, and the
            # hydrated row already carries a correctly offset ISO timestamp — so the
            # ordering key comes from the union and the displayed value from the row.
            at=(
                comparisons[row.id].created_at
                if row.kind == "comparison" and row.id in comparisons
                else runs[row.id].created_at
                if row.id in runs
                else ""
            ),
            comparison=comparisons.get(row.id) if row.kind == "comparison" else None,
            run=runs.get(row.id) if row.kind == "run" else None,
        )
        for row in rows
        if (row.kind == "comparison" and row.id in comparisons)
        or (row.kind == "run" and row.id in runs)
    ]

    return HistoryOut(
        entries=entries,
        total=int(total),
        offset=offset,
        limit=limit,
        comparison_count=int(
            (await session.execute(select(func.count()).select_from(Comparison))).scalar_one()
        ),
        run_count=int((await session.execute(select(func.count()).select_from(Run))).scalar_one()),
    )


def _comparison_keys(needle: str) -> Any:
    """Identity columns of every matching Comparison.

    A Comparison carries no Model name of its own — the names live on its two
    Runs — so the search joins both sides. Outer joins, because a side whose Run
    was deleted must not remove the Comparison from the archive: its Verdict is
    still true of the measurements that were taken.
    """
    baseline = aliased(Run)
    candidate = aliased(Run)

    query = (
        select(
            Comparison.id.label("id"),
            Comparison.created_at.label("at"),
            literal("comparison").label("kind"),
        )
        .outerjoin(Dataset, Dataset.id == Comparison.dataset_id)
        .outerjoin(baseline, baseline.id == Comparison.baseline_run_id)
        .outerjoin(candidate, candidate.id == Comparison.candidate_run_id)
    )
    if not needle:
        return query

    like = f"%{needle}%"
    return query.where(
        or_(
            Comparison.id.startswith(needle),
            func.lower(Comparison.verdict).like(like),
            func.lower(Dataset.slug).like(like),
            func.lower(baseline.model_display_name).like(like),
            func.lower(baseline.model_key).like(like),
            func.lower(candidate.model_display_name).like(like),
            func.lower(candidate.model_key).like(like),
        )
    )


def _run_keys(needle: str) -> Any:
    query = (
        select(
            Run.id.label("id"),
            Run.created_at.label("at"),
            literal("run").label("kind"),
        )
        # Outer, for the same reason: a Dataset row is RESTRICT-protected, but an
        # inner join would still be a silent filter if that ever changed.
        .outerjoin(Dataset, Dataset.id == Run.dataset_id)
    )
    if not needle:
        return query

    like = f"%{needle}%"
    return query.where(
        or_(
            Run.id.startswith(needle),
            func.lower(Run.model_display_name).like(like),
            func.lower(Run.model_key).like(like),
            func.lower(Dataset.slug).like(like),
        )
    )


async def _load_comparisons(session: AsyncSession, ids: list[str]) -> dict[str, ComparisonOut]:
    """Hydrate one page of Comparisons in three queries rather than three per row.

    The archive is read while something may still be executing, against the same
    SQLite file the executor is committing a Prediction to every second or two.
    A per-row fan-out into that contention is what made an earlier list take
    seconds to come back.
    """
    if not ids:
        return {}

    rows = list(
        (await session.execute(select(Comparison).where(Comparison.id.in_(ids)))).scalars().all()
    )
    datasets = await _datasets(session, {row.dataset_id for row in rows})
    wanted = {
        run_id for row in rows for run_id in (row.baseline_run_id, row.candidate_run_id) if run_id
    }
    runs = {
        run.id: run
        for run in (await session.execute(select(Run).where(Run.id.in_(wanted)))).scalars().all()
    }

    return {
        row.id: ComparisonOut.from_row(
            row,
            datasets.get(row.dataset_id),
            runs.get(row.baseline_run_id or ""),
            runs.get(row.candidate_run_id or ""),
        )
        for row in rows
    }


async def _load_runs(session: AsyncSession, ids: list[str]) -> dict[str, RunOut]:
    if not ids:
        return {}

    rows = list((await session.execute(select(Run).where(Run.id.in_(ids)))).scalars().all())
    datasets = await _datasets(session, {row.dataset_id for row in rows})

    # How many Comparisons use each Run as a side, in one query over two small
    # columns. Shown on the row because it is what deleting the Run would cost.
    usage: dict[str, int] = {}
    for baseline_id, candidate_id in (
        await session.execute(select(Comparison.baseline_run_id, Comparison.candidate_run_id))
    ).all():
        for run_id in (baseline_id, candidate_id):
            if run_id:
                usage[run_id] = usage.get(run_id, 0) + 1

    return {
        row.id: RunOut.from_row(row, datasets.get(row.dataset_id), usage.get(row.id, 0))
        for row in rows
    }


async def _datasets(session: AsyncSession, ids: set[str]) -> dict[str, Dataset]:
    if not ids:
        return {}
    return {
        row.id: row
        for row in (await session.execute(select(Dataset).where(Dataset.id.in_(ids))))
        .scalars()
        .all()
    }
