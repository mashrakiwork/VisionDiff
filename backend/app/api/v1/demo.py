"""Loading and clearing the worked example, from the app rather than a terminal.

The seeding itself lives in :mod:`app.scripts.seed_demo` and is unchanged — this
only exposes it. A script somebody has to find in a repository and run with the
right virtualenv is a script most people never run, and the whole point of the
demo is that a reviewer with no GPU can see a Verdict within a minute of opening
the app.

Everything it writes is labelled ``DEMO`` in the model names and carries
``demo: true`` in each Run's provenance, so the data announces what it is
wherever it appears — including in an exported Report, where no UI is left to
say so.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.db.models import Run
from app.db.session import get_db
from app.scripts.seed_demo import DEMO_PREFIX, clear_demo, seed_demo

log = get_logger(__name__)

router = APIRouter(tags=["demo"])


class DemoState(BaseModel):
    #: Whether demo rows are in the archive right now. Drives which control the
    #: UI offers, so it cannot show "Load" over data that is already there.
    loaded: bool
    run_count: int


@router.get("/demo", response_model=DemoState)
async def get_demo_state(session: AsyncSession = Depends(get_db)) -> DemoState:
    runs = (
        (await session.execute(select(Run).where(Run.model_key.startswith(DEMO_PREFIX))))
        .scalars()
        .all()
    )
    return DemoState(loaded=bool(runs), run_count=len(runs))


@router.post("/demo")
async def load_demo(session: AsyncSession = Depends(get_db)) -> dict[str, Any]:
    """Write the two demo Runs and the Comparison between them.

    Re-runnable: the seeder clears its own rows first, so pressing this twice
    leaves one copy rather than two. It touches nothing else — everything it
    removes is matched on the ``demo/`` model-key prefix.
    """
    comparison = await seed_demo(session)
    log.info("demo_loaded", comparison_id=comparison.id, verdict=str(comparison.verdict))
    return {
        "loaded": True,
        "comparison_id": comparison.id,
        "verdict": str(comparison.verdict),
    }


@router.delete("/demo")
async def remove_demo(session: AsyncSession = Depends(get_db)) -> dict[str, Any]:
    """Remove every demo row. Real measurements are untouched.

    No ``confirm`` guard, unlike deleting a Run or a Dataset: there is nothing
    here to lose. Every row was generated from a fixed seed seconds ago and the
    button that made them is right there.
    """
    removed = await clear_demo(session)
    log.info("demo_cleared", rows=removed)
    return {"cleared": True, "rows_deleted": removed}
