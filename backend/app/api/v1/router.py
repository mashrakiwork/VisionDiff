"""Aggregates every v1 route under ``/api/v1``."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1 import datasets, hardware, health, models

api_router = APIRouter()
api_router.include_router(health.router, prefix="/v1")
api_router.include_router(hardware.router, prefix="/v1")
api_router.include_router(models.router, prefix="/v1")
api_router.include_router(datasets.router, prefix="/v1")

# Routers added as milestones land:
#   runs.py         (M3) — execution and cancellation
#   events.py       (M3) — SSE progress stream
#   comparisons.py  (M4) — cache resolution, diff, Verdict
#   reports.py      (M5) — export and simulated cloud upload
