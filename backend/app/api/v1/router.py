"""Aggregates every v1 route under ``/api/v1``."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1 import comparisons, datasets, hardware, health, models, runs

api_router = APIRouter()
api_router.include_router(health.router, prefix="/v1")
api_router.include_router(hardware.router, prefix="/v1")
api_router.include_router(models.router, prefix="/v1")
api_router.include_router(datasets.router, prefix="/v1")
api_router.include_router(runs.router, prefix="/v1")
api_router.include_router(comparisons.router, prefix="/v1")

# Routers added as milestones land:
#   reports.py      (M5) — export and simulated cloud upload
