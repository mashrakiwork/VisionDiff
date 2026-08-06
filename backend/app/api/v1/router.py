"""Aggregates every v1 route under ``/api/v1``."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1 import (
    comparisons,
    datasets,
    demo,
    filesystem,
    hardware,
    health,
    history,
    models,
    reports,
    runs,
)

api_router = APIRouter()
api_router.include_router(health.router, prefix="/v1")
api_router.include_router(hardware.router, prefix="/v1")
api_router.include_router(models.router, prefix="/v1")
api_router.include_router(datasets.router, prefix="/v1")
# Directory names only, for the import screen's folder picker. A browser cannot
# reveal an absolute path, and the import API takes one.
api_router.include_router(filesystem.router, prefix="/v1")
api_router.include_router(runs.router, prefix="/v1")
api_router.include_router(comparisons.router, prefix="/v1")
# Report exports hang off a Comparison's path but live in their own module: they
# render files rather than serialising rows, and none of them touches the database
# for anything but a read.
api_router.include_router(reports.router, prefix="/v1")
# Reads across both of the above: one timeline of every Comparison and Run.
api_router.include_router(history.router, prefix="/v1")
# The worked example, so a machine with no GPU still has something to render.
api_router.include_router(demo.router, prefix="/v1")
