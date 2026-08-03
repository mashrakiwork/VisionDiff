"""Health and readiness endpoints.

``/ready`` is what the frontend polls on boot: it reports each dependency
separately so the UI can render a precise setup card ("LM Studio isn't running")
instead of a generic failure.
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.db import session as db_session

router = APIRouter(tags=["health"])


class DependencyStatus(BaseModel):
    name: str
    ok: bool
    detail: str = ""
    remedy: str = ""


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    app: str = "VisionDiff"


class ReadinessResponse(BaseModel):
    ready: bool
    dependencies: list[DependencyStatus]


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness only. Never touches a dependency, so it cannot flap."""
    from app import __version__

    return HealthResponse(version=__version__)


@router.get("/ready", response_model=ReadinessResponse)
async def ready(settings: Settings = Depends(get_settings)) -> ReadinessResponse:
    deps: list[DependencyStatus] = []

    db_ok = await db_session.ping()
    deps.append(
        DependencyStatus(
            name="database",
            ok=db_ok,
            detail=_redact_db_url(settings.database_url),
            remedy="" if db_ok else "Run scripts/setup.bat to create and migrate the database.",
        )
    )

    ffmpeg = settings.resolve_ffmpeg()
    deps.append(
        DependencyStatus(
            name="ffmpeg",
            ok=ffmpeg is not None,
            detail=ffmpeg or "not found on PATH",
            remedy=""
            if ffmpeg
            else "Install ffmpeg (winget install Gyan.FFmpeg) or set VD_FFMPEG_PATH.",
        )
    )

    lms_cli = settings.resolve_lms_cli()
    deps.append(
        DependencyStatus(
            name="lms_cli",
            ok=lms_cli is not None,
            detail=lms_cli or "not found",
            remedy=""
            if lms_cli
            else "Install LM Studio, then run 'lms bootstrap', or set VD_LMS_CLI_PATH.",
        )
    )

    # LM Studio server reachability is intentionally checked here too, but it is
    # not fatal: the catalog screen can still show cached Models while it is down.
    from app.lmstudio.client import probe_server

    lm_ok, lm_detail = await probe_server(settings)
    deps.append(
        DependencyStatus(
            name="lmstudio_server",
            ok=lm_ok,
            detail=lm_detail,
            remedy="" if lm_ok else "Start it with 'lms server start', or open the LM Studio app.",
        )
    )

    required = {"database"}
    return ReadinessResponse(
        ready=all(d.ok for d in deps if d.name in required),
        dependencies=deps,
    )


def _redact_db_url(url: str) -> str:
    """Strip credentials before a connection string reaches the browser."""
    if "@" not in url:
        return url
    scheme, rest = url.split("://", 1)
    return f"{scheme}://***@{rest.split('@', 1)[1]}"
