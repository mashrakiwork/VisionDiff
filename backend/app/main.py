"""VisionDiff application entrypoint."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api.v1.router import api_router
from app.core.config import get_settings
from app.core.errors import VisionDiffError
from app.core.logging import configure_logging, get_logger
from app.db.session import dispose_engine

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)
    settings.ensure_directories()
    log.info(
        "visiondiff_starting",
        version=__version__,
        database=settings.database_url.split("://", 1)[0],
        lmstudio=settings.lmstudio_url,
    )

    # Schema first, before anything reads a table. A local tool that demanded a
    # migration command after a `git pull` would mostly produce confused bug
    # reports, so it migrates itself; `app.db.migrate` explains how a database
    # from the pre-Alembic `create_all` era is adopted rather than rebuilt.
    from app.db.migrate import upgrade_database

    await upgrade_database()

    # Datasets live on disk and are indexed in the database. Reconciling at boot
    # means a Dataset generated or dropped in while the server was down is
    # available immediately, rather than on whoever happens to open the gallery.
    from app.datasets.loader import sync_on_startup

    await sync_on_startup()

    # A Run is driven by an in-process task, so one that was executing when this
    # process last died has no owner and would sit at "inferring" forever. The
    # database row is the only record of it, and now is the only moment it can be
    # reconciled — before any new Run starts.
    from app.runs.reconcile import reconcile_interrupted_runs

    await reconcile_interrupted_runs()

    yield
    # A Model left resident after shutdown would hold VRAM hostage until the user
    # noticed, so the runner's cleanup is given a chance to run before teardown.
    from app.runs.orchestrator import shutdown_runner

    await shutdown_runner()
    await dispose_engine()
    log.info("visiondiff_stopped")


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="VisionDiff",
        summary="Compare Vision AI Models.",
        description=(
            "Local, reproducible, side-by-side regression testing for "
            "vision-language models via LM Studio."
        ),
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs",
        openapi_url="/openapi.json",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(VisionDiffError)
    async def _handle_known_error(_request: Request, exc: VisionDiffError) -> JSONResponse:
        """Render expected failures as structured, actionable payloads.

        The frontend reads ``remedy`` and shows it to the user, which is why a
        missing dependency produces a setup card rather than a red toast.
        """
        log.warning("request_failed", code=exc.code, message=exc.message)
        return JSONResponse(status_code=exc.http_status, content=exc.to_payload())

    app.include_router(api_router, prefix="/api")
    return app


app = create_app()
