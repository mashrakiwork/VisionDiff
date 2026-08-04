"""Create the VisionDiff schema.

Run as ``uv run python -m app.scripts.init_db``.

Uses ``create_all`` rather than Alembic while the schema is still moving: M3, M4
and M5 each add columns, and a migration per edit would be ceremony over a database that
can be thrown away and rebuilt in a second. Alembic is a declared dependency but
is deliberately **not** wired up yet — it takes over once the schema settles, at
which point losing the database stops being acceptable.

Datasets are safe to rebuild this way because disk is their source of truth: the
database is an index over ``data/datasets/``, and ``app.datasets.loader``
reconstructs it on startup.
"""

from __future__ import annotations

import asyncio

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.db import Base
from app.db.session import dispose_engine, get_engine

log = get_logger(__name__)


async def init_db() -> list[str]:
    settings = get_settings()
    settings.ensure_directories()

    async with get_engine().begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    tables = sorted(Base.metadata.tables)
    await dispose_engine()
    return tables


def main() -> None:
    configure_logging("INFO")
    tables = asyncio.run(init_db())
    settings = get_settings()
    print(f"Database ready at {settings.database_url}")
    print(f"Tables: {', '.join(tables)}")


if __name__ == "__main__":
    main()
