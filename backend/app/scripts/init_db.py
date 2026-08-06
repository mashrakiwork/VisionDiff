"""Create or upgrade the VisionDiff schema.

Run as ``uv run python -m app.scripts.init_db``. ``setup.bat`` calls it, and the
server does the same work at startup, so this is mostly here for a database being
prepared before anything is launched.

The work itself is Alembic's — see :mod:`app.db.migrate` for why, and for how a
database built by the old ``create_all`` path is adopted rather than rebuilt.
"""

from __future__ import annotations

import asyncio

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.db import Base
from app.db.migrate import close, upgrade_database

log = get_logger(__name__)


def main() -> None:
    configure_logging("INFO")

    async def run() -> str:
        try:
            return await upgrade_database()
        finally:
            await close()

    outcome = asyncio.run(run())
    settings = get_settings()
    print(f"Database ready at {settings.database_url} ({outcome})")
    print(f"Tables: {', '.join(sorted(Base.metadata.tables))}")


if __name__ == "__main__":
    main()
