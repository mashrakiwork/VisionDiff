"""Bringing a database up to the current schema, with Alembic.

This replaces the ``create_all`` plus hand-rolled ``ALTER TABLE ADD COLUMN``
that carried the schema through M0 to M5. That stopgap was honest about what it
was — it only ever *added* columns, and refused anything harder — but it could
not express the rest of a schema change, and it had already drifted: SQLite
cannot add a ``NOT NULL`` column to an existing table, so every column it added
landed nullable while the model declared otherwise. A database built by it and
one built fresh were quietly different shapes.

**Two paths in, one destination.**

*A database that has never seen Alembic but already has tables* was built by the
old ``create_all`` path. Its schema matches the initial revision, so it is
**stamped** rather than migrated — running the initial revision against it would
try to create tables that are already there. Stamping records where it is; every
later revision then applies normally.

*Anything else* — an empty file, or a database already under Alembic — is
upgraded to ``head``.

Both run at startup, so nobody has to know this happened. A local tool that
demanded a migration command after a `git pull` would mostly produce confused
bug reports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from sqlalchemy import inspect

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.session import dispose_engine, get_engine

log = get_logger(__name__)

#: ``backend/alembic.ini``, found relative to this file so it resolves the same
#: whatever directory the server was started from.
ALEMBIC_INI = Path(__file__).resolve().parents[2] / "alembic.ini"


def _config() -> Config:
    config = Config(str(ALEMBIC_INI))
    # `script_location` in the ini is relative to `backend/`; make it absolute so
    # the working directory cannot change which migrations are found.
    config.set_main_option("script_location", str(ALEMBIC_INI.parent / "app" / "db" / "migrations"))
    return config


def _state(connection: Any) -> tuple[bool, bool]:
    """``(has_tables, has_alembic_version)`` for the connected database."""
    inspector = inspect(connection)
    tables = set(inspector.get_table_names())
    context = MigrationContext.configure(connection)
    return bool(tables - {"alembic_version"}), context.get_current_revision() is not None


def _drop_stranded_batch_tables(connection: Any) -> list[str]:
    """Remove ``_alembic_tmp_*`` left behind by a batch migration that failed.

    SQLite cannot alter a column in place, so Alembic's batch mode rebuilds the
    table: create ``_alembic_tmp_x``, copy, drop ``x``, rename. A failure part
    way leaves the scratch table behind, and every later attempt then dies on
    *table _alembic_tmp_x already exists* — the database is wedged, at start-up,
    with a message that names an implementation detail.

    Dropping it is the documented recovery and it cannot lose anything: the real
    table is still there, or the rename succeeded and the migration is done. The
    prefix is Alembic's own and matches nothing a person would create.
    """
    stranded = [
        name for name in inspect(connection).get_table_names() if name.startswith("_alembic_tmp_")
    ]
    for name in stranded:
        connection.exec_driver_sql(f"DROP TABLE {name}")
    return stranded


async def upgrade_database() -> str:
    """Bring the configured database to ``head``. Returns what was done.

    Synchronous Alembic driven through ``run_sync``, because Alembic's command
    layer takes a plain DBAPI connection and the application's engine is async.
    Sharing that engine matters: it is the one carrying the SQLite pragmas.

    **Foreign keys are off for the duration, on SQLite.** A batch migration drops
    and recreates the table it is altering, and with ``foreign_keys=ON`` SQLite
    refuses the drop while ``runs``, ``samples`` and ``comparisons`` still point
    at it — so the first migration that touched a referenced table failed on
    every existing database. The pragma is also *silently ignored inside a
    transaction*, which is why this runs under ``AUTOCOMMIT`` rather than the
    ``engine.begin()`` it used to: setting it inside a transaction looks like it
    worked and changes nothing. Alembic already reports ``Will assume
    non-transactional DDL`` for SQLite, so nothing is being given up that it was
    relying on.
    """
    settings = get_settings()
    settings.ensure_directories()

    config = _config()
    engine = get_engine()
    sqlite = engine.dialect.name == "sqlite"

    async with engine.connect() as raw:
        connection = await raw.execution_options(isolation_level="AUTOCOMMIT")

        if sqlite:
            stranded = await connection.run_sync(_drop_stranded_batch_tables)
            if stranded:
                log.warning("dropped_stranded_batch_tables", tables=stranded)
            await connection.exec_driver_sql("PRAGMA foreign_keys=OFF")

        has_tables, versioned = await connection.run_sync(_state)

        def _apply(sync_connection: Any) -> str:
            # Alembic reads its connection from here rather than opening its own.
            config.attributes["connection"] = sync_connection
            if has_tables and not versioned:
                command.stamp(config, "head")
                return "stamped"
            command.upgrade(config, "head")
            return "upgraded"

        try:
            outcome = await connection.run_sync(_apply)
        finally:
            if sqlite:
                # Back on for whatever uses this connection next. Every other
                # session gets it from the engine's connect handler regardless;
                # this is the one connection that opted out.
                await connection.exec_driver_sql("PRAGMA foreign_keys=ON")

    log.info("database_migrated", outcome=outcome, url=settings.database_url)
    return outcome


async def close() -> None:
    await dispose_engine()
