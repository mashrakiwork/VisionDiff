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
from typing import Any

from sqlalchemy import inspect

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.db import Base
from app.db.session import dispose_engine, get_engine

log = get_logger(__name__)


def _add_missing_columns(conn: Any) -> list[str]:
    """``ALTER TABLE … ADD COLUMN`` for anything the model has and the table lacks.

    ``create_all`` creates missing *tables* and ignores existing ones entirely, so
    adding a column to a model leaves every existing database one column short and
    every query against it broken. Until Alembic takes over — see the module
    docstring — that gap is filled here.

    Deliberately narrow: it only ever *adds*, so it cannot drop a column, change a
    type, or touch a row. Anything beyond that is a real migration and should wait
    for a real migration tool rather than be improvised in a helper.
    """
    inspector = inspect(conn)
    existing_tables = set(inspector.get_table_names())
    added: list[str] = []

    for name, table in Base.metadata.tables.items():
        if name not in existing_tables:
            continue
        present = {column["name"] for column in inspector.get_columns(name)}
        for column in table.columns:
            if column.name in present:
                continue
            ddl = f"ALTER TABLE {name} ADD COLUMN {column.name} {column.type.compile(conn.dialect)}"
            # A NOT NULL column needs a default to land on existing rows. Every
            # column added this way has one, because the model declares it; a
            # column without one is a migration this helper must not attempt.
            default = getattr(column.default, "arg", None)
            if default is None and not column.nullable:
                raise RuntimeError(
                    f"Cannot add '{name}.{column.name}': it is NOT NULL with no default. "
                    "This needs a real migration."
                )
            if default is not None:
                # `repr` on a StrEnum member yields `<ReasoningEffort.DEFAULT:
                # 'default'>`, which is not SQL. Take the value, not the member.
                literal = repr(str(default)) if isinstance(default, str) else default
                ddl += f" DEFAULT {literal}"
            conn.exec_driver_sql(ddl)
            added.append(f"{name}.{column.name}")

    return added


async def init_db() -> tuple[list[str], list[str]]:
    settings = get_settings()
    settings.ensure_directories()

    async with get_engine().begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        added = await conn.run_sync(_add_missing_columns)

    tables = sorted(Base.metadata.tables)
    await dispose_engine()
    return tables, added


def main() -> None:
    configure_logging("INFO")
    tables, added = asyncio.run(init_db())
    settings = get_settings()
    print(f"Database ready at {settings.database_url}")
    print(f"Tables: {', '.join(tables)}")
    if added:
        print(f"Added columns: {', '.join(added)}")


if __name__ == "__main__":
    main()
