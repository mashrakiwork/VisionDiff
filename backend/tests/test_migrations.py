"""Alembic, against real SQLite files.

Replaces the tests for the ``ALTER TABLE ADD COLUMN`` stopgap that carried the
schema through M0 to M5. The properties worth pinning changed with it, and only one
of them is about migrating at all:

* an empty database comes up at ``head`` with every table;
* a database built the old ``create_all`` way is **adopted**, not rebuilt — the
  case that would otherwise crash with *table already exists* on the first start
  after this shipped, on the machine of everyone who had used the app before;
* running it twice is a no-op, because it runs at every startup;
* the migrations and the models agree, which is the one that actually catches
  future mistakes: a column added to a model with no revision behind it would
  otherwise be found by a user rather than by CI.

Real files rather than ``:memory:``: Alembic opens its own work through the
connection it is handed, and an in-memory database is a different database per
connection — a suite that used one would pass while proving nothing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from sqlalchemy import create_engine, inspect

import app.db.models  # noqa: F401  - populates Base.metadata
from app.core.config import Settings, get_settings
from app.db import Base
from app.db.migrate import _config, upgrade_database
from app.db.session import dispose_engine

#: The first revision. A database at this point has every table but not the
#: columns later revisions add, which is what makes a batch rebuild actually run.
FIRST_REVISION = "265b8f98bd8f"

EXPECTED_TABLES = {
    "comparisons",
    "datasets",
    "predictions",
    "reports",
    "runs",
    "sample_diffs",
    "samples",
}


@pytest.fixture
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the application's settings and engine at a throwaway file."""
    path = tmp_path / "visiondiff.db"
    settings = Settings(database_url=f"sqlite+aiosqlite:///{path.as_posix()}")
    monkeypatch.setattr("app.db.migrate.get_settings", lambda: settings)
    monkeypatch.setattr("app.db.session.get_settings", lambda: settings)
    get_settings.cache_clear()
    # The engine is cached per process; clear it so each test gets its own file.
    import app.db.session as session_module

    monkeypatch.setattr(session_module, "_engine", None, raising=False)
    return path


def tables_in(path: Path) -> set[str]:
    engine = create_engine(f"sqlite:///{path.as_posix()}")
    try:
        return set(inspect(engine).get_table_names())
    finally:
        engine.dispose()


def revision_of(path: Path) -> str | None:
    engine = create_engine(f"sqlite:///{path.as_posix()}")
    try:
        with engine.connect() as connection:
            return MigrationContext.configure(connection).get_current_revision()
    finally:
        engine.dispose()


async def test_an_empty_database_is_created_at_head(database: Path) -> None:
    outcome = await upgrade_database()
    await dispose_engine()

    assert outcome == "upgraded"
    assert tables_in(database) >= EXPECTED_TABLES
    assert revision_of(database) is not None


async def test_a_legacy_create_all_database_is_adopted(database: Path) -> None:
    """The upgrade path for everyone who used the app before Alembic.

    Their database has every table and no ``alembic_version``. Running the
    initial revision against it would try to create tables that already exist and
    fail on startup, taking their measurements with it — so it is stamped
    instead, and only later revisions apply.
    """
    legacy = create_engine(f"sqlite:///{database.as_posix()}")
    Base.metadata.create_all(legacy)
    legacy.dispose()

    assert "alembic_version" not in tables_in(database)

    outcome = await upgrade_database()
    await dispose_engine()

    assert outcome == "stamped"
    assert revision_of(database) is not None
    assert tables_in(database) >= EXPECTED_TABLES


async def test_migrating_twice_changes_nothing(database: Path) -> None:
    """It runs at every startup, so idempotence is not optional."""
    await upgrade_database()
    first = revision_of(database)
    await dispose_engine()

    outcome = await upgrade_database()
    await dispose_engine()

    assert outcome == "upgraded"
    assert revision_of(database) == first


async def test_the_migrations_match_the_models(database: Path) -> None:
    """The check that catches the next mistake rather than the last one.

    A column added to a model with no revision behind it works perfectly on the
    machine that added it — the developer's database already has the column from
    an earlier ``create_all`` — and fails on every other. Comparing the migrated
    schema against the metadata is what turns that into a CI failure.
    """
    await upgrade_database()
    await dispose_engine()

    engine = create_engine(f"sqlite:///{database.as_posix()}")
    try:
        with engine.connect() as connection:
            context = MigrationContext.configure(
                connection, opts={"compare_type": True, "render_as_batch": True}
            )
            differences = compare_metadata(context, Base.metadata)
    finally:
        engine.dispose()

    assert differences == [], (
        "The database Alembic builds differs from the SQLAlchemy models. "
        "Generate a revision: uv run alembic revision --autogenerate -m '<what changed>'"
    )


async def test_a_batch_migration_survives_foreign_keys_and_rows(database: Path) -> None:
    """The case the earlier tests all missed, because they migrated empty files.

    SQLite cannot alter a column in place, so Alembic rebuilds the table: create
    a scratch copy, drop the original, rename. With ``foreign_keys=ON`` — which
    this app sets deliberately, and which `test_run_deletion` depends on — the
    drop is refused while `runs`, `samples` and `comparisons` still reference
    `datasets`. Every existing database therefore failed on the first migration
    that touched a referenced table, at start-up, and the empty-database tests
    stayed green throughout.

    So this one builds a database with rows *and* foreign keys pointing at the
    table being altered, then migrates it and checks the rows came through.
    """
    # Built at the *first* revision, not by `create_all`. That distinction is the
    # whole test: `create_all` produces the current schema, which `upgrade_database`
    # then stamps at head without running anything — an earlier version of this
    # test did exactly that and passed with the fix deliberately removed.
    legacy = create_engine(f"sqlite:///{database.as_posix()}")
    config = _config()
    with legacy.begin() as connection:
        # Injected, so `env.py` takes its synchronous path. Letting it open its
        # own engine would call `asyncio.run` inside this already-running loop.
        config.attributes["connection"] = connection
        command.upgrade(config, FIRST_REVISION)
    config.attributes["connection"] = None

    # Rows built from *that revision's* own table definition, read back with
    # `pragma table_info`. The ORM cannot be used: its models carry
    # `is_current`, which is exactly the column this database does not have yet.
    # Hand-writing the column lists would work today and rot on the next schema
    # change, so the shape comes from the database rather than from memory.
    with legacy.begin() as connection:
        _insert_row(connection, "datasets", id="d1", slug="ocr-mini", version="1.0.0")
        _insert_row(connection, "runs", id="r1", dataset_id="d1", status="completed")
    legacy.dispose()

    await upgrade_database()
    await dispose_engine()

    engine = create_engine(f"sqlite:///{database.as_posix()}")
    try:
        with engine.connect() as connection:
            runs = connection.exec_driver_sql("SELECT count(*) FROM runs").scalar()
            datasets = connection.exec_driver_sql("SELECT count(*) FROM datasets").scalar()
            violations = connection.exec_driver_sql("PRAGMA foreign_key_check").fetchall()
            stranded = connection.exec_driver_sql(
                "SELECT name FROM sqlite_master WHERE name LIKE '_alembic_tmp_%'"
            ).fetchall()
    finally:
        engine.dispose()

    assert runs == 1, "the run was lost rebuilding the table it points at"
    assert datasets == 1
    assert violations == [], "foreign keys were left dangling by the rebuild"
    assert stranded == [], "a scratch table was left behind and would wedge the next start"


def _insert_row(connection: Any, table: str, **values: str) -> None:
    """Insert one row into `table`, filling every NOT NULL column it declares.

    Placeholder values, because nothing here reads them — what is under test is
    whether the rows *survive* a rebuild of the table they reference, not what
    they contain.
    """
    columns: dict[str, str] = {}
    for row in connection.exec_driver_sql(f"PRAGMA table_info({table})").fetchall():
        name, kind, not_null, default = row[1], str(row[2]).upper(), row[3], row[4]
        if name in values:
            columns[name] = f"'{values[name]}'"
        elif not_null and default is None:
            columns[name] = "0" if ("INT" in kind or "FLOAT" in kind or "BOOL" in kind) else "''"

    names = ", ".join(columns)
    literals = ", ".join(columns.values())
    connection.exec_driver_sql(f"INSERT INTO {table} ({names}) VALUES ({literals})")
