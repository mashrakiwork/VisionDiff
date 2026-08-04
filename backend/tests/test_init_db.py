"""Schema initialisation, including the part ``create_all`` does not do.

``create_all`` creates missing *tables* and then leaves existing ones completely
alone — it does not notice a table that is one column short. So adding a column
to a model used to leave every existing database broken in a way that only showed
up as a query error at runtime, with the previous Runs as the collateral.

Written against a real SQLite file rather than a mock, because the thing being
proved is what SQLite does with ``ALTER TABLE … ADD COLUMN``: whether existing
rows get the default or a NULL is a property of the engine, and a mock would
happily assert whichever answer we assumed.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import Column, Float, Integer, MetaData, String, Table, create_engine, inspect, text

from app.scripts.init_db import _add_missing_columns


def _engine(tmp_path: Path):
    return create_engine(f"sqlite+pysqlite:///{tmp_path / 'test.db'}")


def test_a_column_added_to_the_model_reaches_an_existing_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole point: an older database is brought forward, not abandoned."""
    engine = _engine(tmp_path)
    old = MetaData()
    Table("runs", old, Column("id", String(36), primary_key=True))
    old.create_all(engine)

    with engine.begin() as conn:
        conn.execute(text("INSERT INTO runs (id) VALUES ('r1')"))

    new = MetaData()
    Table(
        "runs",
        new,
        Column("id", String(36), primary_key=True),
        Column("repeat_penalty", Float, default=1.1),
        Column("reasoning_effort", String(16), default="default"),
    )
    monkeypatch.setattr("app.scripts.init_db.Base.metadata", new)

    with engine.begin() as conn:
        added = _add_missing_columns(conn)

    assert added == ["runs.repeat_penalty", "runs.reasoning_effort"]
    assert {c["name"] for c in inspect(engine).get_columns("runs")} == {
        "id",
        "repeat_penalty",
        "reasoning_effort",
    }


def test_existing_rows_get_the_default_rather_than_null(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A NULL here would crash the executor on the first old Run someone opened.

    ``_sampler_for`` reads these straight off the row and puts them in a request
    body; ``"repeat_penalty": null`` is a 400 from LM Studio, not a default.
    """
    engine = _engine(tmp_path)
    old = MetaData()
    Table("runs", old, Column("id", String(36), primary_key=True))
    old.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO runs (id) VALUES ('r1')"))

    new = MetaData()
    Table(
        "runs",
        new,
        Column("id", String(36), primary_key=True),
        Column("top_k", Integer, default=0),
        Column("repeat_penalty", Float, default=1.1),
        Column("reasoning_effort", String(16), default="default"),
    )
    monkeypatch.setattr("app.scripts.init_db.Base.metadata", new)

    with engine.begin() as conn:
        _add_missing_columns(conn)

    with engine.begin() as conn:
        row = conn.execute(
            text("SELECT top_k, repeat_penalty, reasoning_effort FROM runs")
        ).fetchone()

    assert row == (0, 1.1, "default")


def test_a_string_default_is_quoted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unquoted string default is a SQL syntax error, and a StrEnum member's
    ``repr`` is ``<ReasoningEffort.DEFAULT: 'default'>`` — which is neither."""
    engine = _engine(tmp_path)
    old = MetaData()
    Table("runs", old, Column("id", String(36), primary_key=True))
    old.create_all(engine)

    from app.core.glossary import ReasoningEffort

    new = MetaData()
    Table(
        "runs",
        new,
        Column("id", String(36), primary_key=True),
        Column("reasoning_effort", String(16), default=ReasoningEffort.DEFAULT),
    )
    monkeypatch.setattr("app.scripts.init_db.Base.metadata", new)

    with engine.begin() as conn:
        _add_missing_columns(conn)
        assert conn.execute(text("SELECT reasoning_effort FROM runs")).fetchall() == []


def test_running_twice_changes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """It runs on every ``setup.bat``, so it has to be a no-op once caught up."""
    engine = _engine(tmp_path)
    metadata = MetaData()
    Table(
        "runs",
        metadata,
        Column("id", String(36), primary_key=True),
        Column("repeat_penalty", Float, default=1.1),
    )
    metadata.create_all(engine)
    monkeypatch.setattr("app.scripts.init_db.Base.metadata", metadata)

    with engine.begin() as conn:
        assert _add_missing_columns(conn) == []
        assert _add_missing_columns(conn) == []


def test_a_table_that_does_not_exist_yet_is_left_to_create_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``ALTER TABLE`` on an absent table is an error, and creating it is not this
    function's job — ``create_all`` has already run by the time it is called."""
    engine = _engine(tmp_path)
    metadata = MetaData()
    Table("comparisons", metadata, Column("id", String(36), primary_key=True))
    monkeypatch.setattr("app.scripts.init_db.Base.metadata", metadata)

    with engine.begin() as conn:
        assert _add_missing_columns(conn) == []


def test_a_not_null_column_without_a_default_refuses_to_guess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """That is a real migration. Improvising one here would silently write rows
    nobody chose, which is worse than stopping and saying so."""
    engine = _engine(tmp_path)
    old = MetaData()
    Table("runs", old, Column("id", String(36), primary_key=True))
    old.create_all(engine)

    new = MetaData()
    Table(
        "runs",
        new,
        Column("id", String(36), primary_key=True),
        Column("mandatory", String(16), nullable=False),
    )
    monkeypatch.setattr("app.scripts.init_db.Base.metadata", new)

    with engine.begin() as conn, pytest.raises(RuntimeError, match="needs a real migration"):
        _add_missing_columns(conn)
