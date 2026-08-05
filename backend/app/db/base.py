"""Declarative base and shared column conventions."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import DateTime, MetaData
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

#: Explicit naming convention so Alembic autogenerates stable constraint names
#: instead of database-specific defaults that differ between SQLite and Postgres.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


def utcnow() -> datetime:
    return datetime.now(UTC)


def as_utc_iso(value: datetime | None) -> str | None:
    """A stored timestamp as an ISO-8601 string that carries its offset.

    Everything is written in UTC by :func:`utcnow`, but SQLite has no timestamp
    type and no concept of a time zone: ``DateTime(timezone=True)`` is accepted
    and then ignored, so what comes back is *naive*. Calling ``.isoformat()`` on
    that yields ``2026-08-04T21:58:36`` with no offset, and every ISO-8601 parser
    — including ``new Date()`` in the browser — is then required to read it as
    local time. On a UTC+3 machine a run started at 00:58 displayed as 21:58 the
    previous day.

    Naive values are therefore labelled UTC rather than converted, because UTC is
    what they already are; an aware value is converted, so a Postgres deployment
    returning tz-aware rows serialises identically. Fixed here rather than at each
    call site so a new endpoint cannot reintroduce it.
    """
    if value is None:
        return None
    aware = value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    return aware.isoformat()


def new_uuid() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )


class UuidPkMixin:
    """String UUID primary keys.

    Chosen over autoincrement integers so identifiers are stable across exports:
    a Comparison Report is a self-contained file that may outlive the database it
    came from, and its embedded ids must not collide on re-import.
    """

    id: Mapped[str] = mapped_column(primary_key=True, default=new_uuid)
