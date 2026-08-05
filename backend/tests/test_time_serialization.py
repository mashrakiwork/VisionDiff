"""Timestamps must carry their offset onto the wire.

A bug that no backend assertion would have caught: SQLite has no timestamp type
and silently ignores ``DateTime(timezone=True)``, so a value written as UTC comes
back naive. ``.isoformat()`` on a naive datetime emits no offset, and ISO-8601
requires a parser to read that as *local* time — so ``new Date()`` in the browser
shifted every run by the machine's UTC offset. On a UTC+3 laptop a run started at
00:58 was listed as 21:58 the previous day.

The API response looked entirely correct throughout. These tests assert the one
property that actually matters: the string says which zone it is in.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest

from app.db.base import as_utc_iso, utcnow


def test_a_naive_timestamp_is_labelled_utc_not_shifted() -> None:
    """Naive values are already UTC — they are labelled, never converted.

    Converting would be the subtle version of the same bug: it would treat a UTC
    reading as local and move it by the offset.
    """
    rendered = as_utc_iso(datetime(2026, 8, 4, 21, 58, 36))

    assert rendered == "2026-08-04T21:58:36+00:00"


def test_an_aware_timestamp_is_normalised_to_utc() -> None:
    """Postgres returns tz-aware rows, so both backends must serialise alike."""
    tokyo = timezone(timedelta(hours=9))
    rendered = as_utc_iso(datetime(2026, 8, 5, 6, 58, 36, tzinfo=tokyo))

    assert rendered == "2026-08-04T21:58:36+00:00"


def test_none_survives_as_none() -> None:
    """`started_at` and `completed_at` are null until a run reaches them."""
    assert as_utc_iso(None) is None


@pytest.mark.parametrize("value", [utcnow(), datetime(2026, 1, 1), datetime.now()])
def test_every_rendering_carries_an_offset(value: datetime) -> None:
    """The property the browser depends on, stated directly.

    Without a trailing offset the string is ambiguous, and every ISO-8601 parser
    is required to resolve that ambiguity as local time.
    """
    rendered = as_utc_iso(value)

    assert rendered is not None
    assert rendered.endswith("+00:00")


def test_a_round_trip_lands_on_the_same_instant() -> None:
    """What the frontend actually does with the string."""
    original = utcnow()

    reparsed = datetime.fromisoformat(as_utc_iso(original) or "")

    assert reparsed.tzinfo is not None
    assert abs((reparsed - original).total_seconds()) < 1e-6


def test_utcnow_is_aware_so_nothing_downstream_has_to_guess() -> None:
    assert utcnow().tzinfo is UTC
