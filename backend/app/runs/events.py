"""Progress events, published by the executor and streamed to the Run Console.

An in-process pub/sub keyed by Run id. The executor publishes; each open SSE
connection subscribes. There is no broker because there is no second process: the
runner holds a machine-wide lock precisely so that only one Run exists at a time,
and a queue in memory is the honest shape for that.

**Every Run keeps its history.** A subscriber replays what it missed before it
starts receiving live events. Without that, opening the console a second after
pressing Run — or refreshing the page mid-Run — shows an empty screen for a
Dataset that is already forty Samples in, which reads as a hang. The history is
bounded: a 120-Sample Run emits a few hundred events, and the cap only ever bites
on a pathologically large import.

**A slow client must not stall the GPU.** Subscriber queues are bounded and drop
their oldest event when full rather than blocking the publisher. A browser tab
that cannot keep up loses progress lines, which is recoverable; a Run that
blocks on a socket is not.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from app.core.logging import get_logger
from app.db.base import as_utc_iso, utcnow

log = get_logger(__name__)

#: Events retained per Run for replay.
_HISTORY_LIMIT = 2000

#: Per-subscriber backlog before the oldest events start being dropped.
_QUEUE_LIMIT = 512

#: Event types that end a stream. A subscriber that sees one of these stops,
#: which is what lets the browser's EventSource close cleanly instead of
#: reconnecting forever against a Run that finished an hour ago.
TERMINAL_EVENTS = frozenset({"completed", "failed", "cancelled"})


@dataclass(frozen=True, slots=True)
class RunEvent:
    """One progress notification."""

    run_id: str
    seq: int
    type: str
    at: datetime
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def is_terminal(self) -> bool:
        return self.type in TERMINAL_EVENTS

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "seq": self.seq,
            "type": self.type,
            # Already tz-aware here, but routed through the same helper as the
            # database-backed timestamps so every wire format stays identical.
            "at": as_utc_iso(self.at),
            **self.data,
        }


@dataclass
class _Channel:
    history: deque[RunEvent] = field(default_factory=lambda: deque(maxlen=_HISTORY_LIMIT))
    subscribers: set[asyncio.Queue[RunEvent | None]] = field(default_factory=set)
    next_seq: int = 0
    closed: bool = False


_channels: dict[str, _Channel] = {}


def _channel(run_id: str) -> _Channel:
    if run_id not in _channels:
        _channels[run_id] = _Channel()
    return _channels[run_id]


def publish(run_id: str, event_type: str, **data: Any) -> RunEvent:
    """Record an event and fan it out to every live subscriber."""
    channel = _channel(run_id)
    event = RunEvent(
        run_id=run_id,
        seq=channel.next_seq,
        type=event_type,
        at=utcnow(),
        data=data,
    )
    channel.next_seq += 1
    channel.history.append(event)

    for queue in channel.subscribers:
        _offer(queue, event)

    if event.is_terminal:
        channel.closed = True
        # Wake every subscriber so its generator can finish, rather than leaving
        # the connection open until the client gives up.
        for queue in channel.subscribers:
            _offer(queue, None)

    return event


def _offer(queue: asyncio.Queue[RunEvent | None], item: RunEvent | None) -> None:
    """Enqueue, discarding the oldest event if the subscriber has fallen behind."""
    try:
        queue.put_nowait(item)
    except asyncio.QueueFull:
        try:
            queue.get_nowait()
            queue.put_nowait(item)
        except (asyncio.QueueEmpty, asyncio.QueueFull):  # pragma: no cover - race only.
            log.warning("event_dropped", kind=item.type if item else "close")


def history(run_id: str) -> list[RunEvent]:
    """Everything published for a Run so far."""
    return list(_channel(run_id).history)


def is_closed(run_id: str) -> bool:
    return _channel(run_id).closed


async def subscribe(run_id: str, *, replay: bool = True) -> AsyncGenerator[RunEvent]:
    """Yield events for a Run until it reaches a terminal state.

    Replayed history is emitted first, then live events. The subscriber is
    registered *before* the replay is read, so an event published during the
    replay is queued rather than lost — the alternative is a gap exactly at the
    moment the console attaches, which is the hardest kind of bug to reproduce.
    """
    channel = _channel(run_id)
    queue: asyncio.Queue[RunEvent | None] = asyncio.Queue(maxsize=_QUEUE_LIMIT)
    channel.subscribers.add(queue)

    try:
        replayed = -1
        if replay:
            for event in list(channel.history):
                replayed = event.seq
                yield event
                if event.is_terminal:
                    return

        if channel.closed and replay:
            return

        while True:
            live = await queue.get()
            if live is None:
                return
            # Skip anything the replay already delivered.
            if live.seq <= replayed:
                continue
            yield live
            if live.is_terminal:
                return
    finally:
        channel.subscribers.discard(queue)


def reset(run_id: str) -> None:
    """Forget a Run's channel.

    Called when a Run's row is deleted. Channels are otherwise kept for the life
    of the process so a Report opened after the fact can still replay the console.
    """
    _channels.pop(run_id, None)


def reset_all() -> None:
    """Drop every channel. For tests, and for a clean shutdown."""
    _channels.clear()
