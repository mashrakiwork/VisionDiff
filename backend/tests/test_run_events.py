"""The progress bus behind the Run Console.

Two properties matter and neither is obvious from the happy path: a subscriber
that attaches late must still see what it missed, and a subscriber that stops
reading must not be able to stall the runner.
"""

from __future__ import annotations

import asyncio

import pytest

from app.runs import events


@pytest.fixture(autouse=True)
def clean_bus() -> None:
    events.reset_all()


async def drain(run_id: str, *, limit: int = 100) -> list[events.RunEvent]:
    collected: list[events.RunEvent] = []
    async for event in events.subscribe(run_id):
        collected.append(event)
        if len(collected) >= limit:
            break
    return collected


async def test_history_is_replayed_to_a_late_subscriber() -> None:
    """Attaching mid-Run must not show an empty console.

    Without replay, opening the console a second after pressing Run — or simply
    refreshing the page — shows nothing for a Dataset already forty Samples in,
    which reads as a hang.
    """
    events.publish("run-1", "queued", message="Queued.")
    events.publish("run-1", "sample", index=0)
    events.publish("run-1", "completed", message="Done.")

    replayed = await drain("run-1")

    assert [event.type for event in replayed] == ["queued", "sample", "completed"]


async def test_a_subscriber_stops_at_a_terminal_event() -> None:
    """Otherwise the browser holds a connection open against a finished Run."""
    events.publish("run-2", "queued")
    events.publish("run-2", "failed", message="boom")
    events.publish("run-2", "sample", index=99)  # published after the end

    assert [event.type for event in await drain("run-2")] == ["queued", "failed"]


async def test_live_events_reach_an_attached_subscriber() -> None:
    received: list[str] = []

    async def listen() -> None:
        async for event in events.subscribe("run-3"):
            received.append(event.type)

    task = asyncio.create_task(listen())
    await asyncio.sleep(0)  # let the subscriber register

    events.publish("run-3", "loading")
    events.publish("run-3", "sample", index=0)
    events.publish("run-3", "completed")

    await asyncio.wait_for(task, timeout=2)
    assert received == ["loading", "sample", "completed"]


async def test_an_event_published_during_replay_is_not_lost() -> None:
    """The subscriber registers before reading history, closing the gap.

    Registering afterwards would drop anything published in between — a race
    that only shows up under load and is near-impossible to reproduce by hand.
    """
    events.publish("run-4", "queued")

    stream = events.subscribe("run-4")
    first = await anext(stream)  # registers the queue, yields the replayed event
    events.publish("run-4", "loading")
    second = await anext(stream)

    assert (first.type, second.type) == ("queued", "loading")
    await stream.aclose()


async def test_sequence_numbers_are_monotonic_per_run() -> None:
    """The console de-duplicates on `seq`, so it has to be unique and ordered."""
    for index in range(5):
        events.publish("run-5", "sample", index=index)

    assert [event.seq for event in events.history("run-5")] == [0, 1, 2, 3, 4]


async def test_runs_do_not_share_a_channel() -> None:
    events.publish("run-a", "queued")
    events.publish("run-b", "loading")

    assert [event.type for event in events.history("run-a")] == ["queued"]
    assert [event.type for event in events.history("run-b")] == ["loading"]


async def test_a_stalled_subscriber_never_blocks_the_publisher() -> None:
    """A browser tab that cannot keep up loses lines; the GPU keeps working.

    The alternative — a bounded queue that blocks — would let a backgrounded tab
    hold up inference, which is the worse failure by a wide margin.
    """
    # Published first: `subscribe` only registers its queue once the generator
    # is advanced, and awaiting an event that does not exist yet would hang this
    # test rather than test anything.
    events.publish("run-6", "queued")
    stream = events.subscribe("run-6")
    await anext(stream)  # registers the queue, then deliberately stops reading

    # Comfortably past the per-subscriber queue bound.
    for index in range(events._QUEUE_LIMIT + 50):
        events.publish("run-6", "sample", index=index)

    assert len(events.history("run-6")) == events._QUEUE_LIMIT + 51
    await stream.aclose()


async def test_event_payloads_are_json_serialisable() -> None:
    """The SSE layer serialises these with json.dumps, not str()."""
    import json

    event = events.publish("run-7", "sample", index=3, score=0.5, outcome="pass")
    payload = json.loads(json.dumps(event.to_dict()))

    assert payload["type"] == "sample"
    assert payload["score"] == 0.5
    assert payload["seq"] == 0
    assert payload["run_id"] == "run-7"
