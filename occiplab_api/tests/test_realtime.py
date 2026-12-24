"""Publisher, hub and SSE stream semantics (in-memory stream backend)."""

import asyncio
import json

from occiplab_api.realtime.hub import RealtimeHub, stream_events
from occiplab_api.realtime.publisher import EventPublisher, job_events_key, user_updates_key
from occiplab_api.realtime.streams import InMemoryStreams, id_key


def run(coro):
    return asyncio.run(coro)


def parse(frames):
    """SSE frames -> list of (event, data dict) for real events (not comments)."""
    out = []
    for frame in frames:
        if frame.startswith(":"):
            continue
        lines = dict(line.split(": ", 1) for line in frame.strip().split("\n"))
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def log(job="J", message="m", **data):
    return {"jobId": job, "type": "log", "level": "info", "event": "tracking.output",
            "scope": "tracking", "message": message, "data": data}


async def collect(gen, count, timeout=20):
    frames = []

    async def pull():
        async for frame in gen:
            frames.append(frame)
            if len([f for f in frames if not f.startswith(":")]) >= count:
                return

    await asyncio.wait_for(pull(), timeout)
    await gen.aclose()
    return frames


def test_publish_assigns_ids_and_updates_snapshot_and_card_stream():
    async def go():
        backend = InMemoryStreams()
        pub = EventPublisher(backend)
        first = await pub.publish(7, log(message="hello"))
        second = await pub.publish(7, {"jobId": "J", "type": "progress", "event": "tracking.progress",
                                       "data": {"percent": 42.0, "stage": "propagating", "currentFrame": 5}})
        assert id_key(first) < id_key(second)
        snap = (await pub.progress_snapshots(["J"]))["J"]
        assert snap["percent"] == "42.0" and snap["stage"] == "propagating"
        cards = await backend.range_after(user_updates_key("cvf:", 7), "0-0", 10)
        assert len(cards) == 1 and json.loads(cards[0][1]["d"])["percent"] == 42.0

    run(go())


def test_card_updates_are_throttled_but_status_always_passes():
    async def go():
        backend = InMemoryStreams()
        pub = EventPublisher(backend)
        for pct in (10.0, 10.2, 10.4, 11.5, 11.6):
            await pub.publish(1, {"jobId": "J", "type": "progress", "data": {"percent": pct}})
        await pub.publish(1, {"jobId": "J", "type": "status", "data": {"status": "COMPLETED"}})
        cards = [json.loads(e[1]["d"]) for e in await backend.range_after(user_updates_key("cvf:", 1), "0-0", 50)]
        assert [c.get("percent") for c in cards[:2]] == [10.0, 11.5]
        assert len(cards) == 3 and cards[-1]["status"] == "COMPLETED"

    run(go())


def test_worker_event_input_is_bounded_and_sanitised():
    async def go():
        backend = InMemoryStreams()
        pub = EventPublisher(backend)
        await pub.publish(1, {"jobId": "J", "message": "x" * 10000, "level": "WARN", "scope": "evil",
                              "data": {"nested": {"a": 1}, "ok": "v" * 900, "n": 3}})
        rows = await backend.range_after(job_events_key("cvf:", "J"), "0-0", 5)
        event = json.loads(rows[0][1]["d"])
        assert len(event["message"]) == 2000 and event["level"] == "warning" and event["scope"] == "job"
        assert "nested" not in event["data"] and len(event["data"]["ok"]) == 500 and event["data"]["n"] == 3

    run(go())


def test_reconnect_with_last_event_id_gets_exactly_the_missed_events():
    """10k events: no duplicates and no gaps across a disconnect/reconnect."""

    async def go():
        backend = InMemoryStreams()
        hub = RealtimeHub(backend)
        pub = EventPublisher(backend, stream_maxlen=50000)
        key = job_events_key("cvf:", "J")

        async def produce(start, end):
            for i in range(start, end):
                await pub.publish(1, log(message=f"line {i}"))
                if i % 500 == 0:
                    await asyncio.sleep(0)

        await produce(0, 100)
        first = parse(await collect(stream_events(hub, backend, key, "0-0"), 100))
        assert [d["message"] for _, d in first] == [f"line {i}" for i in range(100)]
        last_id = first[-1][1]["id"]

        await produce(100, 10000)  # arrives while the client is disconnected

        second = parse(await collect(stream_events(hub, backend, key, last_id, catchup_max=20000), 9900))
        assert [d["message"] for _, d in second] == [f"line {i}" for i in range(100, 10000)]
        ids = [id_key(d["id"]) for _, d in second]
        assert ids == sorted(set(ids))
        await hub.close()

    run(go())


def test_live_events_after_catch_up_are_delivered_without_duplicates():
    async def go():
        backend = InMemoryStreams()
        hub = RealtimeHub(backend)
        pub = EventPublisher(backend)
        key = job_events_key("cvf:", "J")
        for i in range(5):
            await pub.publish(1, log(message=f"old {i}"))

        async def late():
            await asyncio.sleep(0.2)
            for i in range(5):
                await pub.publish(1, log(message=f"new {i}"))

        task = asyncio.create_task(late())
        frames = await collect(stream_events(hub, backend, key, "0-0"), 10)
        await task
        expected = [f"old {i}" for i in range(5)] + [f"new {i}" for i in range(5)]
        assert [d["message"] for _, d in parse(frames)] == expected
        await hub.close()

    run(go())


def test_no_last_event_id_streams_only_new_events():
    async def go():
        backend = InMemoryStreams()
        hub = RealtimeHub(backend)
        pub = EventPublisher(backend)
        key = job_events_key("cvf:", "J")
        await pub.publish(1, log(message="before"))

        async def later():
            await asyncio.sleep(0.2)
            await pub.publish(1, log(message="after"))

        asyncio.create_task(later())
        frames = await collect(stream_events(hub, backend, key, None), 1)
        assert [d["message"] for _, d in parse(frames)] == ["after"]
        await hub.close()

    run(go())


def test_catch_up_beyond_the_limit_reports_a_gap_instead_of_flooding():
    async def go():
        backend = InMemoryStreams()
        hub = RealtimeHub(backend)
        pub = EventPublisher(backend)
        key = job_events_key("cvf:", "J")
        for i in range(30):
            await pub.publish(1, log(message=f"m{i}"))
        frames = await collect(stream_events(hub, backend, key, "0-0", catchup_max=10), 1)
        events = parse(frames)
        assert events[0][0] == "gap"
        assert events[0][1]["fromId"] == "0-0" and events[0][1]["toId"] == await backend.last_id(key)
        await hub.close()

    run(go())


def test_slow_subscriber_gets_a_gap_marker_not_silent_loss():
    async def go():
        backend = InMemoryStreams()
        hub = RealtimeHub(backend, queue_size=5, read_block_ms=50)
        pub = EventPublisher(backend)
        key = job_events_key("cvf:", "J")
        gen = stream_events(hub, backend, key, None, heartbeat_seconds=0.2)
        await gen.__anext__()  # connected
        for i in range(40):  # nobody is reading: the 5-slot queue overflows
            await pub.publish(1, log(message=f"m{i}"))
        await asyncio.sleep(0.3)
        seen = []

        async def drain():
            async for frame in gen:
                seen.append(frame)
                if "event: gap" in frame:
                    return

        await asyncio.wait_for(drain(), 5)
        await gen.aclose()
        gap = next(d for e, d in parse(seen) if e == "gap")
        assert id_key(gap["fromId"]) <= id_key(gap["toId"])
        await hub.close()

    run(go())


def test_publisher_survives_a_dead_backend():
    class Dead(InMemoryStreams):
        async def add(self, *args, **kwargs):
            raise ConnectionError("redis down")

    async def go():
        assert await EventPublisher(Dead()).publish(1, log()) is None

    run(go())


def test_the_stream_ends_with_reauth_when_the_callers_token_expires():
    async def go():
        backend = InMemoryStreams()
        hub = RealtimeHub(backend)
        pub = EventPublisher(backend)
        key = job_events_key("cvf:", "J")
        await pub.publish(1, log(message="before"))
        now = {"t": 1000.0}
        frames = []

        async def pull():
            async for frame in stream_events(
                hub, backend, key, "0-0", heartbeat_seconds=5, expires_at=1002.0, clock=lambda: now["t"],
            ):
                frames.append(frame)
                if len([f for f in frames if not f.startswith(":")]) == 1:
                    now["t"] = 1003.0  # the token runs out after the first event is delivered

        await asyncio.wait_for(pull(), 10)
        events = parse(frames)
        assert len(events) == 2 and events[-1][0] == "reauth"
        assert events[0][1]["message"] == "before"
        # The client resumes from the last event it was sent.
        assert events[-1][1]["lastEventId"] == [f for f in frames if "id: " in f][-1].split("id: ")[1].split("\n")[0]
        await hub.close()

    run(go())


def test_the_wait_is_shortened_so_expiry_is_noticed_between_heartbeats():
    async def go():
        backend = InMemoryStreams()
        hub = RealtimeHub(backend)
        key = job_events_key("cvf:", "J")
        started = asyncio.get_running_loop().time()
        frames = [f async for f in stream_events(
            hub, backend, key, None, heartbeat_seconds=30, expires_at=time_after(0.3),
        )]
        assert any(f.startswith("event: reauth") for f in frames)
        assert asyncio.get_running_loop().time() - started < 5  # not the 30 s heartbeat
        await hub.close()

    run(go())


def time_after(seconds):
    import time

    return time.time() + seconds


def test_a_worker_flood_stays_bounded_and_fast():
    """10k events: the job stream is capped, the card feed only sees meaningful moves,
    every call returns an id, and the whole burst takes well under the API's budget."""
    import time

    async def go():
        backend = InMemoryStreams()
        pub = EventPublisher(backend, stream_maxlen=2000, user_stream_maxlen=500)
        started = time.perf_counter()
        ids = []
        for i in range(10_000):
            ids.append(await pub.publish(7, {
                "jobId": "J", "type": "progress", "event": "tracking.progress", "scope": "tracking",
                "data": {"percent": i / 100.0, "stage": "propagating", "currentFrame": i},
            }))
        elapsed = time.perf_counter() - started
        assert all(ids)
        stored = await backend.range_after(job_events_key("cvf:", "J"), "0-0", 100_000)
        assert len(stored) <= 2000
        cards = await backend.range_after(user_updates_key("cvf:", 7), "0-0", 100_000)
        assert 0 < len(cards) <= 500
        assert elapsed < 5, f"10k events took {elapsed:.2f}s"
        snap = (await pub.progress_snapshots(["J"]))["J"]
        assert snap["currentFrame"] == "9999"

    run(go())


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _stream_mechanics_only(monkeypatch):
    """These tests are about ids, cursors, resume and bounds, so their free-text lines pass the user-view gate untouched
    (the gate has its own tests in test_user_events.py)."""
    for module in ("occiplab_api.realtime.publisher", "occiplab_api.realtime.hub", "occiplab_api.api.v1.realtime"):
        monkeypatch.setattr(f"{module}.for_user", lambda event: dict(event))
