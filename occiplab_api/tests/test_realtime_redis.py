"""The realtime guarantees against a real Redis (skipped when none is running)."""

import asyncio
import json
import socket
import uuid

import pytest

from occiplab_api.realtime.hub import RealtimeHub, stream_events
from occiplab_api.realtime.publisher import EventPublisher, job_events_key
from occiplab_api.realtime.streams import RedisStreams, id_key

HOST, PORT = "127.0.0.1", 6379


def _reachable() -> bool:
    try:
        with socket.create_connection((HOST, PORT), timeout=0.5):
            return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(not _reachable(), reason="Redis is not reachable on 127.0.0.1:6379")


def run(coro):
    return asyncio.run(coro)


def events_of(frames):
    out = []
    for frame in frames:
        if frame.startswith(":"):
            continue
        data = dict(line.split(": ", 1) for line in frame.strip().split("\n"))
        out.append((data["event"], json.loads(data["data"])))
    return out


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


def test_reconnect_receives_exactly_the_missed_events_on_real_redis():
    async def go():
        backend = RedisStreams.from_settings(HOST, PORT, 15)
        prefix = f"test{uuid.uuid4().hex[:8]}:"
        pub = EventPublisher(backend, key_prefix=prefix, stream_maxlen=50000)
        hub = RealtimeHub(backend, read_block_ms=200)
        key = job_events_key(prefix, "J")
        try:
            for i in range(200):
                await pub.publish(1, {"jobId": "J", "type": "log", "message": f"line {i}"})
            first = events_of(await collect(stream_events(hub, backend, key, "0-0", catchup_max=500), 50))
            last_id = first[-1][1]["id"]

            for i in range(200, 1200):
                await pub.publish(1, {"jobId": "J", "type": "log", "message": f"line {i}"})

            resumed = events_of(await collect(stream_events(hub, backend, key, last_id, catchup_max=5000), 1150))
            assert [d["message"] for _, d in resumed] == [f"line {i}" for i in range(50, 1200)]
            ids = [id_key(d["id"]) for _, d in resumed]
            assert ids == sorted(set(ids))
        finally:
            await hub.close()
            for suffix in ("job:J:events", "job:J:progress", "user:1:job-updates"):
                await backend._r.delete(prefix + suffix)
            await backend.close()

    run(go())


def test_live_events_flow_through_the_hub_on_real_redis():
    async def go():
        backend = RedisStreams.from_settings(HOST, PORT, 15)
        prefix = f"test{uuid.uuid4().hex[:8]}:"
        pub = EventPublisher(backend, key_prefix=prefix)
        hub = RealtimeHub(backend, read_block_ms=200)
        key = job_events_key(prefix, "J")
        try:
            async def later():
                await asyncio.sleep(0.3)
                for i in range(5):
                    await pub.publish(1, {"jobId": "J", "type": "log", "message": f"live {i}"})

            task = asyncio.create_task(later())
            frames = await collect(stream_events(hub, backend, key, None), 5)
            await task
            assert [d["message"] for _, d in events_of(frames)] == [f"live {i}" for i in range(5)]
        finally:
            await hub.close()
            await backend._r.delete(key, prefix + "user:1:job-updates", prefix + "job:J:progress")
            await backend.close()

    run(go())


def test_snapshot_and_card_stream_on_real_redis():
    async def go():
        backend = RedisStreams.from_settings(HOST, PORT, 15)
        prefix = f"test{uuid.uuid4().hex[:8]}:"
        pub = EventPublisher(backend, key_prefix=prefix)
        try:
            await pub.publish(9, {"jobId": "J", "type": "progress", "data": {"percent": 33.0, "stage": "propagating"}})
            snap = (await pub.progress_snapshots(["J"]))["J"]
            assert snap["percent"] == "33.0" and snap["stage"] == "propagating"
        finally:
            await backend._r.delete(prefix + "job:J:events", prefix + "job:J:progress", prefix + "user:9:job-updates")
            await backend.close()

    run(go())


@pytest.fixture(autouse=True)
def _stream_mechanics_only(monkeypatch):
    """These tests are about ids, resume and delivery on a real Redis, so their free-text lines pass the user-view gate
    untouched (the gate has its own tests in test_user_events.py)."""
    for module in ("occiplab_api.realtime.publisher", "occiplab_api.realtime.hub", "occiplab_api.api.v1.realtime"):
        monkeypatch.setattr(f"{module}.for_user", lambda event: dict(event))
