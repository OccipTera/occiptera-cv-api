"""Per-process fan-out hub and SSE stream assembly.

One reader task does a single multi-stream ``XREAD BLOCK`` for every stream
that currently has a local subscriber; each subscriber has a bounded queue.
A new connection with ``Last-Event-ID`` is served as: register with the hub,
catch up from the stream, then forward queued events whose id is newer than the
last one sent. Overlap is removed by comparing ids, so a reconnect sees every
event exactly once and in order.

Overload never hides data: if a subscriber's queue overflows the dropped range
is reported as a ``gap`` event so the client can fetch it from ``/logs``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Callable

from occiplab_api.realtime.streams import StreamBackend, StreamEntries, id_key
from occiplab_api.realtime.user_events import for_user

logger = logging.getLogger(__name__)


@dataclass(eq=False)
class Subscriber:
    key: str
    queue: asyncio.Queue
    last_sent: str = "0-0"
    gap_from: str | None = None
    gap_to: str | None = None
    dropped: int = 0
    closed_reason: str | None = None
    wake: asyncio.Event = field(default_factory=asyncio.Event)


class RealtimeHub:
    def __init__(self, backend: StreamBackend, *, queue_size: int = 500, read_block_ms: int = 1000,
                 slow_client_drop_limit: int = 5000) -> None:
        self._backend = backend
        self._queue_size = queue_size
        self._block_ms = read_block_ms
        self._slow_limit = slow_client_drop_limit
        self._subs: dict[str, set[Subscriber]] = {}
        self._pos: dict[str, str] = {}
        self._task: asyncio.Task | None = None
        self._changed = asyncio.Event()

    # -- subscription ------------------------------------------------------------

    async def subscribe(self, key: str) -> Subscriber:
        sub = Subscriber(key=key, queue=asyncio.Queue(maxsize=self._queue_size))
        if key not in self._subs:
            # Start reading at the stream head so nothing after registration is
            # missed; history before it comes from the catch-up read.
            self._pos[key] = await self._backend.last_id(key)
            self._subs[key] = set()
        self._subs[key].add(sub)
        self._ensure_running()
        self._changed.set()
        return sub

    def unsubscribe(self, sub: Subscriber) -> None:
        subs = self._subs.get(sub.key)
        if subs is not None:
            subs.discard(sub)
            if not subs:
                self._subs.pop(sub.key, None)
                self._pos.pop(sub.key, None)
        self._changed.set()

    def _ensure_running(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run(), name="realtime-hub")

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass

    # -- reader ----------------------------------------------------------------------

    async def _run(self) -> None:
        backoff = 0.5
        while self._subs:
            self._changed.clear()
            streams = dict(self._pos)
            try:
                read = asyncio.create_task(self._backend.read(streams, self._block_ms, 200))
                changed = asyncio.create_task(self._changed.wait())
                done, _ = await asyncio.wait({read, changed}, return_when=asyncio.FIRST_COMPLETED)
                if read not in done:
                    read.cancel()
                    try:
                        await read
                    except (asyncio.CancelledError, Exception):  # noqa: BLE001
                        pass
                    continue
                changed.cancel()
                batches = read.result()
                backoff = 0.5
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - Redis down: wait and retry
                logger.warning("Realtime hub read failed (%s: %s)", type(exc).__name__, exc)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 10.0)
                continue
            for key, entries in batches.items():
                if key in self._pos and entries:
                    self._pos[key] = entries[-1][0]
                    self._deliver(key, entries)

    def _deliver(self, key: str, entries: StreamEntries) -> None:
        for sub in list(self._subs.get(key, ())):
            for stream_id, fields in entries:
                if sub.closed_reason:
                    break
                try:
                    sub.queue.put_nowait((stream_id, fields))
                except asyncio.QueueFull:
                    sub.dropped += 1
                    sub.gap_from = sub.gap_from or stream_id
                    sub.gap_to = stream_id
                    if sub.dropped >= self._slow_limit:
                        sub.closed_reason = "slow_client"
            sub.wake.set()


# --------------------------------------------------------------------------
# SSE assembly
# --------------------------------------------------------------------------

def sse_event(event: str, data: object, event_id: str | None = None) -> str:
    lines = []
    if event_id:
        lines.append(f"id: {event_id}")
    lines.append(f"event: {event}")
    lines.append("data: " + json.dumps(data, separators=(",", ":")))
    return "\n".join(lines) + "\n\n"


def _frame(stream_id: str, fields: dict[str, str]) -> str:
    try:
        payload = json.loads(fields.get("d", "{}"))
    except json.JSONDecodeError:
        payload = {}
    payload["id"] = stream_id
    if "event" in payload:
        # A job event written before the gate existed may still hold platform detail: show its user view only.
        payload = for_user(payload)
        if payload is None:
            return ""
        payload["id"] = stream_id
    return sse_event(payload.get("type", "log"), payload, stream_id)


async def stream_events(
    hub: RealtimeHub,
    backend: StreamBackend,
    key: str,
    after_id: str | None,
    *,
    catchup_max: int = 2000,
    heartbeat_seconds: float = 15.0,
    expires_at: float | None = None,
    clock: Callable[[], float] = time.time,
) -> AsyncIterator[str]:
    """Yield SSE frames for ``key`` starting after ``after_id`` (None = only new).

    ``expires_at`` is the caller's token expiry (epoch seconds). When it passes, the
    stream ends with a ``reauth`` event carrying the last event id, so the client
    signs in again and resumes from there instead of holding an expired session open.
    """
    sub = await hub.subscribe(key)
    try:
        if after_id is None:
            last_sent = await backend.last_id(key)
        else:
            last_sent = after_id
            entries = await backend.range_after(key, after_id, catchup_max + 1)
            if len(entries) > catchup_max:
                newest = await backend.last_id(key)
                yield sse_event("gap", {"fromId": after_id, "toId": newest})
                last_sent = newest
            else:
                for stream_id, fields in entries:
                    if frame := _frame(stream_id, fields):
                        yield frame
                    last_sent = stream_id
        sub.last_sent = last_sent
        yield ": connected\n\n"

        while True:
            if expires_at is not None and clock() >= expires_at:
                yield sse_event("reauth", {"lastEventId": last_sent})
                return
            if sub.closed_reason:
                yield sse_event(sub.closed_reason, {"lastEventId": last_sent})
                return
            if sub.gap_from is not None:
                yield sse_event("gap", {"fromId": sub.gap_from, "toId": sub.gap_to})
                sub.gap_from = sub.gap_to = None
            wait = heartbeat_seconds
            if expires_at is not None:
                wait = min(wait, max(0.05, expires_at - clock()))
            try:
                stream_id, fields = await asyncio.wait_for(sub.queue.get(), timeout=wait)
            except asyncio.TimeoutError:
                yield ": ping\n\n"
                continue
            if id_key(stream_id) <= id_key(last_sent):
                continue  # already delivered by the catch-up read
            if frame := _frame(stream_id, fields):
                yield frame
            last_sent = stream_id
    finally:
        hub.unsubscribe(sub)
