"""Stream backend port for the realtime module (plan 04 §4.2).

Redis Streams in production; ``InMemoryStreams`` is a faithful, deterministic
stand-in for tests and for running without Redis. Only the operations the
realtime module needs are exposed.

IDs follow Redis: ``<ms>-<seq>`` strings compared numerically per part
(:func:`id_key`).
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Protocol

StreamEntries = list[tuple[str, dict[str, str]]]


def id_key(stream_id: str) -> tuple[int, int]:
    ms, _, seq = stream_id.partition("-")
    return int(ms), int(seq or 0)


class StreamBackend(Protocol):
    async def add(self, key: str, fields: dict[str, str], maxlen: int) -> str: ...

    async def range_after(self, key: str, after_id: str, count: int) -> StreamEntries: ...

    async def range_before(self, key: str, before_id: str | None, count: int) -> StreamEntries: ...

    async def last_id(self, key: str) -> str: ...

    async def first_id(self, key: str) -> str | None: ...

    async def read(self, streams: dict[str, str], block_ms: int, count: int) -> dict[str, StreamEntries]: ...

    async def set_hash(self, key: str, values: dict[str, str]) -> None: ...

    async def get_hashes(self, keys: list[str]) -> list[dict[str, str]]: ...

    async def expire(self, key: str, seconds: int) -> None: ...

    async def ping(self) -> bool: ...


# --------------------------------------------------------------------------
# Redis
# --------------------------------------------------------------------------

class RedisStreams:
    def __init__(self, client: Any) -> None:
        self._r = client

    @classmethod
    def from_settings(
        cls, host: str, port: int, db: int, *, ssl: bool = False, password: str | None = None,
    ) -> "RedisStreams":
        import redis.asyncio as aioredis

        return cls(aioredis.Redis(
            host=host, port=port, db=db, ssl=ssl, password=password, decode_responses=True, max_connections=32,
            socket_connect_timeout=2.0, socket_timeout=None,
        ))

    async def add(self, key, fields, maxlen):
        return await self._r.xadd(key, fields, maxlen=maxlen, approximate=True)

    async def range_after(self, key, after_id, count):
        return await self._r.xrange(key, min=f"({after_id}", max="+", count=count)

    async def range_before(self, key, before_id, count):
        upper = f"({before_id}" if before_id else "+"
        rows = await self._r.xrevrange(key, max=upper, min="-", count=count)
        return list(reversed(rows))

    async def last_id(self, key):
        rows = await self._r.xrevrange(key, count=1)
        return rows[0][0] if rows else "0-0"

    async def first_id(self, key):
        rows = await self._r.xrange(key, count=1)
        return rows[0][0] if rows else None

    async def read(self, streams, block_ms, count):
        result = await self._r.xread(streams, count=count, block=block_ms)
        return {key: entries for key, entries in (result or [])}

    async def set_hash(self, key, values):
        await self._r.hset(key, mapping=values)

    async def get_hashes(self, keys):
        if not keys:
            return []
        pipe = self._r.pipeline()
        for key in keys:
            pipe.hgetall(key)
        return await pipe.execute()

    async def expire(self, key, seconds):
        await self._r.expire(key, seconds)

    async def ping(self):
        try:
            return bool(await self._r.ping())
        except Exception:  # noqa: BLE001
            return False

    async def close(self):
        await self._r.aclose()


# --------------------------------------------------------------------------
# In-memory
# --------------------------------------------------------------------------

class InMemoryStreams:
    """Same ID, trimming and blocking-read semantics as Redis for our subset."""

    def __init__(self) -> None:
        self._streams: dict[str, StreamEntries] = {}
        self._hashes: dict[str, dict[str, str]] = {}
        self._last_ms = 0
        self._last_seq = -1
        self._cond = asyncio.Condition()

    def _next_id(self) -> str:
        ms = max(int(time.time() * 1000), self._last_ms)
        seq = self._last_seq + 1 if ms == self._last_ms else 0
        self._last_ms, self._last_seq = ms, seq
        return f"{ms}-{seq}"

    async def add(self, key, fields, maxlen):
        async with self._cond:
            entries = self._streams.setdefault(key, [])
            stream_id = self._next_id()
            entries.append((stream_id, dict(fields)))
            if maxlen and len(entries) > maxlen:
                del entries[: len(entries) - maxlen]
            self._cond.notify_all()
            return stream_id

    async def range_after(self, key, after_id, count):
        floor = id_key(after_id)
        return [e for e in self._streams.get(key, []) if id_key(e[0]) > floor][:count]

    async def range_before(self, key, before_id, count):
        entries = self._streams.get(key, [])
        if before_id:
            ceiling = id_key(before_id)
            entries = [e for e in entries if id_key(e[0]) < ceiling]
        return entries[-count:]

    async def last_id(self, key):
        entries = self._streams.get(key, [])
        return entries[-1][0] if entries else "0-0"

    async def first_id(self, key):
        entries = self._streams.get(key, [])
        return entries[0][0] if entries else None

    async def read(self, streams, block_ms, count):
        def collect() -> dict[str, StreamEntries]:
            found: dict[str, StreamEntries] = {}
            for key, last in streams.items():
                floor = id_key(last)
                rows = [e for e in self._streams.get(key, []) if id_key(e[0]) > floor][:count]
                if rows:
                    found[key] = rows
            return found

        async with self._cond:
            found = collect()
            if found or block_ms <= 0:
                return found
            try:
                await asyncio.wait_for(self._cond.wait(), timeout=block_ms / 1000)
            except asyncio.TimeoutError:
                return {}
            return collect()

    async def set_hash(self, key, values):
        self._hashes.setdefault(key, {}).update(values)

    async def get_hashes(self, keys):
        return [dict(self._hashes.get(k, {})) for k in keys]

    async def expire(self, key, seconds):
        return None

    async def ping(self):
        return True
