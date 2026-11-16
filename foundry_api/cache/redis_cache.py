"""Redis implementation of the cache protocol (plan §5.3/§5.4).

Design rules:
- **Pass-through degradation.** Any Redis error (connection refused, timeout,
  server down) is logged once per outage window and swallowed — the caller
  falls back to the table. Redis must never be a hard dependency of the API.
- **Strings only.** Values are JSON strings; no lists/hashes, so
  invalidation stays trivial (a plain ``DEL``).
- **Small pool, short timeouts.** A 2 s socket timeout bounds the worst-case
  added latency when the server is slow or unreachable.
- **No connection at construction.** The client is created lazily on first
  use, so importing this module or building the container never touches the
  network. ``close()`` releases the pool at shutdown.

The server should run with ``maxmemory-policy allkeys-lru`` so a memory cap
evicts cache entries instead of erroring writes (server-side setting, not
enforced here).
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from foundry_api.config import CacheSettings
from foundry_api.config.tunables import get_tunables

logger = logging.getLogger(__name__)

# Log at most one degradation warning per this many seconds, so a sustained
# outage does not flood the log on every cached read.
_DEGRADATION_LOG_INTERVAL_SECONDS = 30.0


class RedisCache:
    """Async Redis-backed JSON cache with pass-through degradation."""

    def __init__(self, settings: CacheSettings) -> None:
        self._settings = settings
        self._client: Any | None = None
        self._last_degradation_log = 0.0
        # True once the first degradation warning has been emitted; subsequent
        # degradations in the same process log at debug (see _note_degradation).
        self._degradation_warned = False

    # -- client management --------------------------------------------------

    def _get_client(self) -> Any:
        """Lazily create the async client (never at import/construction time)."""
        if self._client is None:
            import redis.asyncio as aioredis
            from redis.backoff import NoBackoff
            from redis.retry import Retry

            self._client = aioredis.Redis(
                host=self._settings.host,
                port=self._settings.port,
                db=self._settings.db,
                ssl=self._settings.ssl,
                password=self._settings.password,
                decode_responses=True,
                # Small pool: the cache is a fast side-channel, not the main
                # data path. Bounded timeouts keep a slow/dead server from
                # stalling requests (degradation, not failure).
                max_connections=get_tunables().redis_pool_size,
                socket_connect_timeout=get_tunables().redis_connect_timeout_seconds,
                socket_timeout=get_tunables().redis_socket_timeout_seconds,
                # Fail fast on a dead server: no client-side retry/backoff, so
                # a Redis outage degrades to a single quick connection attempt
                # per op (the table read proceeds) instead of stalling for the
                # default retry budget.
                # redis.asyncio.Redis's stub expects redis.asyncio.retry.Retry;
                # the sync Retry is passed (retries=0, so it is never awaited).
                retry=Retry(NoBackoff(), retries=0),  # type: ignore[arg-type]
            )
        return self._client

    def _note_degradation(self, operation: str, exc: Exception) -> None:
        now = time.monotonic()
        if now - self._last_degradation_log < _DEGRADATION_LOG_INTERVAL_SECONDS:
            return
        self._last_degradation_log = now
        # The first degradation in an outage window is a warning (the operator
        # should know Redis is down); repeats drop to debug so a sustained
        # outage does not flood the log every 30 s. The cache is a pass-through
        # — the table remains authoritative throughout.
        message = (
            "Redis cache %s failed (%s: %s); continuing against the table "
            "(cache is a pass-through, not a dependency)."
        )
        args = (operation, type(exc).__name__, exc)
        if self._degradation_warned:
            logger.debug(message, *args)
        else:
            self._degradation_warned = True
            logger.warning(message, *args)

    # -- Cache protocol -----------------------------------------------------

    async def get_json(self, key: str) -> Any | None:
        try:
            raw = await self._get_client().get(key)
        except Exception as exc:  # noqa: BLE001 - degrade, never fail the request
            self._note_degradation("GET", exc)
            return None
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            # Corrupt value: treat as a miss (the table is authoritative).
            return None

    async def set_json(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        try:
            raw = json.dumps(value)
            if ttl_seconds is not None and ttl_seconds > 0:
                await self._get_client().set(key, raw, ex=int(ttl_seconds))
            else:
                await self._get_client().set(key, raw)
        except Exception as exc:  # noqa: BLE001 - degrade, never fail the request
            self._note_degradation("SET", exc)

    async def delete(self, *keys: str) -> None:
        if not keys:
            return
        try:
            await self._get_client().delete(*keys)
        except Exception as exc:  # noqa: BLE001 - degrade; TTL is the backstop
            self._note_degradation("DEL", exc)

    async def delete_pattern(self, pattern: str) -> None:
        try:
            client = self._get_client()
            # SCAN-based iteration: never use KEYS on a shared server.
            keys: list[str] = []
            async for key in client.scan_iter(match=pattern, count=200):
                keys.append(key)
            if keys:
                await client.delete(*keys)
        except Exception as exc:  # noqa: BLE001 - degrade; TTL is the backstop
            self._note_degradation("DEL pattern", exc)

    async def close(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            except Exception:  # noqa: BLE001 - best-effort shutdown
                pass
            self._client = None


__all__ = ["RedisCache"]
