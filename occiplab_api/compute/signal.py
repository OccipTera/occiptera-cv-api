"""The pool wake-up: tells a held ``assignments:next`` request that its pool's waiting line changed.

``publish(pool_id)`` is called after every write that adds a row to a pool's line (start, requeue, release). A request
that is holding for work calls ``wait(pool_id, timeout)`` and re-reads the line when it returns, whether it was woken or the
timeout passed, so a lost signal costs only the fallback interval and never a missed run.

The in-process signal wakes requests held by this replica. :class:`RedisPoolSignal` adds a Redis channel so a start handled
by one API replica also wakes a request held by another; if Redis is down it quietly behaves like the in-process one.
"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from typing import Any

logger = logging.getLogger(__name__)

CHANNEL_PREFIX = "compute:pool:"


class PoolSignal:
    """Wakes the requests held in this process."""

    def __init__(self) -> None:
        self._waiters: dict[str, set[asyncio.Event]] = defaultdict(set)

    async def publish(self, pool_id: str) -> None:
        self._wake(pool_id)

    def _wake(self, pool_id: str) -> None:
        for event in list(self._waiters.get(pool_id, ())):
            event.set()

    async def wait(self, pool_id: str, timeout: float) -> bool:
        """True when woken by a publish, False when the timeout passed first."""
        event = asyncio.Event()
        waiters = self._waiters[pool_id]
        waiters.add(event)
        try:
            await asyncio.wait_for(event.wait(), timeout=max(0.0, timeout))
            return True
        except asyncio.TimeoutError:
            return False
        finally:
            waiters.discard(event)
            if not waiters:
                self._waiters.pop(pool_id, None)

    async def close(self) -> None:  # nothing to release
        return None


class RedisPoolSignal(PoolSignal):
    """Also publishes to, and listens on, a Redis channel per pool."""

    def __init__(self, redis_client: Any) -> None:
        super().__init__()
        self._redis = redis_client
        self._listener: asyncio.Task[None] | None = None

    async def publish(self, pool_id: str) -> None:
        self._wake(pool_id)
        try:
            await self._redis.publish(f"{CHANNEL_PREFIX}{pool_id}", "1")
        except Exception:  # noqa: BLE001 - Redis down: this replica still wakes, the others use their fallback re-read
            logger.warning("Could not publish a pool signal", exc_info=True)

    async def wait(self, pool_id: str, timeout: float) -> bool:
        self._ensure_listening()
        return await super().wait(pool_id, timeout)

    def _ensure_listening(self) -> None:
        if self._listener is None or self._listener.done():
            self._listener = asyncio.get_running_loop().create_task(self._listen())

    async def _listen(self) -> None:
        pubsub = self._redis.pubsub()
        try:
            await pubsub.psubscribe(f"{CHANNEL_PREFIX}*")
            while True:
                message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=5.0)
                if message is None:
                    continue
                channel = message.get("channel")
                channel = channel.decode() if isinstance(channel, bytes) else str(channel)
                self._wake(channel.removeprefix(CHANNEL_PREFIX))
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - the next wait starts a new listener; meanwhile the fallback re-read covers it
            logger.warning("The pool signal listener stopped", exc_info=True)
        finally:
            try:
                await pubsub.aclose()
            except Exception:  # noqa: BLE001
                pass

    async def close(self) -> None:
        if self._listener is not None:
            self._listener.cancel()
            self._listener = None


__all__ = ["CHANNEL_PREFIX", "PoolSignal", "RedisPoolSignal"]
