"""Signed links for a run's blobs, and the cap on how many a run may ask for.

A read link grants read on one blob; a write link grants create and write on one blob; nothing grants delete or list. Links
last 30 minutes, are HTTPS in the cloud (the blob client decides that from the account URL) and are signed locally with the
cached user-delegation key (or the account key on Azurite), so 500 links cost milliseconds and no storage call. The host is the
connector-facing blob address, which is not the browser-facing one.

The per-run count lives in Redis (or memory without it), never on the run row: that row is rewritten by every heartbeat
under an ETag, and a second writer would turn heartbeats into retries.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlsplit, urlunsplit

LINK_LIFETIME_SECONDS = 30 * 60
MAX_LINKS_PER_RUN = 20_000
COUNTER_TTL_SECONDS = 24 * 3600  # longer than any run (the longest descriptor is 12 hours)


class LinkLimitReached(Exception):
    """A run asked for more links than the runaway guard allows (HTTP 429)."""


class MemoryLinkCounter:
    def __init__(self) -> None:
        self._counts: dict[str, int] = {}

    async def add(self, key: str, amount: int) -> int:
        self._counts[key] = self._counts.get(key, 0) + amount
        return self._counts[key]


class RedisLinkCounter:
    def __init__(self, redis_client: Any) -> None:
        self._redis = redis_client

    async def add(self, key: str, amount: int) -> int:
        name = f"compute:links:{key}"
        total = int(await self._redis.incrby(name, amount))
        if total == amount:  # first use: bound the key's life
            await self._redis.expire(name, COUNTER_TTL_SECONDS)
        return total


def rehost(url: str, base: str) -> str:
    """The same signed URL on another host. The signature covers the account name in the path and the query, never the host."""
    if not base:
        return url
    target, current = urlsplit(base), urlsplit(url)
    if not (target.scheme and target.netloc):
        return url
    return urlunsplit((target.scheme, target.netloc, current.path, current.query, current.fragment))


class LinkIssuer:
    def __init__(self, blob_client: Any, connector_base_url: str, counter: Any = None,
                 *, max_links: int = MAX_LINKS_PER_RUN, lifetime_seconds: int = LINK_LIFETIME_SECONDS) -> None:
        self._blob = blob_client
        self._base = connector_base_url.rstrip("/")
        self._counter = counter or MemoryLinkCounter()
        self._max = max_links
        self._lifetime = lifetime_seconds

    async def sign(self, run_key: str, container: str, names: list[str], mode: str) -> tuple[dict[str, str], str]:
        """``({name: url}, expiresAt)``. Counts the links first, so a run that loops is stopped before it is served."""
        if mode not in ("read", "write"):
            raise ValueError(mode)
        total = await self._counter.add(run_key, len(names))
        if total > self._max:
            raise LinkLimitReached()

        def make(name: str) -> str:
            if mode == "read":
                url = self._blob.generate_download_sas(container, name, self._lifetime, internal=True)
            else:
                url = self._blob.generate_upload_sas(container, name, self._lifetime)
            return rehost(url, self._base)

        links = await asyncio.to_thread(lambda: {name: make(name) for name in names})
        expires = datetime.now(timezone.utc) + timedelta(seconds=self._lifetime)
        return links, expires.isoformat()


__all__ = [
    "COUNTER_TTL_SECONDS", "LINK_LIFETIME_SECONDS", "LinkIssuer", "LinkLimitReached", "MAX_LINKS_PER_RUN",
    "MemoryLinkCounter", "RedisLinkCounter", "rehost",
]
