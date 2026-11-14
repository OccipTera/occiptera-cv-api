"""Cache protocol + the no-op implementation.

The service layer only ever talks to this protocol. ``NullCache`` is the
Stage-1 default (``cache.enabled=false``): every call is a no-op, so the
whole cache code path exists but costs nothing and changes nothing.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Cache(Protocol):
    """A minimal JSON-string cache (plan §5.3).

    All methods are best-effort: implementations must never raise for a
    backend outage — a cache failure degrades to a table read, it must not
    fail the request.
    """

    async def get_json(self, key: str) -> Any | None:
        """Return the cached value for ``key`` or ``None`` on miss/error."""
        ...

    async def set_json(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        """Store ``value`` (JSON-serialized) under ``key`` with an optional TTL."""
        ...

    async def delete(self, *keys: str) -> None:
        """Delete the given keys (no-op when absent)."""
        ...

    async def delete_pattern(self, pattern: str) -> None:
        """Delete every key matching a glob ``pattern`` (e.g. ``job:reannotation:*``)."""
        ...

    async def close(self) -> None:
        """Release backend resources (connection pool)."""
        ...


class NullCache:
    """No-op cache: every method does nothing. The ``cache.enabled=false`` path."""

    async def get_json(self, key: str) -> Any | None:
        return None

    async def set_json(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        return None

    async def delete(self, *keys: str) -> None:
        return None

    async def delete_pattern(self, pattern: str) -> None:
        return None

    async def close(self) -> None:
        return None


__all__ = ["Cache", "NullCache"]
