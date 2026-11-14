"""Cache layer (Stage 2): a thin, optional read-through cache in front of the
table-backed query paths.

Redis is a **cache, never a source of truth** — every cached value is
read-through from the tables and invalidated on write. When the cache is
disabled (``cache.enabled=false``) or unreachable, the ``NullCache`` no-op
path keeps the API fully functional (plan §5).

This package is a leaf (it imports only ``foundry_api.config``) so the
composition root (``config.container``) can import it at module load time
without a circular import through ``foundry_api.services``.
"""

from foundry_api.cache.cache import Cache, NullCache
from foundry_api.cache.redis_cache import RedisCache

__all__ = ["Cache", "NullCache", "RedisCache"]
