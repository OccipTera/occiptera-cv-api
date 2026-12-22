"""Cache layer (Stage 2): a thin, optional read-through cache in front of the
table-backed query paths.

Redis is a **cache, never a source of truth** — every cached value is
read-through from the tables and invalidated on write. When the cache is
disabled (``cache.enabled=false``) or unreachable, the ``NullCache`` no-op
path keeps the API fully functional.

This package is a leaf (it imports only ``occiplab_api.config``) so the
composition root (``config.container``) can import it at module load time
without a circular import through ``occiplab_api.services``.
"""

from occiplab_api.cache.cache import Cache, NullCache
from occiplab_api.cache.redis_cache import RedisCache

__all__ = ["Cache", "NullCache", "RedisCache"]
