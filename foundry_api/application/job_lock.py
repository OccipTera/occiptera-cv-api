"""Serialise writers of one job's annotations (plan 06).

``PUT /annotations`` checks ``If-Match`` against the current state and then writes
several rows. Two saves racing between that check and the writes could both pass
it and the second would silently overwrite the first. A short exclusive lock per
job closes that window: an in-process lock for one API replica, and a blob lease
so replicas exclude each other too.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import defaultdict
from typing import Any, AsyncIterator

logger = logging.getLogger(__name__)

LOCK_SECONDS = 30
_local: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)


class JobBusy(Exception):
    """Another save of this job is in progress and did not finish in time."""


@contextlib.asynccontextmanager
async def job_write_lock(
    blob: Any | None, container: str, job_id: str, *, wait_seconds: float = 5.0
) -> AsyncIterator[None]:
    """Hold the job's write lock for the ``async with`` body."""
    local = _local[job_id]
    try:
        await asyncio.wait_for(local.acquire(), wait_seconds)
    except asyncio.TimeoutError as exc:
        raise JobBusy(job_id) from exc
    lease: str | None = None
    key = f"locks/job-{job_id}"
    try:
        if blob is not None and hasattr(blob, "acquire_lock"):
            deadline = time.monotonic() + wait_seconds
            while True:
                lease = await asyncio.to_thread(blob.acquire_lock, container, key, LOCK_SECONDS)
                if lease is not None:
                    break
                if time.monotonic() >= deadline:
                    raise JobBusy(job_id)
                await asyncio.sleep(0.1)
        yield
    finally:
        if lease is not None and blob is not None:
            await asyncio.to_thread(blob.release_lock, container, key, lease)
        local.release()
        if not local.locked() and not local._waiters:  # drop idle entries
            _local.pop(job_id, None)
