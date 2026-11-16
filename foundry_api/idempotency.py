"""Idempotency keys for commands that start work (plan 03 / plan 05).

A client that retries a request after a timeout sends the same
``Idempotency-Key``. The first request records ``key -> job id`` (plus a
fingerprint of the body); a repeat with the same body returns that job instead
of creating a second one, and a repeat with a different body is refused.

Records are small blobs under ``idempotency/{user}/{hash}.json`` in the
job-requests container. Within one API process a lock per key also stops two
simultaneous first requests; across replicas a tiny race remains, which the
job-already-running check still catches in the common double-click case.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from typing import Any

from fastapi import HTTPException

MAX_KEY_LENGTH = 200
_locks: dict[str, asyncio.Lock] = {}


def fingerprint(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _blob_key(user_id: int, key: str) -> str:
    return f"idempotency/{user_id}/{hashlib.sha256(key.encode()).hexdigest()}.json"


def validate_key(raw: str | None) -> str | None:
    if raw is None or not raw.strip():
        return None
    raw = raw.strip()
    if len(raw) > MAX_KEY_LENGTH or not raw.isprintable():
        raise HTTPException(status_code=422, detail="Idempotency-Key is invalid.")
    return raw


class IdempotencyStore:
    def __init__(self, blob, container: str) -> None:
        self._blob, self._container = blob, container

    def lock(self, user_id: int, key: str) -> asyncio.Lock:
        return _locks.setdefault(_blob_key(user_id, key), asyncio.Lock())

    async def lookup(self, user_id: int, key: str, body_fingerprint: str) -> str | None:
        """The job id recorded for this key, or None. A different body is a 422."""
        blob_key = _blob_key(user_id, key)
        try:
            data = await asyncio.to_thread(self._blob.download_bytes, self._container, blob_key)
        except FileNotFoundError:
            return None
        record = json.loads(data)
        if record.get("fingerprint") != body_fingerprint:
            raise HTTPException(
                status_code=422,
                detail="This Idempotency-Key was already used with a different request.",
            )
        return str(record["jobId"])

    async def remember(self, user_id: int, key: str, body_fingerprint: str, job_id: str) -> None:
        payload = json.dumps({"fingerprint": body_fingerprint, "jobId": job_id}).encode()
        await asyncio.to_thread(
            self._blob.upload_bytes, payload, self._container, _blob_key(user_id, key), "application/json"
        )
