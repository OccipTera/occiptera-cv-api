"""Q1: unit tests for occiplab_api.idempotency (key validation + the blob store).

The store is exercised against a small in-memory blob fake so no Azurite is
needed. Coroutines are driven with ``asyncio.run`` (no pytest-asyncio here).
"""

import asyncio

import pytest
from fastapi import HTTPException

from occiplab_api.idempotency import (
    MAX_KEY_LENGTH,
    IdempotencyStore,
    fingerprint,
    validate_key,
)


class _FakeBlob:
    """In-memory stand-in for the blob client's upload/download_bytes."""

    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    def upload_bytes(self, data, container, key, content_type=None):
        self.blobs[(container, key)] = data
        return len(data)

    def download_bytes(self, container, key):
        try:
            return self.blobs[(container, key)]
        except KeyError:
            raise FileNotFoundError(f"no blob {container}/{key}") from None


def _store() -> tuple[IdempotencyStore, _FakeBlob]:
    blob = _FakeBlob()
    return IdempotencyStore(blob, "job-requests"), blob


def test_validate_key_returns_none_for_missing_or_blank():
    assert validate_key(None) is None
    assert validate_key("") is None
    assert validate_key("   ") is None


def test_validate_key_strips_whitespace_and_returns_the_key():
    assert validate_key("  abc-123  ") == "abc-123"


def test_validate_key_refuses_an_oversized_key_with_422():
    with pytest.raises(HTTPException) as exc:
        validate_key("x" * (MAX_KEY_LENGTH + 1))
    assert exc.value.status_code == 422


def test_validate_key_refuses_non_printable_key_with_422():
    with pytest.raises(HTTPException) as exc:
        validate_key("abc\n123")
    assert exc.value.status_code == 422


def test_fingerprint_is_stable_for_equal_payloads_and_differs_for_different_ones():
    assert fingerprint({"a": 1, "b": 2}) == fingerprint({"b": 2, "a": 1})
    assert fingerprint({"a": 1}) != fingerprint({"a": 2})


def test_same_key_and_same_body_returns_the_stored_job_id():
    store, _ = _store()
    fp = fingerprint({"jobId": "1001", "modelId": "m"})
    asyncio.run(store.remember(7, "k1", fp, "job-run-1"))
    assert asyncio.run(store.lookup(7, "k1", fp)) == "job-run-1"


def test_same_key_with_a_different_body_is_refused_with_422():
    store, _ = _store()
    asyncio.run(store.remember(7, "k1", fingerprint({"m": 1}), "job-run-1"))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(store.lookup(7, "k1", fingerprint({"m": 2})))
    assert exc.value.status_code == 422


def test_a_different_key_runs_again_by_returning_none():
    store, _ = _store()
    fp = fingerprint({"jobId": "1001", "modelId": "m"})
    asyncio.run(store.remember(7, "k1", fp, "job-run-1"))
    # A fresh key has no record, so the caller starts a new run.
    assert asyncio.run(store.lookup(7, "k2", fp)) is None


def test_after_a_failed_first_attempt_the_key_is_still_free():
    # remember() is only called after a successful start, so a failed first
    # attempt leaves no record: the same key may be retried.
    store, _ = _store()
    fp = fingerprint({"jobId": "1001", "modelId": "m"})
    assert asyncio.run(store.lookup(7, "k1", fp)) is None


def test_records_are_scoped_per_user():
    store, _ = _store()
    fp = fingerprint({"jobId": "1001", "modelId": "m"})
    asyncio.run(store.remember(7, "k1", fp, "job-run-1"))
    # Another user with the same key has no record.
    assert asyncio.run(store.lookup(8, "k1", fp)) is None
