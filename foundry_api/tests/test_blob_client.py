"""Unit tests for the real BlobClient's pure helpers (no Azurite required).

Covers the presigned-URL host rewrite: inside Docker the API mints SAS URLs
against the internal store host (e.g. ``azurite``), which the browser cannot
resolve. ``_public_url`` swaps only the ``scheme://host[:port]`` prefix to the
browser-reachable public host, leaving the account-name path and the SAS query
(which the signature depends on) untouched.
"""

from foundry_api.blob.client import BlobClient
from foundry_api.config import BlobSettings


def _settings(public: str) -> BlobSettings:
    return BlobSettings(
        account_url="http://azurite:10000/devstoreaccount1",
        public_account_url=public,
        account_key="devkey",
        connection_string=(
            "DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;"
            "AccountKey=devkey;BlobEndpoint=http://azurite:10000/devstoreaccount1;"
        ),
        video_container="videos",
        dataset_container="datasets",
        training_container="training",
        logs_container="job-logs",
        signed_url_ttl_seconds=3600,
        staging_max_age_hours=24,
        cors_origins=("http://localhost:5173",),
        retry_max_attempts=3,
        retry_backoff_seconds=0.1,
    )


def test_public_url_rewrites_host_keeps_path_and_query():
    client = BlobClient(_settings("http://127.0.0.1:10000/devstoreaccount1"))
    url = "http://azurite:10000/devstoreaccount1/videos/videos/a.mp4?se=1&sig=abc"
    assert client._public_url(url) == (
        "http://127.0.0.1:10000/devstoreaccount1/videos/videos/a.mp4?se=1&sig=abc"
    )


def test_public_url_noop_when_same_host():
    client = BlobClient(_settings("http://azurite:10000/devstoreaccount1"))
    url = "http://azurite:10000/devstoreaccount1/videos/videos/a.mp4?sig=abc"
    assert client._public_url(url) == url


def test_public_url_noop_when_public_unset():
    client = BlobClient(_settings(""))
    url = "http://azurite:10000/devstoreaccount1/videos/videos/a.mp4?sig=abc"
    assert client._public_url(url) == url


def test_public_url_preserves_nested_key_and_full_query():
    client = BlobClient(_settings("https://blob.example.com"))
    url = (
        "http://azurite:10000/devstoreaccount1/datasets/j1/masks/0001.png"
        "?se=2026-01-01T00%3A00%3A00Z&sp=r&sv=2025-05-05&sr=b&sig=xyz%3D"
    )
    assert client._public_url(url) == (
        "https://blob.example.com/devstoreaccount1/datasets/j1/masks/0001.png"
        "?se=2026-01-01T00%3A00%3A00Z&sp=r&sv=2025-05-05&sr=b&sig=xyz%3D"
    )


def test_pinned_download_refuses_a_changed_file(tmp_path):
    """Plan 07 section 4.3: a worker downloading with the validated ETag must not get swapped bytes."""
    import pytest

    from foundry_api.blob.client import BlobModifiedError
    from foundry_api.tests.fakes.blob import FakeBlobClient

    blob = FakeBlobClient(tmp_path / "blob")
    blob.upload_bytes(b"validated", "videos", "1/a.mp4")
    pinned = blob.get_properties("videos", "1/a.mp4")["etag"]

    assert blob.download("videos", "1/a.mp4", tmp_path / "ok.mp4", etag=pinned) == len(b"validated")
    blob.upload_bytes(b"swapped-with-other-bytes", "videos", "1/a.mp4")
    with pytest.raises(BlobModifiedError):
        blob.download("videos", "1/a.mp4", tmp_path / "bad.mp4", etag=pinned)
    # No etag = unconditional (videos uploaded before checks existed).
    assert blob.download("videos", "1/a.mp4", tmp_path / "any.mp4") > 0


def test_a_lock_has_one_holder_until_released(tmp_path):
    from foundry_api.tests.fakes.blob import FakeBlobClient

    blob = FakeBlobClient(tmp_path)
    first = blob.acquire_lock("job-requests", "locks/reconciler", 30)
    assert first and blob.acquire_lock("job-requests", "locks/reconciler", 30) is None
    assert blob.renew_lock("job-requests", "locks/reconciler", first) is True
    assert blob.renew_lock("job-requests", "locks/reconciler", "someone-else") is False
    blob.release_lock("job-requests", "locks/reconciler", first)
    assert blob.acquire_lock("job-requests", "locks/reconciler", 30)


def test_user_delegation_key_is_reused_until_it_cannot_cover_the_link():
    """A job list mints a link per card; the key is fetched once, not once per link."""
    from datetime import datetime, timedelta, timezone

    from foundry_api.blob.client import BlobClient

    calls = []

    class Service:
        def get_user_delegation_key(self, key_start_time, key_expiry_time):
            calls.append(key_expiry_time)
            return object()

    client = BlobClient.__new__(BlobClient)
    client._service_client = Service()
    client._retry_max, client._retry_backoff = 0, 0.0
    now = datetime.now(timezone.utc)
    first = client._delegation_key(now + timedelta(minutes=15))
    assert client._delegation_key(now + timedelta(minutes=16)) is first
    assert len(calls) == 1
    # A link that outlives the cached key needs a new one.
    client._delegation_key(now + timedelta(hours=3))
    assert len(calls) == 2
