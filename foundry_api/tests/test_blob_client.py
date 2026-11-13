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
