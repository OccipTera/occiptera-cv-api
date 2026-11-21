"""The server-side blob copy: a copy that reports success at once is not polled again, and a
copy that reports pending is polled until it settles (``BlobClient.copy``)."""

from __future__ import annotations

from foundry_api.blob.client import BlobClient
from foundry_api.config import BlobSettings


def _client(monkeypatch) -> BlobClient:
    """A BlobClient whose container handles are stubs: no account, no network, no polling delay."""
    settings = BlobSettings(
        account_url="http://azurite:10000/devstoreaccount1",
        public_account_url="",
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
        retry_max_attempts=1,
        retry_backoff_seconds=0.0,
    )
    client = BlobClient.__new__(BlobClient)
    client._settings = settings
    client._retry_max, client._retry_backoff = 1, 0.0
    # The poll loop sleeps 0.5 s between asks; the test must not wait that long.
    monkeypatch.setattr("foundry_api.blob.client.time.sleep", lambda seconds: None)
    return client


class _StubBlob:
    def __init__(self, name: str, copy_result: dict, poll: list | None) -> None:
        self.name = name
        self.url = f"http://azurite:10000/devstoreaccount1/stub/{name}"
        self._copy_result = copy_result
        self._poll = poll
        self.poll_count = 0

    def start_copy_from_url(self, url: str) -> dict:
        return self._copy_result

    def get_blob_properties(self):
        if self._poll is None:
            raise AssertionError(f"get_blob_properties was polled for {self.name}, but the copy already said success")
        self.poll_count += 1
        if self._poll:
            status = self._poll.pop(0)
        else:
            status = "success"
        return type("Props", (), {"copy": type("Copy", (), {"status": status})()})


def _wire(client: BlobClient, src: _StubBlob, dest: _StubBlob) -> None:
    class Container:
        def get_blob_client(self, key: str):
            return src if key == "src.txt" else dest

    client._containers = {"a": Container(), "b": Container()}


def test_a_copy_that_reports_success_at_once_is_not_polled(monkeypatch):
    client = _client(monkeypatch)
    src = _StubBlob("src.txt", {}, None)
    dest = _StubBlob("dest.txt", {"copy_status": "success"}, None)  # the answer comes from the dest blob
    _wire(client, src, dest)
    client.copy("a", "src.txt", "b", "dest.txt")
    assert dest.poll_count == 0


def test_a_copy_that_reports_pending_is_polled_until_it_settles(monkeypatch):
    client = _client(monkeypatch)
    src = _StubBlob("src.txt", {}, None)
    dest = _StubBlob("dest.txt", {"copy_status": "pending"}, ["pending", "pending", "success"])
    _wire(client, src, dest)
    client.copy("a", "src.txt", "b", "dest.txt")
    assert dest.poll_count == 3
