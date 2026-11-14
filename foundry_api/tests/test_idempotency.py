"""A retried start with the same Idempotency-Key must not create a second job."""

import pytest
from fastapi.testclient import TestClient

BODY = {"video_file": "v.mp4", "objects": [], "classes": [{"id": "0", "name": "car"}]}


@pytest.fixture()
def client(fake_container, monkeypatch):
    from foundry_api.main import app
    from foundry_api.services.tracking_service import TrackingService

    async def no_worker(self, *args, **kwargs):  # the worker is not under test
        return None

    monkeypatch.setattr(TrackingService, "start_tracking", no_worker)
    with TestClient(app) as c:
        yield c


def start(client, body=BODY, key="k-1"):
    headers = {"Idempotency-Key": key} if key else {}
    return client.post("/tracking/jobs", json=body, headers=headers)


def test_same_key_and_body_returns_the_same_job(client):
    first = start(client)
    again = start(client)
    assert first.status_code == 200 and again.status_code == 200
    assert again.json()["job_id"] == first.json()["job_id"]


def test_without_a_key_every_request_creates_a_job(client):
    assert start(client, key=None).json()["job_id"] != start(client, key=None).json()["job_id"]


def test_same_key_with_a_different_body_is_refused(client):
    start(client)
    other = {**BODY, "video_file": "other.mp4"}
    assert start(client, other).status_code == 422


def test_different_keys_are_independent(client):
    assert start(client, key="a").json()["job_id"] != start(client, key="b").json()["job_id"]


def test_an_oversized_key_is_refused(client):
    assert start(client, key="x" * 300).status_code == 422
