"""Parts of the job workspace that run at the same time share one read of the objects table."""

import asyncio

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(fake_container):
    from occiplab_api.main import app

    with TestClient(app) as test_client:
        yield test_client, fake_container


def test_objects_and_workflow_read_the_objects_once_even_when_the_read_is_slow(client, monkeypatch):
    test_client, container = client
    job_id = test_client.post("/api/v1/jobs", json={"classes": []}).json()["jobId"]
    service = container.services["objects"]
    original = service.list
    calls = []

    async def slow_list(job):
        calls.append(job)
        await asyncio.sleep(0.2)  # long enough that the workflow part arrives while the first read is still running
        return await original(job)

    monkeypatch.setattr(service, "list", slow_list)
    response = test_client.get(f"/api/v1/jobs/{job_id}", params={"include": "objects,workflow"})
    assert response.status_code == 200
    assert len(calls) == 1
