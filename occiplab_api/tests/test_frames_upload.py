"""Tests for the persistent-job-first, Blob-backed video upload lifecycle."""

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(fake_container):
    """Yield (TestClient, container, upload_root)."""
    from pathlib import Path

    from occiplab_api.main import app

    upload_root = Path(fake_container.settings.upload_dir)
    with TestClient(app) as test_client:
        yield test_client, fake_container, upload_root


def _blob(container):
    """The container's blob client (a FakeBlobClient in these tests)."""
    return container.blob_client


def _allocate_job(test_client) -> str:
    response = test_client.post("/api/v1/jobs", json={"classes": []})
    assert response.status_code == 201
    return response.json()["jobId"]


def _store_video_facts(container, job_id, video_file, **facts):
    from occiplab_api.storage import entities

    values = dict(size_bytes=10, width=1280, height=720, fps=50.0, frame_count=700)
    values.update(facts)
    container.video_repo.upsert(entities.video_to_entity(
        video_file, uploaded_at="2026-11-14T00:00:00+00:00", job_ids=[job_id], job_id=job_id,
        status="ready", **values,
    ))


def test_the_workspace_reports_the_facts_the_media_check_stored(client):
    import asyncio

    test_client, container, _ = client
    job_id, video_file = _allocate_job(test_client), "abc123.mp4"
    _store_video_facts(container, job_id, video_file)
    job = container.services["job"].get_live(job_id)
    job.video_file = video_file
    asyncio.run(container.services["job"].persist(job))

    video = test_client.get(f"/api/v1/jobs/{job_id}", params={"include": "video"}).json()["video"]
    assert (video["width"], video["height"], video["fps"], video["frameCount"]) == (1280, 720, 50.0, 700)

    # A video still being checked has no facts yet; a job without a video has no video block at all.
    _store_video_facts(container, job_id, video_file, width=None, height=None, fps=None, frame_count=None)
    pending = test_client.get(f"/api/v1/jobs/{job_id}", params={"include": "video"}).json()["video"]
    assert not pending.get("width")
    other = _allocate_job(test_client)
    assert test_client.get(f"/api/v1/jobs/{other}", params={"include": "video"}).json().get("video") is None
