"""Validation coverage for the canonical presigned video-upload endpoint."""

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(fake_container):
    from foundry_api.main import app

    with TestClient(app) as test_client:
        yield test_client, fake_container


def _allocate_job(test_client) -> str:
    response = test_client.post("/tracking/jobs/allocate-id")
    assert response.status_code == 200
    return response.json()["jobId"]


def _upload_session(test_client, filename: str, size: int, job_id: str | None = None):
    # The caller must own the job (S1): allocate one unless a job is given.
    if job_id is None:
        job_id = _allocate_job(test_client)
    return test_client.post(
        "/frames/upload-session",
        json={"filename": filename, "sizeBytes": size, "jobId": job_id},
    )


def test_rejects_non_video_extension(client):
    test_client, _container = client
    response = _upload_session(test_client, "notes.txt", 11)
    assert response.status_code == 415
    assert "Unsupported video type" in response.json()["detail"]
    assert ".mp4" in response.json()["detail"]


def test_rejects_extensionless_file(client):
    test_client, _container = client
    response = _upload_session(test_client, "noextension", 4)
    assert response.status_code == 415


def test_rejects_oversized_video_with_tiny_cap(client):
    test_client, container = client
    original = container.settings.max_video_upload_bytes
    object.__setattr__(container.settings, "max_video_upload_bytes", 10)
    try:
        response = _upload_session(test_client, "clip.mp4", 16)
        assert response.status_code == 413
        assert "too large" in response.json()["detail"]
        assert "10" in response.json()["detail"]
    finally:
        object.__setattr__(container.settings, "max_video_upload_bytes", original)


@pytest.mark.parametrize("filename", ["clip.mp4", "clip.webm", "clip.mov", "CLIP.MP4"])
def test_accepts_allowed_extension_after_job_persisted(client, filename):
    test_client, _container = client
    job_id = _allocate_job(test_client)
    response = _upload_session(test_client, filename, 16, job_id)
    assert response.status_code == 200, response.text
    assert response.json()["jobId"] == job_id
    assert response.json()["videoId"].lower().endswith(filename.rsplit(".", 1)[-1].lower())
