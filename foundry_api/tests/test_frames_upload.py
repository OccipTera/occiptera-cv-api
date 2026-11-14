"""Tests for the persistent-job-first, Blob-backed video upload lifecycle."""

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(fake_container):
    """Yield (TestClient, container, upload_root)."""
    from pathlib import Path
    from foundry_api.main import app

    upload_root = Path(fake_container.settings.upload_dir)
    with TestClient(app) as test_client:
        yield test_client, fake_container, upload_root


def _blob(container):
    """The container's blob client (a FakeBlobClient in these tests)."""
    return container.blob_client


def _allocate_job(test_client) -> str:
    response = test_client.post("/tracking/jobs/allocate-id")
    assert response.status_code == 200
    return response.json()["jobId"]


def test_tracking_job_persists_blob_dataset_reference_not_api_path(client, monkeypatch):
    test_client, container, upload_root = client
    job_id = _allocate_job(test_client)
    job = container.services["job"].get_live(job_id)
    job.video_file = "video-guid.mp4"
    import asyncio

    asyncio.run(container.services["job"].persist(job))
    async def no_op_dispatch(*_args):
        return None

    monkeypatch.setattr(
        container.services["tracking"], "start_tracking", no_op_dispatch
    )
    response = test_client.post(
        "/tracking/jobs",
        json={"job_id": job_id, "objects": [], "modelId": "base_plus"},
    )

    assert response.status_code == 200
    assert response.json()["output_dir"] == (
        f"blob://{container.settings.blob.dataset_container}/{job_id}/"
    )
    assert not (upload_root / "tracking" / job_id).exists()


def _store_video_facts(container, job_id, video_file, **facts):
    from foundry_api.storage import entities

    values = dict(size_bytes=10, width=1280, height=720, fps=50.0, frame_count=700)
    values.update(facts)
    container.video_repo.upsert(entities.video_to_entity(
        video_file, uploaded_at="2026-11-14T00:00:00+00:00", job_ids=[job_id], job_id=job_id,
        status="ready", **values,
    ))


def test_metadata_endpoint_answers_from_what_the_media_check_stored(client):
    test_client, container, _ = client
    job_id, video_file = _allocate_job(test_client), "abc123.mp4"
    _store_video_facts(container, job_id, video_file)

    response = test_client.get(f"/frames/metadata/{job_id}/{video_file}")
    assert response.status_code == 200
    assert response.json() == {"width": 1280, "height": 720, "fps": 50.0, "frame_count": 700}

    # Nothing is downloaded or decoded to answer it.
    svc = container.services["video"]
    with pytest.raises(ValueError):
        svc.get_metadata(job_id, "../clip.mp4")
    with pytest.raises(ValueError):
        svc.get_metadata("../outside", video_file)


def test_metadata_endpoint_is_404_when_nothing_is_stored_or_it_belongs_to_another_job(client):
    test_client, container, _ = client
    job_id, other_job = _allocate_job(test_client), _allocate_job(test_client)
    assert test_client.get(f"/frames/metadata/{job_id}/missing.mp4").status_code == 404
    # A row still being checked has no facts yet.
    _store_video_facts(container, job_id, "pending.mp4", width=None, height=None, fps=None, frame_count=None)
    assert test_client.get(f"/frames/metadata/{job_id}/pending.mp4").status_code == 404
    # The row belongs to a different job.
    _store_video_facts(container, other_job, "theirs.mp4")
    assert test_client.get(f"/frames/metadata/{job_id}/theirs.mp4").status_code == 404
