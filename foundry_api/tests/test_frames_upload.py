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


def test_job_is_persisted_before_blob_upload_and_completed(client, monkeypatch):
    test_client, container, _upload_root = client
    from foundry_api.blob import keys
    from foundry_api.storage import entities

    job_id = _allocate_job(test_client)
    row = container.job_repo.get(job_id)
    assert row is not None
    assert entities.job_from_entity(row).draft is True

    session = test_client.post(
        "/frames/upload-session",
        json={"filename": "clip.mp4", "sizeBytes": 11, "jobId": job_id},
    )
    assert session.status_code == 200
    video_id = session.json()["videoId"]
    payload = b"video-bytes"
    _blob(container).upload_bytes(
        payload,
        container.settings.blob.video_container,
        keys.video_key(job_id, video_id),
    )

    import foundry_api.services.video_service as video_service_module

    class Capture:
        values = {
            video_service_module.cv2.CAP_PROP_FPS: 25.0,
            video_service_module.cv2.CAP_PROP_FRAME_COUNT: 350,
            video_service_module.cv2.CAP_PROP_FRAME_WIDTH: 1920,
            video_service_module.cv2.CAP_PROP_FRAME_HEIGHT: 1080,
        }

        def __init__(self, _path):
            pass

        def isOpened(self):
            return True

        def get(self, prop):
            return self.values[prop]

        def release(self):
            pass

    monkeypatch.setattr(video_service_module.cv2, "VideoCapture", Capture)
    response = test_client.post(f"/frames/upload/{video_id}/complete")
    assert response.status_code == 200
    completed = response.json()
    assert completed["jobId"] == job_id
    assert completed["fileName"] == video_id
    assert (completed["width"], completed["height"], completed["fps"], completed["frame_count"]) == (
        1920, 1080, 25.0, 350
    )
    assert entities.job_from_entity(container.job_repo.get(job_id)).video_file == video_id
    assert _blob(container).download_bytes(
        container.settings.blob.video_container, keys.video_key(job_id, video_id)
    ) == payload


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


def test_metadata_endpoint_reads_from_staged_blob(client, monkeypatch):
    test_client, container, _upload_root = client
    from foundry_api.blob import keys

    # Seed a job-anchored blob (the metadata endpoint stages it locally).
    job_id, video_file = _allocate_job(test_client), "abc123.mp4"
    _blob(container).upload_bytes(
        b"video-bytes",
        container.settings.blob.video_container,
        keys.video_key(job_id, video_file),
    )

    import foundry_api.services.video_service as video_service_module

    class Capture:
        def __init__(self, _path):
            pass

        def isOpened(self):
            return True

        def get(self, prop):
            return {
                video_service_module.cv2.CAP_PROP_FPS: 50.0,
                video_service_module.cv2.CAP_PROP_FRAME_COUNT: 700,
                video_service_module.cv2.CAP_PROP_FRAME_WIDTH: 1280,
                video_service_module.cv2.CAP_PROP_FRAME_HEIGHT: 720,
            }[prop]

        def release(self):
            pass

    monkeypatch.setattr(video_service_module.cv2, "VideoCapture", Capture)
    response = test_client.get(f"/frames/metadata/{job_id}/{video_file}")

    assert response.status_code == 200
    assert response.json() == {
        "width": 1280,
        "height": 720,
        "fps": 50.0,
        "frame_count": 700,
    }
    # Traversal is rejected by the service (400).
    svc = container.services["video"]
    with pytest.raises(ValueError):
        svc.get_metadata(job_id, "../clip.mp4")
    with pytest.raises(ValueError):
        svc.get_metadata("../outside", video_file)
    with pytest.raises(ValueError):
        container.staging.stage_video("../outside", video_file)


def test_metadata_endpoint_rejects_unreadable_video(client, monkeypatch):
    test_client, container, _upload_root = client
    from foundry_api.blob import keys

    job_id, video_file = _allocate_job(test_client), "broken.mp4"
    _blob(container).upload_bytes(
        b"not a video",
        container.settings.blob.video_container,
        keys.video_key(job_id, video_file),
    )

    import foundry_api.services.video_service as video_service_module

    class UnreadableCapture:
        def __init__(self, _path):
            pass

        def isOpened(self):
            return False

        def release(self):
            pass

    monkeypatch.setattr(video_service_module.cv2, "VideoCapture", UnreadableCapture)
    response = test_client.get(f"/frames/metadata/{job_id}/{video_file}")

    # The blob exists but cv2 can't open it -> metadata is None -> 404.
    assert response.status_code == 404
    assert response.json()["detail"] == "Video file not found"


def test_upload_session_requires_job_id(client):
    """The presigned upload session requires a jobId (job-anchored layout)."""
    test_client, _container, _upload_root = client
    response = test_client.post(
        "/frames/upload-session",
        json={"filename": "clip.mp4", "sizeBytes": 1024},
    )
    # Missing jobId -> 422 (Pydantic validation error).
    assert response.status_code == 422


def test_upload_session_mints_job_anchored_guid(client):
    """A fresh upload session mints a GUID under the job folder."""
    test_client, container, _upload_root = client
    job_id = _allocate_job(test_client)

    response = test_client.post(
        "/frames/upload-session",
        json={"filename": "clip.mp4", "sizeBytes": 1024, "jobId": job_id,
              "contentType": "video/mp4"},
    )
    assert response.status_code == 200
    body = response.json()
    video_id = body["videoId"]
    assert video_id != "clip.mp4"
    assert video_id.endswith(".mp4")
    assert body["jobId"] == job_id
    # The upload URL targets the job-anchored key.
    assert f"/{job_id}/{video_id}" in body["uploadUrl"]
    # An uploading row is recorded with the job id.
    row = container.video_repo.get(video_id)
    assert row is not None
    assert row["jobId"] == job_id
    assert row["status"] == "uploading"


def test_upload_session_purges_blobless_rows(client):
    """Abandoned upload rows (no backing blob) for the job are reclaimed.

    A prior interrupted upload leaves a ``status=uploading`` row with no blob.
    The next upload-session for the same job purges it (the row is deleted and
    the absent blob is a no-op), so the table stays clean.
    """
    test_client, container, _upload_root = client
    from foundry_api.storage import entities

    job_id = _allocate_job(test_client)
    # Seed an abandoned row from a prior interrupted attempt (no blob).
    container.video_repo.upsert(
        entities.video_to_entity(
            "stale-guid.mp4", size_bytes=None, width=None, height=None,
            fps=None, frame_count=None, uploaded_at="2026-01-01T00:00:00+00:00",
            job_ids=[job_id], job_id=job_id, status="uploading",
        )
    )

    response = test_client.post(
        "/frames/upload-session",
        json={"filename": "clip.mp4", "sizeBytes": 1024, "jobId": job_id,
              "contentType": "video/mp4"},
    )
    assert response.status_code == 200
    new_id = response.json()["videoId"]
    # The abandoned row is gone; only the fresh uploading row remains.
    remaining = [r["RowKey"] for r in container.video_repo.list()]
    assert remaining == [new_id]
    assert "stale-guid.mp4" not in remaining


def test_completed_reupload_moves_old_video_to_removed(client, monkeypatch):
    """Keep the current video until its verified replacement is ready."""
    test_client, container, _upload_root = client
    from foundry_api.blob import keys

    job_id = _allocate_job(test_client)
    old_file = "old-guid.mp4"
    # Seed a job with an active video (blob present) + its videos row.
    container.blob_client.upload_bytes(
        b"old-video", container.settings.blob.video_container,
        keys.video_key(job_id, old_file),
    )
    job = container.services["job"].get_live(job_id)
    job.video_file = old_file
    import asyncio

    asyncio.run(container.services["job"].persist(job))

    response = test_client.post(
        "/frames/upload-session",
        json={"filename": "new.mp4", "sizeBytes": 1024, "jobId": job_id,
              "contentType": "video/mp4"},
    )
    assert response.status_code == 200
    new_id = response.json()["videoId"]
    # An abandoned upload session must not break the currently active job.
    assert container.blob_client.get_size(
        container.settings.blob.video_container, keys.video_key(job_id, old_file)
    ) == len(b"old-video")

    import foundry_api.services.video_service as video_service_module

    class Capture:
        def __init__(self, _path):
            pass

        def isOpened(self):
            return True

        def get(self, prop):
            return {
                video_service_module.cv2.CAP_PROP_FPS: 25.0,
                video_service_module.cv2.CAP_PROP_FRAME_COUNT: 10,
                video_service_module.cv2.CAP_PROP_FRAME_WIDTH: 640,
                video_service_module.cv2.CAP_PROP_FRAME_HEIGHT: 480,
            }[prop]

        def release(self):
            pass

    monkeypatch.setattr(video_service_module.cv2, "VideoCapture", Capture)
    payload = b"n" * 1024
    container.blob_client.upload_bytes(
        payload,
        container.settings.blob.video_container,
        keys.video_key(job_id, new_id),
    )
    completed = test_client.post(f"/frames/upload/{new_id}/complete")
    assert completed.status_code == 200

    # Only after completion is the prior video archived.
    assert container.blob_client.get_size(
        container.settings.blob.video_container, keys.video_key(job_id, old_file)
    ) is None
    assert container.blob_client.get_size(
        container.settings.blob.video_container,
        keys.removed_video_key(job_id, old_file),
    ) is not None
    assert container.video_repo.get(new_id)["status"] == "ready"


def test_upload_link_reaches_staging_only_and_complete_copies_out(client, monkeypatch):
    """S10: the link the browser holds can only write the staging blob. The
    canonical video appears only after the size check, so it cannot be swapped."""
    test_client, container, _ = client
    from foundry_api.blob import keys
    from foundry_api.config.tunables import get_tunables

    staging = get_tunables().uploads_staging_container
    _blob(container).ensure_containers([staging])
    job_id = _allocate_job(test_client)
    session = test_client.post(
        "/frames/upload-session", json={"filename": "clip.mp4", "sizeBytes": 11, "jobId": job_id}
    ).json()
    video_id = session["videoId"]
    canonical = (container.settings.blob.video_container, keys.video_key(job_id, video_id))

    _blob(container).upload_bytes(b"video-bytes", staging, f"{job_id}/{video_id}")
    assert not _blob(container).exists(*canonical)   # nothing canonical until completion

    import foundry_api.services.video_service as vs

    monkeypatch.setattr(vs, "_read_video_metadata", lambda _p: {"width": 8, "height": 8, "fps": 25.0, "frame_count": 3})
    monkeypatch.setattr(vs, "_extract_first_frame_jpeg", lambda _p: b"")
    res = test_client.post(f"/frames/upload/{video_id}/complete")
    assert res.status_code == 200
    assert _blob(container).download_bytes(*canonical) == b"video-bytes"
    assert not _blob(container).exists(staging, f"{job_id}/{video_id}")  # staging copy is gone


def test_a_wrong_size_in_staging_is_refused_and_cleaned_up(client):
    test_client, container, _ = client
    from foundry_api.blob import keys
    from foundry_api.config.tunables import get_tunables

    staging = get_tunables().uploads_staging_container
    _blob(container).ensure_containers([staging])
    job_id = _allocate_job(test_client)
    session = test_client.post(
        "/frames/upload-session", json={"filename": "clip.mp4", "sizeBytes": 11, "jobId": job_id}
    ).json()
    video_id = session["videoId"]
    _blob(container).upload_bytes(b"short", staging, f"{job_id}/{video_id}")
    res = test_client.post(f"/frames/upload/{video_id}/complete")
    assert res.status_code in (400, 409, 422)
    assert not _blob(container).exists(staging, f"{job_id}/{video_id}")
    assert not _blob(container).exists(container.settings.blob.video_container, keys.video_key(job_id, video_id))
