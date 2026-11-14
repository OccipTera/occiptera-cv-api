"""Tests for first-frame job-card thumbnails (plan/VIDEO-THUMBNAILS-PLAN.md).

Covers: the ``thumbnail_key`` layout, thumbnail generation on upload
completion (best-effort), stale-thumbnail cleanup on re-upload, the derived
``thumbnail_url`` in job payloads, and the one-time lazy backfill for legacy
jobs in ``serve_upload``.
"""

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(fake_container):
    """Yield (TestClient, container)."""
    from foundry_api.main import app

    with TestClient(app) as test_client:
        yield test_client, fake_container


def _allocate_job(test_client) -> str:
    response = test_client.post("/tracking/jobs/allocate-id")
    assert response.status_code == 200
    return response.json()["jobId"]


def _complete_upload(test_client, container, job_id, filename, size=1024):
    """Run the presigned upload lifecycle through to completion.

    Returns the new video id. The caller is expected to have monkeypatched
    cv2 (metadata) and, when a thumbnail is expected,
    ``video_service._extract_first_frame_jpeg``.
    """
    from foundry_api.blob import keys

    session = test_client.post(
        "/frames/upload-session",
        json={"filename": filename, "sizeBytes": size, "jobId": job_id},
    )
    assert session.status_code == 200
    video_id = session.json()["videoId"]
    payload = b"n" * size
    container.blob_client.upload_bytes(
        payload, container.settings.blob.video_container, keys.video_key(job_id, video_id)
    )
    response = test_client.post(f"/frames/upload/{video_id}/complete")
    assert response.status_code == 200
    return video_id


def _metadata_capture(monkeypatch):
    """A fake cv2.VideoCapture that reports metadata but has no read()."""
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


def test_thumbnail_key_layout():
    from foundry_api.blob import keys

    assert keys.thumbnail_key("1001", "abc.mp4") == "1001/abc.mp4.jpg"
    # Mirrors video_key: trivially derivable from the job's video_file.
    assert keys.thumbnail_key("1001", "abc.mp4") == keys.video_key("1001", "abc.mp4") + ".jpg"


def test_complete_upload_generates_thumbnail(client, monkeypatch):
    test_client, container = client
    job_id = _allocate_job(test_client)
    _metadata_capture(monkeypatch)

    import foundry_api.services.video_service as video_service_module
    from foundry_api.blob import keys

    jpeg = b"\xff\xd8fake-jpeg-bytes\xff\xd9"
    monkeypatch.setattr(
        video_service_module, "_extract_first_frame_jpeg", lambda path: jpeg
    )

    video_id = _complete_upload(test_client, container, job_id, "clip.mp4")
    assert container.blob_client.download_bytes(
        container.settings.blob.video_container, keys.thumbnail_key(job_id, video_id)
    ) == jpeg


def test_complete_upload_succeeds_when_thumbnail_generation_fails(client, monkeypatch):
    """A thumbnail is cosmetic — extraction failure must not fail the upload."""
    test_client, container = client
    job_id = _allocate_job(test_client)
    _metadata_capture(monkeypatch)

    import foundry_api.services.video_service as video_service_module
    from foundry_api.blob import keys

    def _boom(_path):
        raise RuntimeError("decode failed")

    monkeypatch.setattr(video_service_module, "_extract_first_frame_jpeg", _boom)

    video_id = _complete_upload(test_client, container, job_id, "clip.mp4")
    assert container.blob_client.get_size(
        container.settings.blob.video_container, keys.thumbnail_key(job_id, video_id)
    ) is None
    # The upload itself completed normally.
    assert container.video_repo.get(video_id)["status"] == "ready"


def test_complete_upload_skips_thumbnail_when_no_frame_decodes(client, monkeypatch):
    test_client, container = client
    job_id = _allocate_job(test_client)
    _metadata_capture(monkeypatch)

    import foundry_api.services.video_service as video_service_module
    from foundry_api.blob import keys

    monkeypatch.setattr(
        video_service_module, "_extract_first_frame_jpeg", lambda path: None
    )

    video_id = _complete_upload(test_client, container, job_id, "clip.mp4")
    assert container.blob_client.get_size(
        container.settings.blob.video_container, keys.thumbnail_key(job_id, video_id)
    ) is None
    assert container.video_repo.get(video_id)["status"] == "ready"


def test_reupload_replaces_thumbnail(client, monkeypatch):
    """Replacing a job's video regenerates the thumbnail and drops the old one."""
    test_client, container = client
    job_id = _allocate_job(test_client)
    _metadata_capture(monkeypatch)

    import foundry_api.services.video_service as video_service_module
    from foundry_api.blob import keys

    first_jpeg = b"first-jpeg"
    monkeypatch.setattr(
        video_service_module, "_extract_first_frame_jpeg", lambda path: first_jpeg
    )
    old_id = _complete_upload(test_client, container, job_id, "old.mp4")
    old_thumb = keys.thumbnail_key(job_id, old_id)
    assert (
        container.blob_client.get_size(
            container.settings.blob.video_container, old_thumb
        )
        is not None
    )

    second_jpeg = b"second-jpeg"
    monkeypatch.setattr(
        video_service_module, "_extract_first_frame_jpeg", lambda path: second_jpeg
    )
    new_id = _complete_upload(test_client, container, job_id, "new.mp4")

    # New thumbnail is live; the stale one is gone (not just orphaned).
    assert container.blob_client.download_bytes(
        container.settings.blob.video_container, keys.thumbnail_key(job_id, new_id)
    ) == second_jpeg
    assert (
        container.blob_client.get_size(
            container.settings.blob.video_container, old_thumb
        )
        is None
    )


def test_job_lists_expose_a_signed_thumbnail_link(client, monkeypatch):
    test_client, container = client
    job_id = _allocate_job(test_client)
    _metadata_capture(monkeypatch)
    video_id = _complete_upload(test_client, container, job_id, "clip.mp4")

    response = test_client.get(f"/tracking/jobs/{job_id}")
    assert response.status_code == 200
    body = response.json()
    assert body["video_file"] == video_id
    # Lists carry the signed link; the single-job payload leaves it out.
    assert body["thumbnail_url"] is None
    listed = test_client.get("/tracking/jobs").json()["items"]
    mine = next(item for item in listed if item["job_id"] == job_id)
    assert f"{job_id}/{video_id}.jpg" in mine["thumbnail_url"]

    # A draft job with no video has no thumbnail.
    draft_id = _allocate_job(test_client)
    draft = test_client.get(f"/tracking/jobs/{draft_id}").json()
    assert draft["video_file"] == ""
    assert draft["thumbnail_url"] is None


def test_thumbnail_link_points_at_the_stored_jpeg(client):
    test_client, container = client
    from foundry_api.blob import keys

    job_id, video_file = _allocate_job(test_client), "abc.mp4"
    container.blob_client.upload_bytes(
        b"video-bytes", container.settings.blob.video_container, keys.video_key(job_id, video_file)
    )
    container.blob_client.upload_bytes(
        b"\xff\xd8jpeg\xff\xd9",
        container.settings.blob.video_container,
        keys.thumbnail_key(job_id, video_file),
        content_type="image/jpeg",
    )
    job = container.services["job"].get_live(job_id)
    job.video_file = video_file
    import asyncio

    asyncio.run(container.services["job"].persist(job))
    url = test_client.get(f"/tracking/jobs/{job_id}/media-url", params={"kind": "thumbnail"}).json()["url"]
    assert f"{job_id}/{video_file}.jpg" in url


def test_thumbnail_link_backfills_a_missing_legacy_thumbnail(client, monkeypatch):
    """A legacy job (video present, no thumbnail) gets its thumbnail made on first request."""
    test_client, container = client
    from foundry_api.blob import keys

    job_id, video_file = _allocate_job(test_client), "abc.mp4"
    container.blob_client.upload_bytes(
        b"video-bytes", container.settings.blob.video_container, keys.video_key(job_id, video_file)
    )
    job = container.services["job"].get_live(job_id)
    job.video_file = video_file
    import asyncio

    asyncio.run(container.services["job"].persist(job))

    import foundry_api.services.video_service as video_service_module

    monkeypatch.setattr(
        video_service_module, "_extract_first_frame_jpeg", lambda path: b"\xff\xd8backfilled\xff\xd9"
    )
    response = test_client.get(f"/tracking/jobs/{job_id}/media-url", params={"kind": "thumbnail"})
    assert response.status_code == 200
    assert container.blob_client.download_bytes(
        container.settings.blob.video_container, keys.thumbnail_key(job_id, video_file)
    ) == b"\xff\xd8backfilled\xff\xd9"
