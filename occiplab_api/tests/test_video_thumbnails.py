"""Job-card thumbnails.

The media worker cuts the thumbnail when it checks an upload (see
``test_probe_parse`` and ``test_video_uploads_v1``). These tests cover how the
API hands thumbnails out: the key layout, signed links in the job lists, and
the on-demand link endpoint.
"""

import asyncio

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(fake_container):
    """Yield (TestClient, container)."""
    from occiplab_api.main import app

    with TestClient(app) as test_client:
        yield test_client, fake_container


def _allocate_job(test_client) -> str:
    response = test_client.post("/api/v1/jobs", json={"classes": []})
    assert response.status_code == 201
    return response.json()["jobId"]


def _give_job_a_video(container, job_id: str, video_file: str, with_thumbnail: bool = True) -> None:
    """Put a video (and optionally its thumbnail) in blob storage and attach it to the job."""
    from cvf_core.blob import keys

    bucket = container.settings.blob.video_container
    container.blob_client.upload_bytes(b"video-bytes", bucket, keys.video_key(job_id, video_file))
    if with_thumbnail:
        container.blob_client.upload_bytes(
            b"\xff\xd8jpeg\xff\xd9", bucket, keys.thumbnail_key(job_id, video_file), content_type="image/jpeg"
        )
    job = container.services["job"].get_live(job_id)
    job.video_file = video_file
    asyncio.run(container.services["job"].persist(job))


def test_thumbnail_key_layout():
    from cvf_core.blob import keys

    assert keys.thumbnail_key("1001", "abc.mp4") == "1001/abc.mp4.jpg"
    # Mirrors video_key: trivially derivable from the job's video_file.
    assert keys.thumbnail_key("1001", "abc.mp4") == keys.video_key("1001", "abc.mp4") + ".jpg"


def test_job_lists_expose_a_signed_thumbnail_link(client):
    test_client, container = client
    job_id = _allocate_job(test_client)
    _give_job_a_video(container, job_id, "abc.mp4")

    listed = test_client.get("/api/v1/jobs").json()["items"]
    mine = next(item for item in listed if item["jobId"] == job_id)
    assert mine["videoFile"] == "abc.mp4"
    assert mine["thumbnailUrl"] == f"/api/v1/jobs/{job_id}/thumbnail"

    # A draft job with no video has no thumbnail.
    draft_id = _allocate_job(test_client)
    draft = next(item for item in test_client.get("/api/v1/jobs").json()["items"] if item["jobId"] == draft_id)
    assert not draft.get("videoFile") and not draft.get("thumbnailUrl")


def test_the_workspace_carries_an_api_path_to_the_video_only(client):
    test_client, container = client
    job_id = _allocate_job(test_client)
    _give_job_a_video(container, job_id, "abc.mp4")
    media = test_client.get(f"/api/v1/jobs/{job_id}", params={"include": "media"}).json()["media"]
    assert "thumbnailUrl" not in media  # the picture is served by the thumbnail route, which needs sign-in
    # An API path, not a storage link: the bytes are read through the video route with sign-in.
    assert media["videoUrl"] == f"/api/v1/jobs/{job_id}/video"
    assert "sig=" not in media["videoUrl"] and "devstoreaccount" not in media["videoUrl"]


def test_media_links_are_missing_for_a_job_without_a_video_and_refused_for_someone_elses(client):
    from cvf_core.domain.models import TrackingJob, TrackingJobStatus
    from occiplab_api.auth.service import USER_ID_BASE
    from occiplab_api.storage import entities

    test_client, container = client
    job_id = _allocate_job(test_client)
    assert test_client.get(f"/api/v1/jobs/{job_id}", params={"include": "media"}).json().get("media") is None
    other = TrackingJob(
        job_id="9999", video_file="v.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00", user_id=USER_ID_BASE + 7,
    )
    container.job_repo.upsert(entities.job_to_entity(other))
    assert test_client.get("/api/v1/jobs/9999", params={"include": "media"}).status_code == 404


def test_the_thumbnail_route_serves_the_picture_to_its_owner_only(client):
    test_client, container = client
    job_id = _allocate_job(test_client)
    assert test_client.get(f"/api/v1/jobs/{job_id}/thumbnail").status_code == 404  # no video yet
    _give_job_a_video(container, job_id, "abc.mp4")
    res = test_client.get(f"/api/v1/jobs/{job_id}/thumbnail")
    assert res.status_code == 200 and res.headers["content-type"] == "image/jpeg"
    assert res.content == bytes([0xFF, 0xD8]) + b"jpeg" + bytes([0xFF, 0xD9])
    assert "private" in res.headers["cache-control"]
    assert test_client.get("/api/v1/jobs/9999/thumbnail").status_code == 404  # someone else's or missing: never revealed
