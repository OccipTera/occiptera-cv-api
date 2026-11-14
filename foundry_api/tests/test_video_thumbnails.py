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
    from foundry_api.main import app

    with TestClient(app) as test_client:
        yield test_client, fake_container


def _allocate_job(test_client) -> str:
    response = test_client.post("/tracking/jobs/allocate-id")
    assert response.status_code == 200
    return response.json()["jobId"]


def _give_job_a_video(container, job_id: str, video_file: str, with_thumbnail: bool = True) -> None:
    """Put a video (and optionally its thumbnail) in blob storage and attach it to the job."""
    from foundry_api.blob import keys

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
    from foundry_api.blob import keys

    assert keys.thumbnail_key("1001", "abc.mp4") == "1001/abc.mp4.jpg"
    # Mirrors video_key: trivially derivable from the job's video_file.
    assert keys.thumbnail_key("1001", "abc.mp4") == keys.video_key("1001", "abc.mp4") + ".jpg"


def test_job_lists_expose_a_signed_thumbnail_link(client):
    test_client, container = client
    job_id = _allocate_job(test_client)
    _give_job_a_video(container, job_id, "abc.mp4")

    body = test_client.get(f"/tracking/jobs/{job_id}").json()
    assert body["video_file"] == "abc.mp4"
    # Lists carry the signed link; the single-job payload leaves it out.
    assert body["thumbnail_url"] is None
    listed = test_client.get("/tracking/jobs").json()["items"]
    mine = next(item for item in listed if item["job_id"] == job_id)
    assert f"{job_id}/abc.mp4.jpg" in mine["thumbnail_url"]

    # A draft job with no video has no thumbnail.
    draft_id = _allocate_job(test_client)
    draft = test_client.get(f"/tracking/jobs/{draft_id}").json()
    assert draft["video_file"] == ""
    assert draft["thumbnail_url"] is None


def test_thumbnail_link_points_at_the_stored_jpeg(client):
    test_client, container = client
    job_id = _allocate_job(test_client)
    _give_job_a_video(container, job_id, "abc.mp4")
    url = test_client.get(f"/tracking/jobs/{job_id}/media-url", params={"kind": "thumbnail"}).json()["url"]
    assert f"{job_id}/abc.mp4.jpg" in url


def test_media_url_is_refused_for_a_job_without_a_video_or_someone_elses(client):
    from foundry_api.auth.service import USER_ID_BASE
    from foundry_api.models import TrackingJob, TrackingJobStatus
    from foundry_api.storage import entities

    test_client, container = client
    job_id = _allocate_job(test_client)
    assert test_client.get(f"/tracking/jobs/{job_id}/media-url", params={"kind": "video"}).status_code == 404
    other = TrackingJob(
        job_id="9999", video_file="v.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00", user_id=USER_ID_BASE + 7,
    )
    container.job_repo.upsert(entities.job_to_entity(other))
    assert test_client.get("/tracking/jobs/9999/media-url", params={"kind": "video"}).status_code == 404
