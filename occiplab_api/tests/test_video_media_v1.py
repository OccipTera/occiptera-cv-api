"""Q26: the video and its scrub sprite are streamed through the API.

No storage URL may reach the browser: the ``<video>`` element presents a
short-lived ticket on ``GET /video`` (bearer-free, Range-capable), the scrub
sprite is fetched with the sign-in, and upload blocks go to the API's block
route instead of a blob URL.
"""

import asyncio

import pytest
from fastapi.testclient import TestClient

from cvf_core.blob import keys
from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from occiplab_api.auth.service import USER_ID_BASE
from occiplab_api.storage import entities

VIDEO = b"0123456789" * 100  # 1000 bytes


@pytest.fixture()
def client(fake_container):
    from occiplab_api.main import app

    with TestClient(app) as test_client:
        yield test_client, fake_container


def _give_job_a_video(container, job_id: str, video_file: str = "abc.mp4", video_bytes: bytes = VIDEO) -> None:
    bucket = container.settings.blob.video_container
    container.blob_client.upload_bytes(video_bytes, bucket, keys.video_key(job_id, video_file))
    job = container.services["job"].get_live(job_id)
    job.video_file = video_file
    asyncio.run(container.services["job"].persist(job))


def _allocate_job(test_client) -> str:
    response = test_client.post("/api/v1/jobs", json={"classes": []})
    assert response.status_code == 201
    return response.json()["jobId"]


def _foreign_job(container, job_id: str, video_file: str = "abc.mp4") -> None:
    job = TrackingJob(
        job_id=job_id, video_file=video_file, output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00",
        user_id=USER_ID_BASE + 9,
    )
    container.job_repo.upsert(entities.job_to_entity(job))
    bucket = container.settings.blob.video_container
    container.blob_client.upload_bytes(VIDEO, bucket, keys.video_key(job_id, video_file))


def _ticket(test_client, job_id: str) -> str:
    response = test_client.post(f"/api/v1/jobs/{job_id}/video-ticket")
    assert response.status_code == 200, response.text
    return response.json()["ticket"]


def test_the_ticket_endpoint_returns_a_short_lived_ticket(client):
    test_client, container = client
    job_id = _allocate_job(test_client)
    _give_job_a_video(container, job_id)
    response = test_client.post(f"/api/v1/jobs/{job_id}/video-ticket")
    assert response.status_code == 200
    body = response.json()
    assert body["expiresIn"] == 30 * 60 and body["ticket"]


def test_the_ticket_endpoint_is_404_for_a_job_without_a_video_and_for_someone_elses(client):
    test_client, container = client
    job_id = _allocate_job(test_client)
    assert test_client.post(f"/api/v1/jobs/{job_id}/video-ticket").status_code == 404
    _foreign_job(container, "9999")
    assert test_client.post("/api/v1/jobs/9999/video-ticket").status_code == 404


def test_the_video_route_streams_the_whole_file_to_the_owner_with_a_ticket(client):
    test_client, container = client
    job_id = _allocate_job(test_client)
    _give_job_a_video(container, job_id)
    ticket = _ticket(test_client, job_id)
    res = test_client.get(f"/api/v1/jobs/{job_id}/video", params={"ticket": ticket})
    assert res.status_code == 200
    assert res.content == VIDEO
    assert res.headers["content-type"] == "video/mp4"
    assert res.headers["accept-ranges"] == "bytes"
    assert res.headers["cache-control"] .startswith("private")
    assert res.headers["content-length"] == str(len(VIDEO))


def test_the_video_route_serves_byte_ranges_with_206(client):
    test_client, container = client
    job_id = _allocate_job(test_client)
    _give_job_a_video(container, job_id)
    ticket = _ticket(test_client, job_id)
    res = test_client.get(f"/api/v1/jobs/{job_id}/video", params={"ticket": ticket}, headers={"Range": "bytes=100-199"})
    assert res.status_code == 206
    assert res.content == VIDEO[100:200]
    assert res.headers["content-range"] == f"bytes 100-199/{len(VIDEO)}"
    assert res.headers["content-length"] == "100"

    # An open-ended range runs to the end of the file.
    res = test_client.get(f"/api/v1/jobs/{job_id}/video", params={"ticket": ticket}, headers={"Range": "bytes=990-"})
    assert res.status_code == 206
    assert res.content == VIDEO[990:]
    assert res.headers["content-range"] == f"bytes 990-999/{len(VIDEO)}"

    # A suffix range asks for the last N bytes.
    res = test_client.get(f"/api/v1/jobs/{job_id}/video", params={"ticket": ticket}, headers={"Range": "bytes=-50"})
    assert res.status_code == 206
    assert res.content == VIDEO[-50:]
    assert res.headers["content-range"] == f"bytes 950-999/{len(VIDEO)}"


def test_an_unsatisfiable_range_is_416(client):
    test_client, container = client
    job_id = _allocate_job(test_client)
    _give_job_a_video(container, job_id)
    ticket = _ticket(test_client, job_id)
    for header in ("bytes=9999-", "bytes=500-400", "bytes=1000-1500", "bytes=-0"):
        res = test_client.get(f"/api/v1/jobs/{job_id}/video", params={"ticket": ticket}, headers={"Range": header})
        assert res.status_code == 416, header
        assert res.headers["content-range"] == f"bytes */{len(VIDEO)}"


def test_the_video_route_refuses_a_missing_or_invalid_ticket(client):
    test_client, container = client
    job_id = _allocate_job(test_client)
    _give_job_a_video(container, job_id)
    # No ticket at all.
    assert test_client.get(f"/api/v1/jobs/{job_id}/video").status_code == 404
    # A ticket for a different job does not open this one.
    other = _allocate_job(test_client)
    _give_job_a_video(container, other, video_file="other.mp4")
    foreign = _ticket(test_client, other)
    assert test_client.get(f"/api/v1/jobs/{job_id}/video", params={"ticket": foreign}).status_code == 404
    # A mangled ticket does not either.
    assert test_client.get(f"/api/v1/jobs/{job_id}/video", params={"ticket": "garbage"}).status_code == 404


def test_an_expired_ticket_is_refused(client):
    from datetime import datetime, timedelta, timezone

    from occiplab_api.services import playback_ticket as pt

    test_client, container = client
    job_id = _allocate_job(test_client)
    _give_job_a_video(container, job_id)
    # Issue the ticket further back than its lifetime: it is over.
    stale = pt.issue(
        container.settings.video_ticket_secret, job_id, "abc.mp4", container.services["job"].get_live(job_id).user_id,
        now=datetime.now(timezone.utc) - timedelta(seconds=pt.TICKET_TTL_SECONDS + 60),
    )
    res = test_client.get(f"/api/v1/jobs/{job_id}/video", params={"ticket": stale})
    assert res.status_code == 404
    # ...while a fresh ticket still works.
    assert test_client.get(f"/api/v1/jobs/{job_id}/video", params={"ticket": _ticket(test_client, job_id)}).status_code == 200


def test_the_video_route_is_404_for_someone_elses_job_even_with_a_valid_ticket(client):
    test_client, container = client
    job_id = _allocate_job(test_client)
    _give_job_a_video(container, job_id)
    _foreign_job(container, "9999")
    # The ticket is bound to the job it was issued for, and the ownership
    # check runs regardless: a foreign job is a 404, never a 403.
    assert test_client.get("/api/v1/jobs/9999/video", params={"ticket": _ticket(test_client, job_id)}).status_code == 404
    assert test_client.get("/api/v1/jobs/9999/video").status_code == 404


def test_the_scrub_route_serves_the_sprite_to_the_owner_only(client):
    test_client, container = client
    job_id = _allocate_job(test_client)
    _give_job_a_video(container, job_id)
    assert test_client.get(f"/api/v1/jobs/{job_id}/scrub").status_code == 404  # no sprite yet
    container.blob_client.upload_bytes(
        b"\xff\xd8sprite\xff\xd9", container.settings.blob.video_container, keys.scrub_key(job_id, "abc.mp4")
    )
    res = test_client.get(f"/api/v1/jobs/{job_id}/scrub")
    assert res.status_code == 200
    assert res.content == b"\xff\xd8sprite\xff\xd9"
    assert res.headers["content-type"] == "image/jpeg"
    assert "private" in res.headers["cache-control"]
    # Someone else's job (or a missing one) is a 404.
    _foreign_job(container, "9999")
    assert test_client.get("/api/v1/jobs/9999/scrub").status_code == 404
    assert test_client.get("/api/v1/jobs/4242/scrub").status_code == 404


def test_the_block_route_caps_the_block_size(client, monkeypatch):
    from cvf_core.queue.job_queue import InMemoryJobQueue
    from cvf_core.settings import tunables
    from occiplab_api.dispatch.service import RunService

    test_client, container = client
    container.blob_client.ensure_containers(["uploads-staging", "job-requests"])
    container.services["runs"] = RunService(container.run_repo, InMemoryJobQueue(), container.blob_client, "job-requests")
    container.services["video_uploads"].register_run_listener()
    job_id = _allocate_job(test_client)
    cap = 1024**2  # the tunable's minimum
    monkeypatch.setenv("UPLOAD_BLOCK_SIZE_BYTES", str(cap))
    tunables.reset_tunables_cache()
    try:
        res = test_client.post(f"/api/v1/jobs/{job_id}/video-uploads", json={"fileName": "clip.mp4", "sizeBytes": 3 * cap})
        assert res.status_code == 201, res.text
        upload_id = res.json()["uploadId"]
        # A block within the cap is accepted.
        ok = test_client.put(f"/api/v1/jobs/{job_id}/video-uploads/{upload_id}/blocks/0", content=b"x" * cap)
        assert ok.status_code == 204, ok.text
        # One byte over the cap is a 413.
        big = test_client.put(f"/api/v1/jobs/{job_id}/video-uploads/{upload_id}/blocks/1", content=b"x" * (cap + 1))
        assert big.status_code == 413
        assert big.json()["code"] == "upload.bad_block"
        # An index outside the file's block count is a 400.
        bad_index = test_client.put(f"/api/v1/jobs/{job_id}/video-uploads/{upload_id}/blocks/99", content=b"x")
        assert bad_index.status_code == 400
        assert bad_index.json()["code"] == "upload.bad_block"
    finally:
        tunables.reset_tunables_cache()


def test_the_block_route_is_404_for_someone_elses_job(client):
    test_client, container = client
    _foreign_job(container, "9999")
    res = test_client.put("/api/v1/jobs/9999/video-uploads/whatever.mp4/blocks/0", content=b"x")
    assert res.status_code == 404
