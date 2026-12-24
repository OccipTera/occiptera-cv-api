"""The v1 block-upload lifecycle against fake storage and the real run service."""

import asyncio

import pytest
from fastapi.testclient import TestClient

from cvf_core.blob import keys
from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from cvf_core.queue.job_queue import InMemoryJobQueue
from occiplab_api.dispatch.service import RunService
from occiplab_api.storage import entities
from occiplab_api.storage.repositories.video_repository import VideoRepository
from occiplab_api.tests.fakes.sdk_table import SdkTableFactory

JOB = "1001"
SIZE = 5_000


def seed(container, job_id=JOB, user_id=None, video_file=""):
    from occiplab_api.auth.service import USER_ID_BASE

    job = TrackingJob(
        job_id=job_id, video_file=video_file, output_dir="x", objects=[], status=TrackingJobStatus.QUEUED,
        draft=True, created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00",
        user_id=user_id if user_id is not None else USER_ID_BASE,
    )
    container.job_repo.upsert(entities.job_to_entity(job))


@pytest.fixture()
def env(fake_container):
    from occiplab_api.main import app

    c = fake_container
    c.blob_client.ensure_containers(["uploads-staging", "job-requests"])
    c.services["runs"] = RunService(c.run_repo, InMemoryJobQueue(), c.blob_client, "job-requests")
    c.services["video_uploads"].register_run_listener()
    seed(c)
    with TestClient(app) as client:
        yield client, c


def create(client, name="clip.mp4", size=SIZE, job=JOB):
    return client.post(f"/api/v1/jobs/{job}/video-uploads", json={"fileName": name, "sizeBytes": size})


def put_blocks(client, upload_id, data=b"x" * SIZE, job=JOB):
    """Send the file's blocks through the API the way the browser does (one PUT per block)."""
    from cvf_core.settings.tunables import get_tunables

    block_size = get_tunables().upload_block_size_bytes
    for index in range(-(-len(data) // block_size)):
        chunk = data[index * block_size:(index + 1) * block_size]
        res = client.put(f"/api/v1/jobs/{job}/video-uploads/{upload_id}/blocks/{index}", content=chunk)
        assert res.status_code == 204, res.text


def finish_probe(c, upload_id, **result):
    """Play the media worker: claim, then complete the probe run with its result."""
    runs = c.services["runs"]
    attempt = f"probe-{upload_id.split('.')[0]}"
    asyncio.run(runs.claim(JOB, attempt, "w", 1))
    asyncio.run(runs.heartbeat(JOB, attempt, "w"))
    payload = {"video_id": upload_id, "width": 640, "height": 360, "fps": 30.0, "frameCount": 90,
               "durationSeconds": 3.0, "codec": "h264", "container": "mp4", "etag": "e", "sizeBytes": SIZE}
    payload.update(result)
    asyncio.run(runs.complete(JOB, attempt, "w", payload))


def test_create_returns_the_limits_and_no_storage_link(env):
    client, c = env
    res = create(client)
    assert res.status_code == 201
    body = res.json()
    assert body["blockSizeBytes"] == 16 * 1024 * 1024 and body["maxConcurrency"] == 6
    assert body["uploadId"].endswith(".mp4")
    # No storage address or signature reaches the browser: blocks go through the API.
    assert "blobUrl" not in body
    row = c.video_repo.get(body["uploadId"])
    assert row["status"] == "uploading" and row["stagingBlob"] == f"{JOB}/{body['uploadId']}"


def test_asking_again_for_the_same_file_resumes_the_same_upload(env):
    client, _ = env
    first = create(client).json()
    again = create(client)
    assert again.status_code == 200
    assert again.json()["uploadId"] == first["uploadId"] and again.json()["resumed"] is True
    assert create(client, size=SIZE + 1).json()["uploadId"] != first["uploadId"]


def test_a_file_over_two_gib_can_be_created_resumed_and_read(env):
    """Through the real repository and the SDK's type conversion, which the in-memory fake skips."""
    client, c = env
    c.video_repo = VideoRepository(SdkTableFactory())
    size = 3_187_318_281

    first = create(client, size=size)
    assert first.status_code == 201, first.text
    uid = first.json()["uploadId"]
    again = create(client, size=size)
    assert again.status_code == 200 and again.json()["uploadId"] == uid

    status = client.get(f"/api/v1/jobs/{JOB}/video-uploads/{uid}")
    assert status.status_code == 200
    assert status.json()["sizeBytes"] == size and type(status.json()["sizeBytes"]) is int
    # The quota sum reads the large row too.
    assert create(client, name="b.mp4", size=size).status_code == 201


@pytest.mark.parametrize(
    "name,size,status",
    [("malware.exe", SIZE, 415), ("clip.mp4", 0, 422), ("clip.mp4", 21 * 1024**3, 413)],
)
def test_bad_requests_are_refused_up_front(env, name, size, status):
    client, _ = env
    assert create(client, name=name, size=size).status_code == status


def test_another_users_job_is_404(env):
    from occiplab_api.auth.service import USER_ID_BASE

    client, c = env
    seed(c, "9999", USER_ID_BASE + 3)
    assert create(client, job="9999").status_code == 404
    assert client.post("/api/v1/jobs/9999/video-uploads/x.mp4/complete").status_code == 404


def test_renew_issues_a_fresh_link(env):
    client, _ = env
    upload = create(client).json()
    res = client.post(f"/api/v1/jobs/{JOB}/video-uploads/{upload['uploadId']}/sas")
    assert res.status_code == 200 and res.json()["uploadId"] == upload["uploadId"]


def test_complete_copies_out_of_staging_then_the_probe_result_makes_it_ready(env):
    client, c = env
    seed(c, video_file="")
    upload = create(client).json()
    uid = upload["uploadId"]
    put_blocks(client, uid)

    done = client.post(f"/api/v1/jobs/{JOB}/video-uploads/{uid}/complete")
    assert done.status_code == 202 and done.json()["status"] == "probing"
    # Copy-on-complete: canonical blob exists, staging blob is gone.
    assert c.blob_client.exists(c.settings.blob.video_container, keys.video_key(JOB, uid))
    assert not c.blob_client.exists("uploads-staging", f"{JOB}/{uid}")

    again = client.post(f"/api/v1/jobs/{JOB}/video-uploads/{uid}/complete")
    assert again.status_code == 202 and again.json()["status"] == "probing"  # idempotent

    finish_probe(c, uid)
    status = client.get(f"/api/v1/jobs/{JOB}/video-uploads/{uid}").json()
    assert status["status"] == "ready"
    row = c.video_repo.get(uid)
    assert (row["width"], row["height"], row["fps"], row["frameCount"]) == (640, 360, 30.0, 90)
    assert asyncio.run(c.services["job"].get_job(JOB)).video_file == uid


def test_a_new_video_retires_the_previous_one(env):
    client, c = env
    old = "oldvideo.mp4"
    seed(c, video_file=old)
    c.blob_client.upload_bytes(b"old", c.settings.blob.video_container, keys.video_key(JOB, old))
    uid = create(client).json()["uploadId"]
    put_blocks(client, uid)
    client.post(f"/api/v1/jobs/{JOB}/video-uploads/{uid}/complete")
    finish_probe(c, uid)
    assert not c.blob_client.exists(c.settings.blob.video_container, keys.video_key(JOB, old))
    assert c.blob_client.exists(c.settings.blob.video_container, keys.removed_video_key(JOB, old))


def test_incomplete_upload_is_rejected_and_cleaned_up(env):
    client, c = env
    uid = create(client).json()["uploadId"]
    # The block was never sent: the commit fails, the upload is incomplete.
    res = client.post(f"/api/v1/jobs/{JOB}/video-uploads/{uid}/complete")
    assert res.status_code == 409 and res.json()["code"] == "upload.size_mismatch"
    assert not c.blob_client.exists("uploads-staging", f"{JOB}/{uid}")
    assert client.get(f"/api/v1/jobs/{JOB}/video-uploads/{uid}").json()["reasonCode"] == "upload.size_mismatch"


def test_probe_rejection_marks_the_upload_rejected_with_a_reason_and_keeps_the_job_video(env):
    client, c = env
    seed(c, video_file="keep.mp4")
    uid = create(client).json()["uploadId"]
    put_blocks(client, uid)
    client.post(f"/api/v1/jobs/{JOB}/video-uploads/{uid}/complete")
    runs = c.services["runs"]
    attempt = f"probe-{uid.split('.')[0]}"
    asyncio.run(runs.claim(JOB, attempt, "w", 1))
    asyncio.run(runs.fail(JOB, attempt, "w", safe_message="upload.invalid_codec", retryable=False))

    status = client.get(f"/api/v1/jobs/{JOB}/video-uploads/{uid}").json()
    assert status["status"] == "rejected" and status["reasonCode"] == "upload.invalid_codec"
    assert "codec" in status["reason"]
    assert asyncio.run(c.services["job"].get_job(JOB)).video_file == "keep.mp4"
    assert not c.blob_client.exists(c.settings.blob.video_container, keys.video_key(JOB, uid))


def test_cancel_removes_the_upload(env):
    client, c = env
    uid = create(client).json()["uploadId"]
    put_blocks(client, uid)
    assert client.delete(f"/api/v1/jobs/{JOB}/video-uploads/{uid}").status_code == 204
    assert c.video_repo.get(uid) is None
    assert not c.blob_client.exists("uploads-staging", f"{JOB}/{uid}")


def test_without_the_queue_the_start_is_refused_up_front(env):
    """So a client can fall back to the single-request upload before sending bytes."""
    client, c = env
    del c.services["runs"]
    res = create(client)
    assert res.status_code == 503 and res.json()["code"] == "upload.processing_unavailable"


def test_a_user_cannot_hold_more_than_the_pending_quota(env, monkeypatch):
    from cvf_core.settings import tunables

    client, _ = env
    monkeypatch.setenv("UPLOAD_MAX_PENDING_BYTES", str(2 * SIZE))
    tunables.reset_tunables_cache()
    assert create(client, name="a.mp4").status_code == 201
    assert create(client, name="b.mp4").status_code == 201
    over = create(client, name="c.mp4")
    assert over.status_code == 429 and over.json()["code"] == "upload.quota_exceeded"
    # Asking again for an upload already in progress is a resume, not new load.
    assert create(client, name="a.mp4").status_code == 200
    tunables.reset_tunables_cache()
