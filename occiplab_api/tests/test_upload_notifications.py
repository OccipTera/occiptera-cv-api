"""Upload outcome notifications: when the server's check of an uploaded video ends,
the job's owner is told once — ``upload.completed`` when it is ready, ``upload.failed``
when it is refused.

The tests drive the real upload lifecycle (the ``env`` fixture and the helpers of
``test_video_uploads_v1``) and read the owner's notifications through the API.
Refresh runs, cancelled probes and a removed row notify nobody.
"""

from __future__ import annotations

import asyncio

from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from cvf_core.domain.state_machine import RunState
from cvf_core.queue.messages import JobKind
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.dispatch.service import REFRESH_ATTEMPT_PREFIX
from occiplab_api.services.video_upload_service import REASONS
from occiplab_api.storage import entities
from occiplab_api.tests.test_video_uploads_v1 import JOB, create, env, finish_probe, put_blocks  # noqa: F401

OTHER = 1005  # a user who does not own the job


def _owner_id(client) -> int:
    return int(client.get("/api/v1/me").json()["userId"])


def _named_job(container, job_id: str, user_id: int, name: str) -> None:
    """The job under the name people gave it (the ``env`` fixture's job is unnamed)."""
    job = TrackingJob(
        job_id=job_id, video_file="", output_dir="x", objects=[], status=TrackingJobStatus.QUEUED,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00",
        user_id=user_id, name=name,
    )
    container.job_repo.upsert(entities.job_to_entity(job))


def _refresh_run(attempt_id: str, *, state: RunState, error: str | None = None, result: dict | None = None) -> RunRecord:
    return RunRecord(
        job_id=JOB, attempt_id=attempt_id, kind=JobKind.MEDIA_PROBE, user_id=1,
        state=state, error=error, result=result or {},
    )


def test_a_completed_upload_notifies_the_owner_once(env):
    client, c = env
    _named_job(c, JOB, _owner_id(client), "My clip")
    video_id = create(client).json()["uploadId"]
    put_blocks(client, video_id)
    client.post(f"/api/v1/jobs/{JOB}/video-uploads/{video_id}/complete")
    finish_probe(c, video_id)

    items = client.get("/api/v1/me/notifications").json()["items"]
    assert len(items) == 1
    note = items[0]
    assert note["type"] == "upload.completed" and note["level"] == "success"
    assert note["title"] == "Video ready: My clip" and note["body"] == ""
    assert note["source"]["jobId"] == JOB

    # Completing the same probe result again adds nothing: the dedupe key is the video.
    run = asyncio.run(c.services["runs"].get(JOB, f"probe-{video_id.split('.')[0]}"))
    asyncio.run(c.services["video_uploads"].on_probe_completed(run))
    assert len(client.get("/api/v1/me/notifications").json()["items"]) == 1


def test_a_refused_upload_notifies_the_owner_with_the_reason(env):
    client, c = env
    _named_job(c, JOB, _owner_id(client), "My clip")
    video_id = create(client).json()["uploadId"]
    put_blocks(client, video_id)
    client.post(f"/api/v1/jobs/{JOB}/video-uploads/{video_id}/complete")
    runs = c.services["runs"]
    attempt = f"probe-{video_id.split('.')[0]}"
    asyncio.run(runs.claim(JOB, attempt, "w", 1))
    asyncio.run(runs.fail(JOB, attempt, "w", safe_message="upload.invalid_codec", retryable=False))

    items = client.get("/api/v1/me/notifications").json()["items"]
    assert len(items) == 1
    note = items[0]
    assert note["type"] == "upload.failed" and note["level"] == "error"
    assert note["title"] == "Video refused: My clip"
    assert note["body"] == REASONS["upload.invalid_codec"]
    assert note["source"]["jobId"] == JOB


def test_a_refresh_run_notifies_nobody(env):
    client, c = env
    # A completed refresh only changes the facts of the job's current video...
    asyncio.run(c.services["video_uploads"].on_probe_completed(
        _refresh_run(REFRESH_ATTEMPT_PREFIX + "abc", state=RunState.COMPLETED,
                     result={"video_id": "old.mp4", "width": 640, "height": 360, "fps": 30.0,
                             "frameCount": 90, "durationSeconds": 3.0, "codec": "h264",
                             "container": "mp4", "etag": "e"})))
    # ...and a failed refresh never rejects the video, so it tells nobody either.
    asyncio.run(c.services["video_uploads"].on_probe_failed(
        _refresh_run(REFRESH_ATTEMPT_PREFIX + "abc", state=RunState.FAILED, error="upload.invalid_codec")))
    assert client.get("/api/v1/me/notifications").json()["items"] == []


def test_a_cancelled_probe_notifies_nobody_but_still_rejects_the_upload(env):
    client, c = env
    video_id = create(client).json()["uploadId"]
    put_blocks(client, video_id)
    client.post(f"/api/v1/jobs/{JOB}/video-uploads/{video_id}/complete")
    attempt = f"probe-{video_id.split('.')[0]}"
    asyncio.run(c.services["runs"].request_cancel(JOB, attempt, force=True))

    # The person asked for it: nobody is told...
    assert client.get("/api/v1/me/notifications").json()["items"] == []
    # ...but the upload is still rejected as before.
    status = client.get(f"/api/v1/jobs/{JOB}/video-uploads/{video_id}").json()
    assert status["status"] == "rejected"


def test_another_users_notification_list_stays_empty(env):
    client, c = env
    _named_job(c, JOB, _owner_id(client), "My clip")
    video_id = create(client).json()["uploadId"]
    put_blocks(client, video_id)
    client.post(f"/api/v1/jobs/{JOB}/video-uploads/{video_id}/complete")
    finish_probe(c, video_id)
    # The owner is told; the other user's list stays empty.
    assert len(client.get("/api/v1/me/notifications").json()["items"]) == 1
    assert asyncio.run(c.services["notifications"].list(OTHER))["items"] == []


def test_a_raising_notification_service_does_not_fail_the_probe(env, monkeypatch):
    client, c = env
    _named_job(c, JOB, _owner_id(client), "My clip")

    async def boom(*args, **kwargs):
        raise RuntimeError("notifications are down")

    monkeypatch.setattr(c.services["notifications"], "notify", boom)
    video_id = create(client).json()["uploadId"]
    put_blocks(client, video_id)
    client.post(f"/api/v1/jobs/{JOB}/video-uploads/{video_id}/complete")
    finish_probe(c, video_id)
    # The upload still becomes ready; only the notification is lost.
    assert client.get(f"/api/v1/jobs/{JOB}/video-uploads/{video_id}").json()["status"] == "ready"
    assert client.get("/api/v1/me/notifications").json()["items"] == []