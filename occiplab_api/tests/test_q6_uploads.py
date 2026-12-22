"""Q6: HTTP error paths for the /api/v1/jobs/{jobId}/video-uploads area.

Covers what the API must refuse for video uploads: another user's job (404),
an unknown upload (404 problem+json), bad input (422/415/413, no leak), and the
wrong-state refusals (renewing or completing a cancelled upload).
"""

import pytest
from fastapi.testclient import TestClient

from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from cvf_core.queue.job_queue import InMemoryJobQueue
from occiplab_api.dispatch.service import RunService
from occiplab_api.storage import entities

PROBLEM = "application/problem+json"
JOB = "1001"
SIZE = 5_000


def seed(c, job_id=JOB, user_id=None):
    from occiplab_api.auth.service import USER_ID_BASE

    job = TrackingJob(
        job_id=job_id, video_file="", output_dir="x", objects=[], status=TrackingJobStatus.QUEUED,
        draft=True, created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00",
        user_id=user_id if user_id is not None else USER_ID_BASE,
    )
    c.job_repo.upsert(entities.job_to_entity(job))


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


def _assert_problem(res, status, code=None):
    assert res.status_code == status, res.text
    assert res.headers["content-type"].startswith(PROBLEM), res.headers.get("content-type")
    body = res.json()
    assert body["status"] == status
    assert "code" in body and "traceId" in body
    if code is not None:
        assert body["code"] == code, body
    return body


def create(client, name="clip.mp4", size=SIZE, job=JOB):
    return client.post(f"/api/v1/jobs/{job}/video-uploads", json={"fileName": name, "sizeBytes": size})


def test_another_users_job_is_404_on_every_endpoint(env):
    from occiplab_api.auth.service import USER_ID_BASE

    client, c = env
    seed(c, "9999", USER_ID_BASE + 3)
    uid = "deadbeef.mp4"
    for res in (
        create(client, job="9999"),
        client.get(f"/api/v1/jobs/9999/video-uploads/{uid}"),
        client.delete(f"/api/v1/jobs/9999/video-uploads/{uid}"),
        client.post(f"/api/v1/jobs/9999/video-uploads/{uid}/complete"),
        client.post(f"/api/v1/jobs/9999/video-uploads/{uid}/sas"),
    ):
        assert res.status_code == 404, res.request.url


def test_unknown_upload_is_404_problem_json(env):
    client, _ = env
    _assert_problem(client.get(f"/api/v1/jobs/{JOB}/video-uploads/missing.mp4"), 404, code="upload.not_found")
    _assert_problem(
        client.post(f"/api/v1/jobs/{JOB}/video-uploads/missing.mp4/complete"),
        404, code="upload.not_found",
    )


def test_unsupported_file_type_is_415(env):
    client, _ = env
    _assert_problem(create(client, name="malware.exe"), 415, code="upload.unsupported_type")


def test_zero_size_is_422(env):
    client, _ = env
    _assert_problem(create(client, size=0), 422)


def test_oversized_file_is_413(env):
    client, _ = env
    _assert_problem(create(client, size=21 * 1024**3), 413, code="upload.too_large")


def test_missing_required_field_is_422(env):
    client, _ = env
    _assert_problem(client.post(f"/api/v1/jobs/{JOB}/video-uploads", json={"fileName": "clip.mp4"}), 422)


def test_unknown_field_is_422(env):
    client, _ = env
    _assert_problem(
        client.post(f"/api/v1/jobs/{JOB}/video-uploads", json={"fileName": "clip.mp4", "sizeBytes": SIZE, "bogus": 1}),
        422,
    )


def test_renewing_a_cancelled_upload_is_404(env):
    """Once an upload is cancelled its row is gone; renewing it is refused."""
    client, c = env
    uid = create(client).json()["uploadId"]
    assert client.delete(f"/api/v1/jobs/{JOB}/video-uploads/{uid}").status_code == 204
    _assert_problem(
        client.post(f"/api/v1/jobs/{JOB}/video-uploads/{uid}/sas"),
        404, code="upload.not_found",
    )


def test_completing_a_cancelled_upload_is_404(env):
    client, c = env
    uid = create(client).json()["uploadId"]
    assert client.delete(f"/api/v1/jobs/{JOB}/video-uploads/{uid}").status_code == 204
    _assert_problem(
        client.post(f"/api/v1/jobs/{JOB}/video-uploads/{uid}/complete"),
        404, code="upload.not_found",
    )


def test_cancelling_an_unknown_upload_is_404(env):
    client, _ = env
    _assert_problem(client.delete(f"/api/v1/jobs/{JOB}/video-uploads/ghost.mp4"), 404, code="upload.not_found")


def test_error_bodies_leak_no_stack_trace_or_internal_path(env):
    client, _ = env
    for res in (
        create(client, name="malware.exe"),
        create(client, size=0),
        client.get(f"/api/v1/jobs/{JOB}/video-uploads/missing.mp4"),
    ):
        text = res.text
        assert "Traceback" not in text
        assert ".py" not in text
        assert "site-packages" not in text
