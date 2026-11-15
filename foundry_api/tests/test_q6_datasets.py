"""Q6: HTTP error paths for the /api/v1 dataset area.

Covers what the API must refuse for datasets: another user's job (404), a job
with no dataset (404 problem+json), bad input (400/415/413, no leak), and the
wrong-state refusals (deleting a missing video, deleting a running job's video).
"""

import pytest
from fastapi.testclient import TestClient

from foundry_api.blob import keys
from foundry_api.models import TrackingJob, TrackingJobStatus
from foundry_api.storage import entities

PROBLEM = "application/problem+json"
JOB = "1001"


def seed(c, job_id=JOB, user_id=None, video_file="v.mp4", status=TrackingJobStatus.COMPLETED):
    from foundry_api.auth.service import USER_ID_BASE

    job = TrackingJob(
        job_id=job_id, video_file=video_file, output_dir="x", objects=[], status=status,
        draft=False, created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00",
        user_id=user_id if user_id is not None else USER_ID_BASE,
    )
    c.job_repo.upsert(entities.job_to_entity(job))


def publish_dataset(c, job_id=JOB):
    """A tiny dataset in Blob so the browse routes have something to read."""
    c.blob_client.upload_bytes(b"[]", c.settings.blob.dataset_container, keys.dataset_key(job_id, "objects.json"))
    c.blob_client.upload_bytes(b"0 0.5 0.5 0.2 0.2\n", c.settings.blob.dataset_container,
                               keys.dataset_key(job_id, "labels/000000.txt"))


@pytest.fixture()
def env(fake_container):
    from foundry_api.main import app

    c = fake_container
    seed(c)
    publish_dataset(c)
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


def test_another_users_job_is_404_on_every_endpoint(env):
    from foundry_api.auth.service import USER_ID_BASE

    client, c = env
    seed(c, "9999", USER_ID_BASE + 3)
    publish_dataset(c, "9999")
    for res in (
        client.get("/api/v1/jobs/9999/dataset"),
        client.get("/api/v1/jobs/9999/dataset/files"),
        client.get("/api/v1/jobs/9999/dataset/files/content", params={"path": "objects.json"}),
        client.post("/api/v1/jobs/9999/dataset-links", json={"paths": ["objects.json"]}),
        client.delete("/api/v1/jobs/9999/video"),
    ):
        assert res.status_code == 404, res.request.url


def test_job_without_a_dataset_is_404(env):
    client, c = env
    seed(c, "2001")  # no dataset blobs published
    _assert_problem(client.get("/api/v1/jobs/2001/dataset"), 404, code="dataset.not_found")
    _assert_problem(client.get("/api/v1/jobs/2001/dataset/files"), 404, code="dataset.not_found")


def test_unknown_folder_is_404(env):
    client, _ = env
    _assert_problem(
        client.get(f"/api/v1/jobs/{JOB}/dataset/files", params={"path": "nope"}),
        404, code="dataset.folder_not_found",
    )


def test_path_traversal_is_refused(env):
    client, _ = env
    assert client.get(f"/api/v1/jobs/{JOB}/dataset/files", params={"path": "../x"}).status_code in (400, 404)
    assert client.get(
        f"/api/v1/jobs/{JOB}/dataset/files/content", params={"path": "../../etc/passwd"}
    ).status_code in (400, 404)


def test_unpreviewable_file_type_is_415(env):
    client, c = env
    c.blob_client.upload_bytes(b"\x00\x01binary", c.settings.blob.dataset_container,
                               keys.dataset_key(JOB, "labels/secret.bin"))
    _assert_problem(
        client.get(f"/api/v1/jobs/{JOB}/dataset/files/content", params={"path": "labels/secret.bin"}),
        415, code="file.unsupported_type",
    )


def test_file_too_large_to_preview_is_413(env):
    client, c = env
    c.blob_client.upload_bytes(
        b"x" * (11 * 1024 * 1024), c.settings.blob.dataset_container,
        keys.dataset_key(JOB, "labels/huge.txt"),
    )
    _assert_problem(
        client.get(f"/api/v1/jobs/{JOB}/dataset/files/content", params={"path": "labels/huge.txt"}),
        413, code="file.too_large",
    )


def test_missing_file_is_404(env):
    client, _ = env
    _assert_problem(
        client.get(f"/api/v1/jobs/{JOB}/dataset/files/content", params={"path": "labels/none.txt"}),
        404, code="dataset.file_not_found",
    )


def test_dataset_links_with_empty_paths_is_422(env):
    client, _ = env
    _assert_problem(client.post(f"/api/v1/jobs/{JOB}/dataset-links", json={"paths": []}), 422)


def test_dataset_links_with_too_many_paths_is_422(env):
    client, _ = env
    _assert_problem(client.post(f"/api/v1/jobs/{JOB}/dataset-links", json={"paths": ["a"] * 201}), 422)


def test_delete_video_with_no_video_is_404(env):
    client, c = env
    seed(c, "3001", video_file="")
    _assert_problem(client.delete("/api/v1/jobs/3001/video"), 404, code="video.not_found")


def test_delete_video_of_a_running_job_is_409(env):
    client, c = env
    seed(c, "4001", video_file="v.mp4", status=TrackingJobStatus.TRACKING)
    _assert_problem(client.delete("/api/v1/jobs/4001/video"), 409)


def test_error_bodies_leak_no_stack_trace_or_internal_path(env):
    client, c = env
    c.blob_client.upload_bytes(b"\x00\x01binary", c.settings.blob.dataset_container,
                               keys.dataset_key(JOB, "labels/secret.bin"))
    for res in (
        client.get("/api/v1/jobs/nope/dataset"),
        client.get(f"/api/v1/jobs/{JOB}/dataset/files/content", params={"path": "labels/secret.bin"}),
        client.post(f"/api/v1/jobs/{JOB}/dataset-links", json={"paths": []}),
    ):
        text = res.text
        assert "Traceback" not in text
        assert ".py" not in text
        assert "site-packages" not in text
