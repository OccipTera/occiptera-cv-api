"""Plan 05: the v1 tracking-run endpoints on the real run service, with fake storage."""


import pytest
from fastapi.testclient import TestClient

from cvf_core.domain.models import ObjectTrack, TrackingJob, TrackingJobStatus
from foundry_api.storage import entities

JOB = "1001"
OBJECT = {
    "object_id": 1, "class_id": 0, "class_name": "car", "start_frame": 0,
    "initial_bbox": {"x1": 1, "y1": 1, "x2": 20, "y2": 20}, "reanchors": [],
}


def seed(c, job_id=JOB, user_id=None, video_file="v.mp4", with_object=True):
    from foundry_api.auth.service import USER_ID_BASE

    job = TrackingJob(
        job_id=job_id, video_file=video_file, output_dir="x", objects=[], status=TrackingJobStatus.QUEUED,
        draft=True, created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00",
        user_id=user_id if user_id is not None else USER_ID_BASE,
    )
    c.job_repo.upsert(entities.job_to_entity(job))
    if with_object:
        c.object_repo.upsert(entities.object_to_entity(job_id, ObjectTrack.from_dict(OBJECT)))
        c.class_repo.upsert(entities.class_to_entity(job_id, {"id": "0", "name": "car", "color": "#fff"}))


@pytest.fixture()
def env(fake_container):
    from foundry_api.main import app

    c = fake_container
    seed(c)
    with TestClient(app) as client:
        yield client, c


def start(client, job=JOB, key=None, **body):
    headers = {"Idempotency-Key": key} if key else {}
    return client.post(f"/api/v1/jobs/{job}/tracking-runs", json=body, headers=headers)


def test_starting_returns_202_with_a_location_and_a_queued_run(env):
    client, _ = env
    res = start(client, modelId="base_plus")
    assert res.status_code == 202
    body = res.json()
    assert body["state"] == "QUEUED" and body["queuePosition"] == 1
    assert res.headers["location"] == f"/api/v1/jobs/{JOB}/tracking-runs/{body['runId']}"
    assert client.get(res.headers["location"]).json()["runId"] == body["runId"]


def test_a_second_start_while_running_is_a_409(env):
    client, _ = env
    assert start(client).status_code == 202
    assert start(client).status_code == 409


def test_the_same_idempotency_key_returns_the_same_run(env):
    client, _ = env
    first = start(client, key="k1", modelId="m")
    again = start(client, key="k1", modelId="m")
    assert again.status_code == 202 and again.json()["runId"] == first.json()["runId"]
    assert start(client, key="k1", modelId="other").status_code == 422


def test_the_same_idempotency_key_with_a_different_body_is_refused(env):
    client, _ = env
    assert start(client, key="k-1", modelId="base_plus").status_code == 202
    assert start(client, key="k-1", modelId="tiny").status_code == 422


def test_an_oversized_idempotency_key_is_refused(env):
    client, _ = env
    assert start(client, key="x" * 300).status_code == 422


def test_a_job_without_video_or_objects_is_refused(env):
    client, c = env
    seed(c, "2001", video_file="")
    seed(c, "2002", with_object=False)
    assert start(client, "2001").status_code == 422
    assert start(client, "2002").status_code == 422


def test_queue_position_counts_runs_ahead(env):
    client, c = env
    seed(c, "2001")
    first = start(client).json()
    second = start(client, "2001").json()
    assert (first["queuePosition"], second["queuePosition"]) == (1, 2)


def test_another_users_job_is_404(env):
    from foundry_api.auth.service import USER_ID_BASE

    client, c = env
    seed(c, "9999", USER_ID_BASE + 3)
    assert start(client, "9999").status_code == 404
    assert client.get("/api/v1/jobs/9999/tracking-runs").status_code == 404


def test_cancel_a_queued_run(env):
    client, _ = env
    run = start(client).json()
    res = client.post(f"/api/v1/jobs/{JOB}/tracking-runs/{run['runId']}/cancel")
    assert res.status_code == 202 and res.json()["state"] in ("CANCELLED", "CANCELLING")
    assert client.get(f"/api/v1/jobs/{JOB}/tracking-runs").json()[0]["runId"] == run["runId"]


def test_unknown_run_is_404(env):
    client, _ = env
    assert client.get(f"/api/v1/jobs/{JOB}/tracking-runs/nope").status_code == 404


def test_without_queue_dispatch_the_endpoint_is_unavailable(fake_container):
    from foundry_api.main import app

    seed(fake_container)
    fake_container.services.pop("runs")
    with TestClient(app) as client:
        assert start(client).status_code == 503
