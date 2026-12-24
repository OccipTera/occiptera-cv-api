"""The v1 training-run endpoints (shape, ownership, idempotency, redirect)."""

import pytest
from fastapi.testclient import TestClient

from cvf_core.blob import keys
from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from occiplab_api.services.training_service import TrainingService
from occiplab_api.storage import entities

JOB = "1001"
RUN = {
    "runId": "run-1", "status": "TRAINING", "percent": 12.5, "jobId": JOB, "modelId": "yolo11n.pt",
    "modelPath": None, "error": None, "startedAt": "2026-11-14T00:00:00+00:00", "finishedAt": None,
}


def seed(c, job_id=JOB, user_id=None):
    from occiplab_api.auth.service import USER_ID_BASE

    job = TrackingJob(
        job_id=job_id, video_file="v.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00",
        user_id=user_id if user_id is not None else USER_ID_BASE,
    )
    c.job_repo.upsert(entities.job_to_entity(job))


@pytest.fixture()
def env(fake_container, monkeypatch):
    from occiplab_api.main import app

    started = []
    stopped = []
    runs = {"run-1": dict(RUN)}

    async def start(self, job_id, model_id, family, parameters, preset, preset_changed, version_id=None, owner_user_id=None):
        started.append((job_id, model_id, parameters.get("epochs")))
        return "run-1"

    async def list_runs(self, job_ids=None):
        return [r for r in runs.values() if job_ids is None or r["jobId"] in job_ids]

    async def run_job(self, run_id):
        return runs[run_id]["jobId"] if run_id in runs else None

    async def metrics(self, run_id):
        return {"runId": run_id, "epochs": [1, 2], "modelPath": runs[run_id]["modelPath"]} if run_id in runs else None

    async def stop(self, run_id):
        stopped.append(run_id)
        return "CANCELLING"

    for name, fn in [("start_training", start), ("list_runs", list_runs), ("get_run_job_id", run_job),
                     ("get_run_metrics", metrics), ("stop_training", stop)]:
        monkeypatch.setattr(TrainingService, name, fn)
    seed(fake_container)
    with TestClient(app) as client:
        yield client, fake_container, started, stopped, runs


BODY = {"modelId": "yolov8n", "epochs": 5}


def test_start_returns_202_and_a_location(env):
    client, _, started, *_ = env
    res = client.post(f"/api/v1/jobs/{JOB}/training-runs", json=BODY)
    assert res.status_code == 202
    assert res.headers["location"] == "/api/v1/training-runs/run-1"
    assert res.json()["runId"] == "run-1" and res.json()["status"] == "TRAINING"
    assert started == [(JOB, "yolov8n", 5)]


def test_a_retry_with_the_same_key_starts_one_run(env):
    client, _, started, *_ = env
    headers = {"Idempotency-Key": "abc"}
    client.post(f"/api/v1/jobs/{JOB}/training-runs", json=BODY, headers=headers)
    again = client.post(f"/api/v1/jobs/{JOB}/training-runs", json=BODY, headers=headers)
    assert again.status_code == 202 and len(started) == 1


def test_unknown_body_fields_and_bad_numbers_are_422(env):
    client, *_ = env
    assert client.post(f"/api/v1/jobs/{JOB}/training-runs", json={**BODY, "nope": 1}).status_code == 422
    assert client.post(f"/api/v1/jobs/{JOB}/training-runs", json={**BODY, "epochs": 0}).status_code == 422


def test_list_get_and_include_metrics(env):
    client, *_ = env
    listed = client.get("/api/v1/training-runs", params={"jobId": JOB}).json()
    assert [r["runId"] for r in listed] == ["run-1"]
    assert client.get("/api/v1/training-runs", params={"status": "completed"}).json() == []
    one = client.get("/api/v1/training-runs/run-1").json()
    assert one["metrics"] is None and one["percent"] == 12.5
    assert client.get("/api/v1/training-runs/run-1", params={"include": "metrics"}).json()["metrics"]["epochs"] == [1, 2]
    assert client.get("/api/v1/training-runs/run-1", params={"include": "x"}).status_code == 400


def test_cancel(env):
    client, _, _, stopped, _ = env
    assert client.post("/api/v1/training-runs/run-1/cancel").status_code == 202
    assert stopped == ["run-1"]


def test_another_users_run_and_job_are_404(env):
    from occiplab_api.auth.service import USER_ID_BASE

    client, c, _, _, runs = env
    seed(c, "9999", USER_ID_BASE + 3)
    runs["run-9"] = {**RUN, "runId": "run-9", "jobId": "9999"}
    assert client.get("/api/v1/training-runs/run-9").status_code == 404
    assert client.post("/api/v1/training-runs/run-9/cancel").status_code == 404
    assert client.post("/api/v1/jobs/9999/training-runs", json=BODY).status_code == 404
    assert [r["runId"] for r in client.get("/api/v1/training-runs").json()] == ["run-1"]


def test_model_download_redirects_with_302(env):
    client, c, _, _, runs = env
    container = c.settings.blob.training_container
    key = keys.training_key("run-1", "models/best.pt")
    c.blob_client.ensure_containers([container])
    c.blob_client.upload_bytes(b"weights", container, key)
    runs["run-1"]["modelPath"] = f"blob://{container}/{key}"
    res = client.get("/api/v1/training-runs/run-1/artifacts/model", follow_redirects=False)
    assert res.status_code == 302 and res.headers["location"]
    as_json = client.get("/api/v1/training-runs/run-1/artifacts/model", params={"redirect": "false"})
    assert as_json.status_code == 200 and as_json.json()["url"] == res.headers["location"]


def test_catalog_lists_the_base_models(env):
    client, *_ = env
    from occiplab_api.services.training_service import ALLOWED_MODELS

    ids = [m["id"] for m in client.get("/api/v1/catalog/training-models").json()]
    assert ids == list(ALLOWED_MODELS)
