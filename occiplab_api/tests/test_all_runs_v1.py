"""``GET /api/v1/runs``: every run of the caller across jobs, and nothing of anybody else's (#823)."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from cvf_core.domain.state_machine import RunState
from cvf_core.queue.messages import JobKind
from occiplab_api import model_evaluations as evaluations
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.storage import entities

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
MODEL = "train-" + "a" * 32
ALLOWED_KEYS = {
    "runId", "jobId", "kind", "state", "percent", "stage", "currentFrame", "totalFrames", "queuePosition", "queuedAt",
    "startedAt", "finishedAt", "error", "ended", "cancellable", "title", "jobName", "datasetId", "datasetName", "versionId",
    "versionName", "task", "score", "scoreName", "placement", "trainingRunId", "evaluationId", "exportId", "predictionId",
    "modelName", "modelRunNumber",
}


@pytest.fixture()
def env(fake_container):
    from occiplab_api.main import app

    with TestClient(app) as client:
        me = int(client.get("/api/v1/me").json()["userId"])
        yield client, fake_container, me, me + 7


def add_job(c, job_id: str, user_id: int, name: str = "") -> None:
    job = TrackingJob(job_id=job_id, video_file="clip.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
                      created_at="2026-01-01T00:00:00+00:00", updated_at="2026-01-01T00:00:00+00:00", user_id=user_id, name=name)
    c.job_repo.upsert(entities.job_to_entity(job))


def add_dataset(c, dataset_id: str, owner: int, name: str, jobs: list[str]) -> None:
    c.dataset_repo.upsert(entities.dataset_to_entity({"datasetId": dataset_id, "ownerUserId": owner, "name": name, "sourceJobIds": jobs}))


def add_version(c, job_id: str, version_id: str, dataset_id: str, number: int = 1, name: str = "") -> None:
    c.version_repo.upsert(entities.version_to_entity(job_id, {"versionId": version_id, "number": number, "name": name, "state": "ready", "datasetId": dataset_id}))


def add_training(c, run_id: str, job_id: str, version_id: str, **extra) -> None:
    training = c.services["training"]
    training._loaded = True
    training._runs[run_id] = {"annotationJobId": job_id, "versionId": version_id, "status": "COMPLETED", "settings": {"task": "detect", "epochs": 10},
                              "finalMetrics": {"map5095": 0.5}, **extra}


def add_run(c, user: int, kind: JobKind, job_id: str, attempt: str, state: RunState = RunState.COMPLETED, minutes: int = 0, **extra) -> RunRecord:
    run = RunRecord(job_id=job_id, attempt_id=attempt, kind=kind, user_id=user, state=state, queued_at=T0 + timedelta(minutes=minutes), **extra)
    assert c.run_repo.create(run.to_entity())
    return run


def ids(body) -> list[str]:
    return [i["runId"] for i in body["items"]]


def test_a_run_lists_with_its_job_dataset_and_version_names(env):
    client, c, me, _ = env
    add_job(c, "1001", me, "My clip")
    add_dataset(c, "ds_1", me, "Cars", ["1001"])
    add_version(c, "1001", "dsv_1", "ds_1", number=3, name="Night")
    run_id = "train-" + "b" * 32
    add_training(c, run_id, "1001", "dsv_1")
    add_run(c, me, JobKind.TRAINING_RUN, "1001", run_id, RunState.RUNNING, stage="training", progress=50.0)
    item = client.get("/api/v1/runs").json()["items"][0]
    assert set(item) <= ALLOWED_KEYS, set(item) - ALLOWED_KEYS
    assert (item["kind"], item["state"], item["jobName"], item["datasetId"], item["datasetName"]) == ("training", "RUNNING", "My clip", "ds_1", "Cars")
    assert (item["versionId"], item["versionName"], item["trainingRunId"], item["task"]) == ("dsv_1", "Night", run_id, "detect")
    assert (item["score"], item["scoreName"], item["cancellable"], item["ended"]) == (0.5, "map5095", True, False)
    assert item["title"] == "Training - Night"


def test_active_runs_come_first_then_the_newest(env):
    client, c, me, _ = env
    add_job(c, "1001", me)
    add_run(c, me, JobKind.TRACKING_RUN, "1001", "a-old", RunState.COMPLETED, minutes=1)
    add_run(c, me, JobKind.TRACKING_RUN, "1001", "b-new", RunState.FAILED, minutes=9)
    add_run(c, me, JobKind.QUALITY_RUN, "1001", "c-active", RunState.RUNNING, minutes=5)
    assert ids(client.get("/api/v1/runs").json()) == ["c-active", "b-new", "a-old"]


def test_filters_and_the_cursor_cover_every_run_once(env):
    client, c, me, _ = env
    add_job(c, "1001", me)
    states = [RunState.COMPLETED, RunState.FAILED, RunState.CANCELLED, RunState.RUNNING, RunState.QUEUED]
    for n in range(23):
        kind = JobKind.TRACKING_RUN if n % 2 else JobKind.QUALITY_RUN
        add_run(c, me, kind, "1001", f"r{n:03d}", states[n % 5], minutes=n % 6)  # equal times on purpose
    everything = ids(client.get("/api/v1/runs?limit=100").json())
    assert len(everything) == 23 and len(set(everything)) == 23
    seen, cursor = [], None
    while True:
        body = client.get("/api/v1/runs", params={"limit": 4, **({"cursor": cursor} if cursor else {})}).json()
        seen += ids(body)
        cursor = body["nextCursor"]
        if cursor is None:
            break
    assert seen == everything
    assert {i["kind"] for i in client.get("/api/v1/runs?kind=tracking&limit=100").json()["items"]} == {"tracking"}
    both = client.get("/api/v1/runs?kind=tracking&kind=quality&limit=100").json()["items"]
    assert len(both) == 23
    assert {i["state"] for i in client.get("/api/v1/runs?status=active&limit=100").json()["items"]} == {"RUNNING", "QUEUED"}
    assert {i["state"] for i in client.get("/api/v1/runs?status=failed&limit=100").json()["items"]} == {"FAILED"}
    assert {i["state"] for i in client.get("/api/v1/runs?status=completed&limit=100").json()["items"]} == {"COMPLETED"}
    assert {i["state"] for i in client.get("/api/v1/runs?status=cancelled&limit=100").json()["items"]} == {"CANCELLED"}


def test_a_completed_model_export_with_an_unreadable_result_counts_as_failed(env):
    client, c, me, _ = env
    add_job(c, "1001", me)
    add_run(c, me, JobKind.MODEL_EXPORT, "1001", "x-bad", RunState.COMPLETED, result={"junk": True})
    failed = client.get("/api/v1/runs?status=failed&limit=100").json()["items"]
    assert ids({"items": failed}) == ["x-bad"] and failed[0]["state"] == "FAILED"
    assert client.get("/api/v1/runs?status=completed&limit=100").json()["items"] == []


def test_bad_input_is_a_422(env):
    client, *_ = env
    for query in ("kind=nonsense", "status=running", "limit=0", "limit=101", "cursor=%25%25", "cursor=e30", "datasetId="):
        assert client.get(f"/api/v1/runs?{query}").status_code == 422, query
    assert client.get("/api/v1/runs").json() == {"items": [], "nextCursor": None}


def test_nobody_sees_a_run_or_a_name_of_the_other_user(env):
    client, c, me, other = env
    add_job(c, "1001", me, "Mine")
    add_dataset(c, "ds_me", me, "My data", ["1001"])
    add_version(c, "1001", "dsv_me", "ds_me")
    add_job(c, "2001", other, "Secret clip")
    add_dataset(c, "ds_b", other, "Secret data", ["2001"])
    add_version(c, "2001", "dsv_b", "ds_b", name="Secret version")
    add_run(c, me, JobKind.TRACKING_RUN, "1001", "mine-1", minutes=1)
    # B's runs: on a live job, on a deleted job that left a version, on a deleted job with nothing.
    add_run(c, other, JobKind.TRACKING_RUN, "2001", "b-live", RunState.RUNNING)
    add_run(c, other, JobKind.DATASET_EXPORT, "2002", "b-gone", RunState.RUNNING)
    add_run(c, other, JobKind.TRACKING_RUN, "2003", "b-gone-2")
    # A run row of mine that sits on B's job, and an evaluation of mine that names B's dataset and version.
    add_run(c, me, JobKind.TRACKING_RUN, "2001", "mine-on-b", minutes=2)
    evaluation = evaluations.new_evaluation_id()
    add_run(c, me, JobKind.MODEL_EVALUATE, "2001", evaluation, minutes=3)
    record = {"evaluationId": evaluation, "datasetId": "ds_b", "jobId": "2001", "versionId": "dsv_b", "modelRunId": MODEL, "userId": me, "split": "val",
              "modelClasses": ["car"], "versionClasses": ["car"], "placement": "machine", "weightsOrigin": "machine",
              "createdAt": "2026-01-01T00:00:00+00:00",
              "model": {"baseModel": "m", "family": "f", "task": "detect", "trainedOnDataset": "d", "trainedOnVersion": "v", "imageSize": 640, "weightsSha256": "a" * 64}}
    evaluations.write_record(c.blob_client, c.settings.blob.training_container, record)

    for query in ("", "?status=active", "?kind=tracking", "?limit=1", "?datasetId=ds_me", "?datasetId=ds_b"):
        body = client.get("/api/v1/runs" + query).json()
        text = str(body)
        assert not any(word in text for word in ("b-live", "b-gone", "Secret", "ds_b", "dsv_b", "mine-on-b", evaluation)), query
    assert ids(client.get("/api/v1/runs").json()) == ["mine-1"]
    assert client.get("/api/v1/runs?datasetId=ds_b").json() == {"items": [], "nextCursor": None}
    assert client.get("/api/v1/runs?datasetId=nothing").json() == {"items": [], "nextCursor": None}


def test_a_run_of_a_deleted_job_shows_only_while_its_version_is_kept(env):
    client, c, me, _ = env
    add_dataset(c, "ds_1", me, "Cars", ["1001"])
    add_version(c, "1001", "dsv_1", "ds_1", number=2)
    kept = "train-" + "c" * 32
    lost = "train-" + "d" * 32
    add_training(c, kept, "1001", "dsv_1")
    add_training(c, lost, "1003", "dsv_gone")
    add_run(c, me, JobKind.TRAINING_RUN, "1001", kept, minutes=2)
    add_run(c, me, JobKind.TRAINING_RUN, "1003", lost, minutes=3)
    add_run(c, me, JobKind.TRACKING_RUN, "1001", "tracking-of-deleted-job", minutes=4)
    items = client.get("/api/v1/runs").json()["items"]
    assert [i["runId"] for i in items] == [kept]
    assert (items[0]["jobName"], items[0]["datasetName"], items[0]["versionName"]) == (None, "Cars", "v2")
    assert [i["runId"] for i in client.get("/api/v1/runs?datasetId=ds_1").json()["items"]] == [kept]


def test_the_dataset_filter_follows_the_version_not_the_job(env):
    client, c, me, _ = env
    add_job(c, "1001", me)
    add_dataset(c, "ds_1", me, "One", ["1001"])
    add_dataset(c, "ds_2", me, "Two", ["1001"])
    add_version(c, "1001", "dsv_1", "ds_1")
    add_version(c, "1001", "dsv_2", "ds_2", number=2)
    for run_id, version in (("train-" + "e" * 32, "dsv_1"), ("train-" + "f" * 32, "dsv_2")):
        add_training(c, run_id, "1001", version)
        add_run(c, me, JobKind.TRAINING_RUN, "1001", run_id)
    add_run(c, me, JobKind.TRACKING_RUN, "1001", "tracking-on-two-datasets")
    one = client.get("/api/v1/runs?datasetId=ds_1").json()["items"]
    assert [i["versionId"] for i in one] == ["dsv_1"]  # the tracking run names no dataset: two list its job
    tracking = next(i for i in client.get("/api/v1/runs").json()["items"] if i["kind"] == "tracking")
    assert tracking["datasetId"] is None and tracking["datasetName"] is None


def test_worker_text_never_becomes_a_name_or_an_id(env):
    client, c, me, other = env
    add_job(c, "1001", me)
    add_dataset(c, "ds_b", other, "Secret data", ["2001"])
    run = add_run(c, me, JobKind.TRAINING_RUN, "1001", "train-" + "1" * 32, RunState.RUNNING)
    run.result = {"datasetId": "ds_b", "datasetName": "Secret data", "versionId": "dsv_b", "metrics": [{"epoch": 2}]}
    assert c.run_repo.update_if_match(run.to_entity(), None)
    item = client.get("/api/v1/runs").json()["items"][0]
    assert item["datasetId"] is None and item["datasetName"] is None and item["versionId"] is None
    assert "Secret" not in str(item)


def test_a_corrupt_row_is_skipped_not_a_500(env):
    client, c, me, _ = env
    add_job(c, "1001", me)
    add_run(c, me, JobKind.TRACKING_RUN, "1001", "good")
    c.run_repo._rows[("1001", "bad-kind")] = {"PartitionKey": "1001", "RowKey": "bad-kind", "kind": "nonsense", "userId": me, "state": "RUNNING"}
    c.run_repo._rows[("1001", "bad-state")] = {"PartitionKey": "1001", "RowKey": "bad-state", "kind": "tracking", "userId": me, "state": "???"}
    assert ids(client.get("/api/v1/runs").json()) == ["good"]


def test_a_machine_run_names_its_machine_and_a_cloud_run_has_no_placement(env):
    client, c, me, _ = env
    add_job(c, "1001", me)
    add_run(c, me, JobKind.TRACKING_RUN, "1001", "cloud", minutes=1)
    add_run(c, me, JobKind.TRACKING_RUN, "1001", "local", RunState.RUNNING, placement_type="machine", connector_id="conn-x")
    items = {i["runId"]: i for i in client.get("/api/v1/runs").json()["items"]}
    assert items["cloud"]["placement"] is None
    assert items["local"]["placement"]["type"] == "machine" and items["local"]["placement"]["machineId"] == "conn-x"
    assert items["local"]["placement"].get("machineName") is None  # not one of the caller's machines: no name is invented


def test_five_thousand_rows_answer_within_half_a_second(env):
    client, c, me, other = env
    add_job(c, "1001", me)
    add_job(c, "2001", other)
    for n in range(5000):
        owner, job = (me, "1001") if n % 2 else (other, "2001")
        add_run(c, owner, JobKind.TRACKING_RUN if n % 3 else JobKind.QUALITY_RUN, job, f"p{n:05d}", RunState.COMPLETED if n % 5 else RunState.RUNNING, minutes=n % 500)
    client.get("/api/v1/runs")  # warm
    started = time.perf_counter()
    body = client.get("/api/v1/runs?limit=100").json()
    elapsed = time.perf_counter() - started
    print(f"5000 rows, 2500 of the caller's: {elapsed * 1000:.0f} ms")
    assert len(body["items"]) == 100 and body["nextCursor"]
    assert elapsed < 0.5
