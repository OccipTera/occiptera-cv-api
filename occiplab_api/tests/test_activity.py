"""What is running in the background: shown on job cards and in /me/activity."""

import asyncio

import pytest
from fastapi.testclient import TestClient

from cvf_core.domain.state_machine import RunState
from cvf_core.queue.messages import JobKind
from occiplab_api.activity import activity_for
from occiplab_api.dispatch.runs import RunRecord


@pytest.fixture()
def client(fake_container):
    from occiplab_api.main import app

    with TestClient(app) as test_client:
        yield test_client, fake_container


def _run(kind: JobKind, job_id: str = "1001", progress: float = 42.0, state: RunState = RunState.RUNNING) -> RunRecord:
    return RunRecord(job_id=job_id, attempt_id="01HZZZZZZZZZZZZZZZZZZZZZZZ", kind=kind, user_id=1, state=state, progress=progress, stage="training")


def test_each_kind_of_work_is_named_and_internal_kinds_are_left_out():
    runs = [_run(JobKind.TRACKING_RUN), _run(JobKind.TRAINING_RUN), _run(JobKind.QUALITY_RUN), _run(JobKind.REANCHOR_RUN), _run(JobKind.MEDIA_PROBE), _run(JobKind.DATASET_PREPARE)]
    assert [a["kind"] for a in activity_for(runs)] == ["tracking", "training", "quality", "reanchor"]
    first = activity_for(runs)[0]
    # The percent is the run's overall weighted percent (Q27): stage "training"
    # is the tracking band (5-90), so a stage-local 42% is 5 + 85*0.42 overall.
    assert first["percent"] == 40.7 and first["state"] == "RUNNING" and first["jobId"] == "1001"


def test_my_activity_lists_only_my_active_runs_and_is_empty_when_idle(client):
    test_client, container = client
    # What ended is a notification now, not part of the activity list: an idle user gets an empty list.
    assert test_client.get("/api/v1/me/activity").json() == {"items": []}
    me = test_client.get("/api/v1/me").json()
    runs = container.services["runs"]
    mine = _run(JobKind.TRAINING_RUN)
    mine.user_id = int(me["userId"])
    other = _run(JobKind.TRACKING_RUN, job_id="2002")
    other.user_id = int(me["userId"]) + 99
    for record in (mine, other):
        assert container.run_repo.create(record.to_entity())
    items = test_client.get("/api/v1/me/activity").json()["items"]
    assert [(item["jobId"], item["kind"]) for item in items] == [("1001", "training")]  # not the other user's tracking run
    assert asyncio.run(runs.list_active_runs(int(me["userId"]))) != []


def test_other_users_work_is_never_listed(client):
    """A run that belongs to another user never appears in this user's activity, whatever its state."""
    test_client, container = client
    me = test_client.get("/api/v1/me").json()
    other_uid = int(me["userId"]) + 5
    for attempt, state in (("01HZZZZZZZZZZZZZZZZZZZZZAA", RunState.RUNNING), ("01HZZZZZZZZZZZZZZZZZZZZZAB", RunState.COMPLETED)):
        record = _run(JobKind.TRACKING_RUN, job_id="2002", state=state)
        record.attempt_id = attempt
        record.user_id = other_uid
        assert container.run_repo.create(record.to_entity())
    assert test_client.get("/api/v1/me/activity").json()["items"] == []


def _evaluation_record(job_id: str, evaluation_id: str, dataset_id: str, version_id: str) -> dict:
    return {
        "evaluationId": evaluation_id, "datasetId": dataset_id, "jobId": job_id, "versionId": version_id,
        "modelRunId": "train-" + "a" * 32, "userId": 1, "split": "val", "modelClasses": ["car"], "versionClasses": ["car"],
        "model": {"baseModel": "yolo26n", "family": "yolo26", "task": "detect", "trainedOnDataset": "d", "trainedOnVersion": "v",
                  "imageSize": 640, "weightsSha256": "a" * 64},
        "placement": "machine", "weightsOrigin": "machine", "createdAt": "2026-01-01T00:00:00+00:00",
    }


def test_an_evaluation_in_the_activity_names_its_dataset_and_version(client):
    """Home opens an evaluation from the dataset and version its record names."""
    from occiplab_api import model_evaluations as store

    test_client, container = client
    me = test_client.get("/api/v1/me").json()
    evaluation_id = store.new_evaluation_id()
    run = _run(JobKind.MODEL_EVALUATE)
    run.attempt_id, run.user_id = evaluation_id, int(me["userId"])
    assert container.run_repo.create(run.to_entity())
    blob, bucket = container.blob_client, container.settings.blob.training_container
    items = test_client.get("/api/v1/me/activity").json()["items"]
    assert [i["kind"] for i in items] == ["evaluation"] and items[0]["datasetId"] is None and items[0]["versionId"] is None  # no record yet
    store.write_record(blob, bucket, _evaluation_record("1001", evaluation_id, "ds-1", "v-1"))
    item = test_client.get("/api/v1/me/activity").json()["items"][0]
    assert (item["kind"], item["datasetId"], item["versionId"]) == ("evaluation", "ds-1", "v-1")


def _training_activity(container, me, result, settings):
    run = _run(JobKind.TRAINING_RUN)
    run.attempt_id, run.user_id, run.result = "train-" + "a" * 32, me, result
    assert container.run_repo.create(run.to_entity())
    training = container.services["training"]
    training._loaded = True
    training._runs[run.attempt_id] = {"annotationJobId": "1001", "settings": settings, "status": "TRAINING"}


@pytest.mark.parametrize("metrics, settings, expected", [
    ([{"epoch": 1}, {"epoch": 4}], {"epochs": 10}, (4, 10)),
    ([{"epoch": 4.0}], {"epochs": 10}, (4, 10)),
    ([{"epoch": "4"}], {"epochs": 10}, (None, 10)),
    ([{"epoch": 99999999999}], {"epochs": 10}, (None, 10)),
    ([{"epoch": 11}], {"epochs": 10}, (None, 10)),
    ([{"epoch": True}], {"epochs": 10}, (None, 10)),
    ([{"epoch": 0}], {"epochs": 10}, (None, 10)),
    ([{"epoch": 2.5}], {"epochs": 10}, (None, 10)),
    ([{"epoch": float("nan")}], {"epochs": 10}, (None, 10)),
    ([{"epoch": 3}], {"epochs": "many"}, (3, None)),
    ("not a list", {"epochs": 10}, (None, 10)),
    ([["epoch"], 5], {"epochs": 10}, (None, 10)),
])
def test_a_bad_epoch_is_left_out_and_never_fails_the_list(client, metrics, settings, expected):
    test_client, container = client
    me = int(test_client.get("/api/v1/me").json()["userId"])
    _training_activity(container, me, {"metrics": metrics}, settings)
    response = test_client.get("/api/v1/me/activity")
    assert response.status_code == 200
    item = response.json()["items"][0]
    assert (item.get("epoch"), item.get("totalEpochs")) == expected
    assert item["runId"] == "train-" + "a" * 32


def test_the_activity_says_where_a_run_works(client):
    test_client, container = client
    me = int(test_client.get("/api/v1/me").json()["userId"])
    cloud, local = _run(JobKind.TRACKING_RUN), _run(JobKind.QUALITY_RUN)
    cloud.user_id = local.user_id = me
    local.attempt_id, local.placement_type, local.connector_id = "01HZZZZZZZZZZZZZZZZZZZZZZY", "machine", "conn-1"
    for record in (cloud, local):
        assert container.run_repo.create(record.to_entity())
    items = {i["kind"]: i for i in test_client.get("/api/v1/me/activity").json()["items"]}
    assert items["tracking"]["placement"] is None and items["tracking"]["epoch"] is None
    assert items["quality"]["placement"]["type"] == "machine" and items["quality"]["placement"]["machineId"] == "conn-1"
