"""What is running in the background: shown on job cards and in /me/activity."""

import asyncio

import pytest
from fastapi.testclient import TestClient

from foundry_api.activity import activity_for
from foundry_api.dispatch.messages import JobKind
from foundry_api.dispatch.runs import RunRecord
from foundry_api.dispatch.state_machine import RunState


@pytest.fixture()
def client(fake_container):
    from foundry_api.main import app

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
