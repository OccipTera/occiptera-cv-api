"""Which run a machine is working on (#867).

The machines list sends the id (and GPU) of the run a linked machine is working
on, and shows nothing for a run that is not this machine's or this person's.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from cvf_core.queue.messages import JobKind
from occiplab_api.api.v1.compute import reset_code_rate_limit
from occiplab_api.api.v1.me import router as me_router
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.tests.test_connector_fixtures import build_env, pair_machine


@pytest.fixture()
def env(tmp_path):
    """The compute + connector app over fakes (machines enabled, user 1000), plus the /me router."""
    reset_code_rate_limit()
    app, container, fakes = build_env(tmp_path)
    app.include_router(me_router)
    with TestClient(app) as client:
        yield client, container, fakes


def _create_run(fakes, *, job_id, attempt_id, user_id, connector_id, device_id="", kind=JobKind.TRACKING_RUN):
    fakes["run_repo"].create(RunRecord(
        job_id=job_id, attempt_id=attempt_id, kind=kind, user_id=user_id,
        connector_id=connector_id, requested_device_id=device_id,
    ).to_entity())


def _heartbeat(client, paired, running):
    res = client.post(
        "/connector/v1/heartbeat",
        json={"connectorVersion": "0.1.0", "status": "busy", "running": running, "capabilities": {}},
        headers={"Authorization": f"Connector {paired['credential']}"},
    )
    assert res.status_code == 200, res.text


def _machines(client):
    return {m["machineId"]: m for m in client.get("/api/v1/compute/machines").json()["items"]}


def test_own_run_on_this_machine_shows_job_kind_run_and_device(env):
    client, container, fakes = env
    paired = pair_machine(client, name="Desk PC")
    _create_run(fakes, job_id="1004", attempt_id="A1", user_id=1000, connector_id=paired["connectorId"], device_id="GPU-0")
    _heartbeat(client, paired, [{"jobId": "1004", "attemptId": "A1"}])
    item = _machines(client)[paired["connectorId"]]
    assert item["currentRun"]["jobId"] == "1004"
    assert item["currentRun"]["kind"] == "tracking.run"
    assert item["currentRun"]["runId"] == "A1"
    assert item["currentRun"]["deviceId"] == "GPU-0"


def test_device_id_is_null_when_the_run_asked_for_no_gpu(env):
    client, container, fakes = env
    paired = pair_machine(client, name="Desk PC")
    _create_run(fakes, job_id="1004", attempt_id="A1", user_id=1000, connector_id=paired["connectorId"], device_id="")
    _heartbeat(client, paired, [{"jobId": "1004", "attemptId": "A1"}])
    item = _machines(client)[paired["connectorId"]]
    assert item["currentRun"]["runId"] == "A1"
    assert item["currentRun"]["deviceId"] is None


def test_a_run_of_another_person_is_not_shown(env):
    client, container, fakes = env
    paired = pair_machine(client, name="Desk PC")
    _create_run(fakes, job_id="1004", attempt_id="A1", user_id=2000, connector_id=paired["connectorId"], device_id="")
    _heartbeat(client, paired, [{"jobId": "1004", "attemptId": "A1"}])
    assert _machines(client)[paired["connectorId"]]["currentRun"] is None


def test_a_run_of_another_machine_is_not_shown(env):
    client, container, fakes = env
    paired = pair_machine(client, name="Desk PC")
    _create_run(fakes, job_id="1004", attempt_id="A1", user_id=1000, connector_id="other-machine", device_id="")
    _heartbeat(client, paired, [{"jobId": "1004", "attemptId": "A1"}])
    assert _machines(client)[paired["connectorId"]]["currentRun"] is None


def test_a_missing_run_is_not_shown(env):
    client, container, fakes = env
    paired = pair_machine(client, name="Desk PC")
    _heartbeat(client, paired, [{"jobId": "1004", "attemptId": "A1"}])
    assert _machines(client)[paired["connectorId"]]["currentRun"] is None


def test_the_activity_entry_carries_the_same_run_id_as_the_machine_list(env):
    client, container, fakes = env
    paired = pair_machine(client, name="Desk PC")
    _create_run(fakes, job_id="1004", attempt_id="A1", user_id=1000, connector_id=paired["connectorId"], device_id="")
    _heartbeat(client, paired, [{"jobId": "1004", "attemptId": "A1"}])
    machine_run = _machines(client)[paired["connectorId"]]["currentRun"]
    entry = next(e for e in client.get("/api/v1/me/activity").json()["items"] if e["jobId"] == "1004")
    assert entry["runId"] == machine_run["runId"]