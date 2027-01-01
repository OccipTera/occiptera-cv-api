"""Guards on the machines service: a removal that sticks, a hold-out that outlives a heartbeat, a pairing that is recorded."""

from __future__ import annotations

import asyncio
from datetime import timedelta

from cvf_core.queue.messages import JobKind
from occiplab_api.compute.credentials import hash_code, normalize_code
from occiplab_api.dispatch.runs import RunRecord, utcnow
from occiplab_api.tests.test_connector_fixtures import env, pair_machine  # noqa: F401


def _service(container):
    return container.services["compute"]


def test_a_pairing_records_which_connector_used_the_code(env):
    client, container, fakes = env
    code = client.post("/api/v1/compute/pairing-codes").json()["code"]
    res = client.post("/connector/v1/pair", json={"code": code, "machine": {"name": "Desk PC", "connectorVersion": "0.1.0"}})
    row = fakes["pairing_repo"].get(hash_code(normalize_code(code)))
    assert row["connectorId"] == res.json()["connectorId"] and row["usedAt"]


def test_a_removal_sticks_even_when_a_heartbeat_wins_the_write_first(env):
    client, container, fakes = env
    paired = pair_machine(client)
    repo = fakes["connector_repo"]
    real = repo.update_if_match
    lost = {"n": 0}

    def flaky(entity, etag):
        if entity.get("status") == "revoked" and lost["n"] == 0:
            lost["n"] += 1
            return False  # someone else wrote the row first
        return real(entity, etag)

    repo.update_if_match = flaky
    asyncio.run(_service(container).revoke(paired["poolId"], paired["connectorId"]))
    assert lost["n"] == 1
    row = repo.get(paired["poolId"], paired["connectorId"])
    assert row["status"] == "revoked" and row["revokedAt"]


def test_a_held_out_machine_stays_held_out_after_its_next_heartbeat(env):
    client, container, fakes = env
    paired = pair_machine(client)
    repo = fakes["connector_repo"]
    row = repo.get(paired["poolId"], paired["connectorId"])
    until = (utcnow() + timedelta(minutes=5)).isoformat()
    repo.update_if_match({"PartitionKey": paired["poolId"], "RowKey": paired["connectorId"], "status": "busy", "busyUntil": until}, row["etag"])
    headers = {"Authorization": f"Connector {paired['credential']}"}
    client.post("/connector/v1/heartbeat", json={"connectorVersion": "0.1.0", "status": "idle", "capabilities": {}}, headers=headers)
    connector = asyncio.run(_service(container).get_connector(paired["poolId"], paired["connectorId"]))
    assert connector.status == "idle"                      # what it reported
    assert _service(container).busy_until(connector) is not None  # but it is still held out


def test_a_held_out_machine_waits_instead_of_spinning(env):
    client, container, fakes = env
    paired = pair_machine(client)
    repo = fakes["connector_repo"]
    row = repo.get(paired["poolId"], paired["connectorId"])
    until = (utcnow() + timedelta(minutes=5)).isoformat()
    repo.update_if_match({"PartitionKey": paired["poolId"], "RowKey": paired["connectorId"], "status": "busy", "busyUntil": until}, row["etag"])
    import time

    started = time.monotonic()
    res = client.post(
        "/connector/v1/assignments:next",
        json={"freeGpus": [], "roles": ["tracking"], "kinds": ["tracking.run"]},
        headers={"Authorization": f"Connector {paired['credential']}"},
    )
    assert res.status_code == 204
    assert time.monotonic() - started >= 0.15  # the injected poll window is 0.2 s


def test_the_release_streak_survives_heartbeats_so_slow_releases_still_hold_a_broken_machine_out(env):
    client, container, fakes = env
    paired = pair_machine(client)
    repo = fakes["connector_repo"]
    headers = {"Authorization": f"Connector {paired['credential']}"}
    row = repo.get(paired["poolId"], paired["connectorId"])
    repo.update_if_match({"PartitionKey": paired["poolId"], "RowKey": paired["connectorId"], "releaseStreak": 2}, row["etag"])
    client.post("/connector/v1/heartbeat", json={"connectorVersion": "0.1.0", "status": "idle", "capabilities": {}}, headers=headers)
    assert repo.get(paired["poolId"], paired["connectorId"])["releaseStreak"] == 2  # a heartbeat does not reset it


def test_a_heartbeat_records_what_the_machine_is_running_and_the_list_shows_its_workloads(env):
    client, container, fakes = env
    paired = pair_machine(client)
    headers = {"Authorization": f"Connector {paired['credential']}"}
    client.post(
        "/connector/v1/heartbeat",
        json={"connectorVersion": "0.1.0", "status": "busy", "running": [{"jobId": "1004", "attemptId": "A1", "containerState": "running"}],
              "capabilities": {}},
        headers=headers,
    )
    connector = asyncio.run(_service(container).get_connector(paired["poolId"], paired["connectorId"]))
    assert connector.running == [{"jobId": "1004", "attemptId": "A1"}]
    # The list shows the run only when its row belongs to this machine and this person.
    fakes["run_repo"].create(RunRecord(
        job_id="1004", attempt_id="A1", kind=JobKind.TRACKING_RUN, user_id=1000, connector_id=paired["connectorId"],
    ).to_entity())
    # The list route carries the workloads the server will send this machine (its descriptors' defaults until it is set).
    item = client.get("/api/v1/compute/machines").json()["items"][0]
    assert {"tracking.run", "reanchor.run", "training.run"} <= set(item["allowedKinds"])
    assert item["currentRun"]["jobId"] == "1004"
    assert item["currentRun"]["runId"] == "A1"
