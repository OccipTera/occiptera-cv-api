"""The placement columns on JobRuns rows: a machine run carries them, an old row reads as cloud."""

import asyncio
from datetime import datetime, timezone

from cvf_core.domain.state_machine import RunState
from cvf_core.queue.messages import JobKind
from occiplab_api.compute.placement import Placement
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.tests.test_connector_fixtures import (  # noqa: F401  (env is a fixture)
    env,
    pair_machine,
)


def test_a_machine_run_round_trips_its_placement_columns():
    record = RunRecord(
        job_id="1001",
        attempt_id="attempt-1",
        kind=JobKind.TRACKING_RUN,
        user_id=1000,
        state=RunState.QUEUED,
        queued_at=datetime(2026, 11, 25, 12, 0, 0, tzinfo=timezone.utc),
        placement_type="machine",
        pool_id="pool-1",
        requested_machine_id="AG-DESK-PC",
        connector_id="conn-1",
        runtime="tracking:1.0.0",
    )
    back = RunRecord.from_entity(record.to_entity())
    assert back.placement_type == "machine"
    assert back.on_machine is True
    assert back.pool_id == "pool-1"
    assert back.requested_machine_id == "AG-DESK-PC"
    assert back.connector_id == "conn-1"
    assert back.runtime == "tracking:1.0.0"
    assert back.queued_at == record.queued_at


def test_a_machine_run_round_trips_its_requested_device_id():
    record = RunRecord(
        job_id="1001",
        attempt_id="attempt-1",
        kind=JobKind.TRACKING_RUN,
        user_id=1000,
        state=RunState.QUEUED,
        placement_type="machine",
        pool_id="pool-1",
        requested_machine_id="AG-DESK-PC",
        requested_device_id="GPU-0",
    )
    entity = record.to_entity()
    assert entity["requestedDeviceId"] == "GPU-0"
    back = RunRecord.from_entity(entity)
    assert back.requested_device_id == "GPU-0"
    assert back.requested_machine_id == "AG-DESK-PC"


def test_a_row_without_requested_device_id_reads_as_empty():
    # A row written before the device pin existed has no such key.
    old_row = {
        "PartitionKey": "1001",
        "RowKey": "attempt-1",
        "kind": "tracking.run",
        "userId": 1000,
        "state": "QUEUED",
        "placementType": "machine",
        "poolId": "pool-1",
        "requestedMachineId": "AG-DESK-PC",
    }
    record = RunRecord.from_entity(old_row)
    assert record.requested_device_id == ""
    assert record.requested_machine_id == "AG-DESK-PC"


def test_a_row_written_before_machines_existed_reads_as_cloud():
    # None of the placement columns present at all (a row from before the feature).
    old_row = {
        "PartitionKey": "1001",
        "RowKey": "attempt-1",
        "kind": "tracking.run",
        "userId": 1000,
        "state": "QUEUED",
        "requestRef": "requests/1001/attempt-1.json",
        "dequeueCount": 0,
        "leaseOwner": "",
        "leaseExpiresAt": "",
        "queuedAt": "2026-11-01T09:00:00+00:00",
        "startedAt": "",
        "finishedAt": "",
        "cancelRequestedAt": "",
        "stage": "",
        "progress": 0.0,
        "currentFrame": -1,
        "totalFrames": -1,
        "error": "",
        "resultJson": "{}",
    }
    record = RunRecord.from_entity(old_row)
    assert record.placement_type == "cloud"
    assert record.on_machine is False
    assert record.pool_id == ""
    assert record.requested_machine_id == ""
    assert record.connector_id == ""
    assert record.runtime == ""


def test_an_empty_placement_type_reads_as_cloud():
    record = RunRecord(
        job_id="1001", attempt_id="a", kind=JobKind.TRACKING_RUN, user_id=1000,
        placement_type="machine", pool_id="pool-1",
    )
    entity = record.to_entity()
    entity["placementType"] = ""
    entity["poolId"] = ""
    back = RunRecord.from_entity(entity)
    assert back.placement_type == "cloud"
    assert back.on_machine is False
    assert back.pool_id == ""


def test_a_cloud_run_round_trips_with_empty_placement_columns():
    record = RunRecord(
        job_id="1001", attempt_id="a", kind=JobKind.REANCHOR_RUN, user_id=1000,
        state=RunState.QUEUED,
    )
    back = RunRecord.from_entity(record.to_entity())
    assert back.placement_type == "cloud"
    assert back.on_machine is False
    assert back.kind is JobKind.REANCHOR_RUN
    assert back.state is RunState.QUEUED


def test_a_pinned_run_released_to_the_line_keeps_its_pin(env):
    client, container, fakes = env
    body = pair_machine(client)
    pool = body["poolId"]
    run = asyncio.run(
        container.services["runs"].start_run(
            "1001", JobKind.TRACKING_RUN, 1000, {"objects": [1, 2]},
            placement=Placement(type="machine", pool_id=pool, machine_id=body["connectorId"], device_id="GPU-0"),
        )
    )
    assert run.requested_device_id == "GPU-0"
    # The connector claims it, then gives it back unstarted: the pin survives the round trip.
    asyncio.run(container.services["runs"].claim_for_connector(
        "1001", run.attempt_id, connector_id=body["connectorId"], pool_id=pool, machine_id=body["connectorId"],
    ))
    released = asyncio.run(container.services["runs"].release_to_line(
        "1001", run.attempt_id, connector_id=body["connectorId"],
    ))
    assert released.requested_device_id == "GPU-0"
    fresh = asyncio.run(container.services["runs"].get("1001", run.attempt_id))
    assert fresh.requested_device_id == "GPU-0"
    rows = fakes["line_repo"].list_for_pool(pool)
    assert len(rows) == 1
    assert rows[0]["deviceId"] == "GPU-0"


def test_a_retargeted_run_has_no_device_pin(env):
    client, container, fakes = env
    body = pair_machine(client)
    pool = body["poolId"]
    run = asyncio.run(
        container.services["runs"].start_run(
            "1001", JobKind.TRACKING_RUN, 1000, {"objects": [1, 2]},
            placement=Placement(type="machine", pool_id=pool, machine_id=body["connectorId"], device_id="GPU-0"),
        )
    )
    retargeted = asyncio.run(container.services["runs"].retarget_to_cloud("1001", run.attempt_id))
    assert retargeted.requested_device_id == ""
    assert retargeted.requested_machine_id == ""
    fresh = asyncio.run(container.services["runs"].get("1001", run.attempt_id))
    assert fresh.requested_device_id == ""
