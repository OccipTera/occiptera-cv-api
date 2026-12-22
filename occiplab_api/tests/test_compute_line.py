"""The pool's waiting line: LocalWorkLine over the LocalWork table, and its fake."""

import asyncio
from datetime import datetime, timezone

import pytest

from cvf_core.domain.state_machine import RunState
from cvf_core.queue.messages import JobKind
from occiplab_api.compute.line import LocalWorkLine
from occiplab_api.compute.placement import PlacementNotAllowed
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.tests.fakes.tables import FakeLocalWorkRepository


def run(coro):
    return asyncio.run(coro)


def make_run(
    kind: JobKind = JobKind.TRACKING_RUN,
    pool_id: str = "pool-1",
    queued_at: datetime | None = None,
    attempt_id: str = "attempt-1",
    machine_id: str = "",
    device_id: str = "",
) -> RunRecord:
    return RunRecord(
        job_id="1001",
        attempt_id=attempt_id,
        kind=kind,
        user_id=1000,
        state=RunState.QUEUED,
        queued_at=queued_at or datetime(2026, 11, 25, 12, 30, 45, 123456, tzinfo=timezone.utc),
        placement_type="machine",
        pool_id=pool_id,
        requested_machine_id=machine_id,
        requested_device_id=device_id,
    )


class RecordingSignal:
    def __init__(self) -> None:
        self.pools: list[str] = []

    async def __call__(self, pool_id: str) -> None:
        self.pools.append(pool_id)


def test_put_writes_the_row_keyed_by_priority_queued_time_and_attempt_in_the_pool_partition():
    repo, signal = FakeLocalWorkRepository(), RecordingSignal()
    line = LocalWorkLine(repo, signal=signal)
    queued_at = datetime(2026, 11, 25, 12, 30, 45, 123456, tzinfo=timezone.utc)
    run_record = make_run(queued_at=queued_at)
    run(line.put(run_record))

    rows = repo.list_for_pool("pool-1")
    assert len(rows) == 1
    row = rows[0]
    assert row["PartitionKey"] == "pool-1"
    # Priority 5 is tracking's; the key is derived from the run, never from the clock.
    assert row["RowKey"] == f"5-{queued_at.strftime('%Y%m%dT%H%M%S%f')}-attempt-1"
    assert row["jobId"] == "1001"
    assert row["attemptId"] == "attempt-1"
    assert row["kind"] == "tracking.run"
    assert row["machineId"] == ""
    assert row["runtimeRole"] == "tracking"
    assert row["minVramMb"] == 6000
    assert signal.pools == ["pool-1"]


def test_put_is_an_upsert_and_a_repair_write_keeps_one_row():
    repo, signal = FakeLocalWorkRepository(), RecordingSignal()
    line = LocalWorkLine(repo, signal=signal)
    run_record = make_run()
    run(line.put(run_record))
    run(line.put(run_record))  # the reconciler repairing a lost row writes the same key
    assert len(repo.list_for_pool("pool-1")) == 1
    assert signal.pools == ["pool-1", "pool-1"]


def test_a_requested_machine_is_stored_on_the_row():
    repo = FakeLocalWorkRepository()
    line = LocalWorkLine(repo)
    run(line.put(make_run(machine_id="AG-DESK-PC")))
    assert repo.list_for_pool("pool-1")[0]["machineId"] == "AG-DESK-PC"


def test_a_device_pin_is_stored_on_the_row():
    repo = FakeLocalWorkRepository()
    line = LocalWorkLine(repo)
    run(line.put(make_run(device_id="GPU-0")))
    assert repo.list_for_pool("pool-1")[0]["deviceId"] == "GPU-0"


def test_an_unpinned_run_stores_an_empty_device_id():
    repo = FakeLocalWorkRepository()
    line = LocalWorkLine(repo)
    run(line.put(make_run()))
    assert repo.list_for_pool("pool-1")[0]["deviceId"] == ""


def test_put_refuses_a_kind_that_is_not_offloadable():
    repo, signal = FakeLocalWorkRepository(), RecordingSignal()
    line = LocalWorkLine(repo, signal=signal)
    with pytest.raises(PlacementNotAllowed):
        run(line.put(make_run(kind=JobKind.MEDIA_PROBE)))
    assert repo.list_for_pool("pool-1") == []
    assert signal.pools == []


def test_ensure_writes_only_when_the_row_is_missing_and_reports_it():
    repo, signal = FakeLocalWorkRepository(), RecordingSignal()
    line = LocalWorkLine(repo, signal=signal)
    run_record = make_run()
    assert run(line.ensure(run_record)) is True
    assert run(line.ensure(run_record)) is False  # already there: no write, no wake
    assert len(repo.list_for_pool("pool-1")) == 1
    assert signal.pools == ["pool-1"]


def test_remove_deletes_the_row_and_ignores_a_missing_one():
    repo, signal = FakeLocalWorkRepository(), RecordingSignal()
    line = LocalWorkLine(repo, signal=signal)
    run_record = make_run()
    run(line.put(run_record))
    run(line.remove(run_record))
    assert repo.list_for_pool("pool-1") == []
    run(line.remove(run_record))  # a missing row is not an error
    assert signal.pools == ["pool-1"]  # remove never wakes the pool


def test_allows_machine_follows_the_descriptor():
    line = LocalWorkLine(FakeLocalWorkRepository())
    assert line.allows_machine(JobKind.TRACKING_RUN) is True
    assert line.allows_machine(JobKind.MEDIA_PROBE) is False


def test_the_line_orders_a_pool_by_priority_then_oldest_first():
    repo = FakeLocalWorkRepository()
    line = LocalWorkLine(repo)
    base = datetime(2026, 11, 25, 12, 0, 0, tzinfo=timezone.utc)
    run(line.put(make_run(kind=JobKind.TRACKING_RUN, queued_at=base, attempt_id="t-old")))
    run(line.put(make_run(kind=JobKind.REANCHOR_RUN, queued_at=base, attempt_id="r-old")))
    run(line.put(make_run(kind=JobKind.REANCHOR_RUN, queued_at=base.replace(hour=13), attempt_id="r-new")))
    run(line.put(make_run(kind=JobKind.TRACKING_RUN, queued_at=base.replace(hour=13), attempt_id="t-new")))
    rows = repo.list_for_pool("pool-1")
    # Priority 1 (reanchor) before 5 (tracking); within a priority, oldest first.
    assert [row["RowKey"] for row in rows] == sorted(row["RowKey"] for row in rows)
    assert [row["attemptId"] for row in rows] == ["r-old", "r-new", "t-old", "t-new"]


def test_two_pools_do_not_share_a_line():
    repo = FakeLocalWorkRepository()
    line = LocalWorkLine(repo)
    run(line.put(make_run(pool_id="pool-1")))
    run(line.put(make_run(pool_id="pool-2")))
    assert len(repo.list_for_pool("pool-1")) == 1
    assert len(repo.list_for_pool("pool-2")) == 1


def test_the_fake_replaces_a_row_on_upsert_like_the_table():
    repo = FakeLocalWorkRepository()
    entity = {"PartitionKey": "pool-1", "RowKey": "5-x-attempt-1", "machineId": ""}
    repo.add(entity)
    repo.add({**entity, "machineId": "AG-DESK-PC"})
    rows = repo.list_for_pool("pool-1")
    assert len(rows) == 1 and rows[0]["machineId"] == "AG-DESK-PC"
    repo.delete("pool-1", "5-x-attempt-1")
    repo.delete("pool-1", "5-x-attempt-1")  # a missing row is not an error
    assert repo.list_for_pool("pool-1") == []
