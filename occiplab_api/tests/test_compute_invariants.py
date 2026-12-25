"""The placement invariants the run service must keep (design 01, section 5).

Written against the service's public methods with the pool's waiting line wired
in: a machine run lives in the line and never in the queue, a cloud run lives
in the queue and never in the line, and the claim/release/retarget rules hold.
"""

import asyncio
from datetime import timedelta

import pytest

from cvf_core.domain.state_machine import RunState
from cvf_core.queue.job_queue import InMemoryJobQueue
from cvf_core.queue.messages import QUEUE_FOR_KIND, JobKind
from cvf_core.settings import tunables
from cvf_core.testing.blob import FakeBlobClient
from occiplab_api.compute.line import LocalWorkLine
from occiplab_api.compute.placement import Placement, PlacementNotAllowed
from occiplab_api.dispatch.runs import utcnow
from occiplab_api.dispatch.service import RunConflict, RunLimitReached, RunService
from occiplab_api.tests.fakes.tables import FakeLocalWorkRepository, FakeRunRepository

REQUEST = {"videoKey": "videos/1001.mp4"}
MACHINE = Placement(type="machine", pool_id="pool-1")


class RecordingSignal:
    def __init__(self) -> None:
        self.pools: list[str] = []

    async def __call__(self, pool_id: str) -> None:
        self.pools.append(pool_id)


@pytest.fixture()
def env(tmp_path):
    repo, queue = FakeRunRepository(), InMemoryJobQueue()
    line_repo, signal = FakeLocalWorkRepository(), RecordingSignal()
    service = RunService(
        repo, queue, FakeBlobClient(tmp_path), "job-requests",
        line=LocalWorkLine(line_repo, signal=signal),
    )
    return service, queue, line_repo, signal, repo


def run(coro):
    return asyncio.run(coro)


def queue_has_message(queue: InMemoryJobQueue, kind: JobKind, attempt_id: str) -> bool:
    received = queue.receive(QUEUE_FOR_KIND[kind], 60)
    return received is not None and received.message.attempt_id == attempt_id


def service_start(env, job: str, placement: Placement | None = None):
    service = env[0]
    return service.start_run(job, JobKind.TRACKING_RUN, user_id=1000, request=REQUEST, placement=placement)


# -- invariant 1: a machine run never has a queue message; a cloud run never a line row


def test_a_machine_run_has_no_queue_message_and_one_line_row(env):
    service, queue, line_repo, signal, _ = env
    record = run(service.start_run("1001", JobKind.TRACKING_RUN, user_id=1000, request=REQUEST, placement=MACHINE))
    assert record.state is RunState.QUEUED
    assert record.placement_type == "machine" and record.pool_id == "pool-1"
    assert queue.receive("jobs-tracking", 1) is None  # no message for the cloud workers
    rows = line_repo.list_for_pool("pool-1")
    assert len(rows) == 1
    assert rows[0]["jobId"] == "1001" and rows[0]["attemptId"] == record.attempt_id
    assert signal.pools == ["pool-1"]  # the pool is woken once


def test_a_cloud_run_has_no_line_row_and_a_queue_message(env):
    service, queue, line_repo, signal, _ = env
    record = run(service.start_run("1001", JobKind.TRACKING_RUN, user_id=1000, request=REQUEST))
    assert record.placement_type == "cloud"
    assert queue_has_message(queue, JobKind.TRACKING_RUN, record.attempt_id)
    assert line_repo.list_for_pool("pool-1") == []
    assert signal.pools == []


def test_a_machine_run_does_not_count_against_the_cloud_limit(env, monkeypatch):
    monkeypatch.setenv("DISPATCH_MAX_ACTIVE_RUNS_PER_USER", "1")
    tunables.reset_tunables_cache()
    try:
        run(service_start(env, "1001"))  # the user's one cloud run
        run(service_start(env, "1002", placement=MACHINE))
        run(service_start(env, "1003", placement=MACHINE))  # machine runs do not count
        with pytest.raises(RunLimitReached):
            run(service_start(env, "1004"))  # a second cloud run does
    finally:
        monkeypatch.undo()
        tunables.reset_tunables_cache()


# -- invariant 2: only a connector in the run's pool can claim it; only the requested machine


def test_two_claimers_on_one_run_exactly_one_wins(env):
    service, _, line_repo, _, _ = env
    record = run(service.start_run("1001", JobKind.TRACKING_RUN, user_id=1000, request=REQUEST, placement=MACHINE))
    first = run(service.claim_for_connector("1001", record.attempt_id, connector_id="conn-a", pool_id="pool-1"))
    assert first.state is RunState.STARTING and first.connector_id == "conn-a"
    assert line_repo.list_for_pool("pool-1") == []  # the winner left the line
    with pytest.raises(RunConflict):
        run(service.claim_for_connector("1001", record.attempt_id, connector_id="conn-b", pool_id="pool-1"))


def test_a_connector_outside_the_pools_cannot_claim(env):
    service, *_ = env
    record = run(service.start_run("1001", JobKind.TRACKING_RUN, user_id=1000, request=REQUEST, placement=MACHINE))
    with pytest.raises(RunConflict):
        run(service.claim_for_connector("1001", record.attempt_id, connector_id="conn-x", pool_id="pool-other"))


def test_a_run_named_for_one_machine_refuses_every_other_machine(env):
    service, *_ = env
    placement = Placement(type="machine", pool_id="pool-1", machine_id="AG-DESK-PC")
    record = run(service.start_run("1001", JobKind.TRACKING_RUN, user_id=1000, request=REQUEST, placement=placement))
    with pytest.raises(RunConflict):
        run(service.claim_for_connector("1001", record.attempt_id, connector_id="conn-a", pool_id="pool-1", machine_id="AG-LAPTOP"))
    claimed = run(service.claim_for_connector("1001", record.attempt_id, connector_id="conn-a", pool_id="pool-1", machine_id="AG-DESK-PC"))
    assert claimed.state is RunState.STARTING


# -- invariant 4: a kind without machine in its descriptor cannot be placed on a machine by any path


def test_a_non_offloadable_kind_cannot_be_placed_on_a_machine(env, tmp_path):
    service, queue, line_repo, _, _ = env
    with pytest.raises(PlacementNotAllowed):
        run(service.start_run("1001", JobKind.MEDIA_PROBE, user_id=1000, request=REQUEST, placement=MACHINE))
    assert line_repo.list_for_pool("pool-1") == []
    # The line itself refuses the kind, and a service without a line does too.
    bare = RunService(FakeRunRepository(), InMemoryJobQueue(), FakeBlobClient(tmp_path), "job-requests")
    with pytest.raises(PlacementNotAllowed):
        run(bare.start_run("1001", JobKind.MEDIA_PROBE, user_id=1000, request=REQUEST, placement=MACHINE))


def test_a_placement_the_workload_does_not_declare_is_refused_before_anything_is_written(env):
    service, queue, line_repo, _, repo = env
    # model.evaluate targets the machine only: no cloud row and no queue message, however the caller asks
    with pytest.raises(PlacementNotAllowed):
        run(service.start_run("1001", JobKind.MODEL_EVALUATE, user_id=1000, request=REQUEST))
    with pytest.raises(PlacementNotAllowed):
        run(service.start_run("1001", JobKind.MODEL_EVALUATE, user_id=1000, request=REQUEST, placement=Placement()))
    assert run(service.list_for_job("1001")) == []
    # the same kind on a machine is fine
    record = run(service.start_run("1001", JobKind.MODEL_EVALUATE, user_id=1000, request=REQUEST, placement=MACHINE))
    assert record.on_machine


def test_retarget_to_a_machine_is_not_a_path(env):
    # retarget only goes machine -> cloud; a cloud run cannot be moved to a machine at all.
    service, queue, line_repo, _, _ = env
    record = run(service.start_run("1001", JobKind.TRACKING_RUN, user_id=1000, request=REQUEST))
    with pytest.raises(RunConflict):
        run(service.retarget_to_cloud("1001", record.attempt_id))  # already cloud: refused, not moved
    assert line_repo.list_for_pool("pool-1") == []


# -- invariant 5: after the claim, the lifecycle is the same code for cloud and machine runs


def test_a_machine_run_uses_the_same_lifecycle_after_the_claim(env):
    service, _, _, _, _ = env
    record = run(service.start_run("1001", JobKind.TRACKING_RUN, user_id=1000, request=REQUEST, placement=MACHINE))
    claimed = run(service.claim_for_connector("1001", record.attempt_id, connector_id="conn-a", pool_id="pool-1"))
    worker = f"connector:{claimed.connector_id}"
    beat = run(service.heartbeat("1001", record.attempt_id, worker, stage="propagating", progress=10.0))
    assert beat.state is RunState.RUNNING
    done = run(service.complete("1001", record.attempt_id, worker, {"frames": 100}))
    assert done.state is RunState.COMPLETED and done.result == {"frames": 100}


def test_a_machine_run_can_fail_and_be_cancelled_like_a_cloud_run(env):
    service, *_ = env
    record = run(service.start_run("1001", JobKind.TRACKING_RUN, user_id=1000, request=REQUEST, placement=MACHINE))
    claimed = run(service.claim_for_connector("1001", record.attempt_id, connector_id="conn-a", pool_id="pool-1"))
    worker = f"connector:{claimed.connector_id}"
    run(service.heartbeat("1001", record.attempt_id, worker))
    cancelling = run(service.request_cancel("1001", record.attempt_id))
    assert cancelling.state is RunState.CANCELLING
    ack = run(service.fail("1001", record.attempt_id, worker, safe_message="Cancelled.", retryable=False, cancelled=True))
    assert ack.state is RunState.CANCELLED


# -- invariant 6: a queued machine run's lost line row comes back on a reconciler pass, queuedAt unchanged


def test_a_lost_line_row_is_repaired_without_changing_queued_at(env):
    service, _, line_repo, signal, _ = env
    record = run(service.start_run("1001", JobKind.TRACKING_RUN, user_id=1000, request=REQUEST, placement=MACHINE))
    queued_at = record.queued_at
    row_key = line_repo.list_for_pool("pool-1")[0]["RowKey"]
    line_repo.delete("pool-1", row_key)  # the API died between the two writes
    assert line_repo.list_for_pool("pool-1") == []

    run(service.reconcile(now=queued_at + timedelta(hours=1)))  # past the requeue threshold

    rows = line_repo.list_for_pool("pool-1")
    assert len(rows) == 1 and rows[0]["RowKey"] == row_key  # the same key: queuedAt did not move
    assert run(service.get("1001", record.attempt_id)).queued_at == queued_at
    assert signal.pools == ["pool-1", "pool-1"]  # start, then the repair


def test_a_queued_machine_run_is_never_moved_by_the_reconciler(env):
    service, _, line_repo, _, _ = env
    record = run(service.start_run("1001", JobKind.TRACKING_RUN, user_id=1000, request=REQUEST, placement=MACHINE))
    run(service.reconcile(now=record.queued_at + timedelta(hours=1)))
    current = run(service.get("1001", record.attempt_id))
    assert current.state is RunState.QUEUED and current.queued_at == record.queued_at
    assert len(line_repo.list_for_pool("pool-1")) == 1


# -- invariant 7: a claim counts one dequeue; a release gives it back


def test_a_machine_claim_counts_one_dequeue_and_a_release_gives_it_back(env):
    service, _, line_repo, _, _ = env
    record = run(service.start_run("1001", JobKind.TRACKING_RUN, user_id=1000, request=REQUEST, placement=MACHINE))
    claimed = run(service.claim_for_connector("1001", record.attempt_id, connector_id="conn-a", pool_id="pool-1"))
    assert claimed.dequeue_count == 1
    released = run(service.release_to_line("1001", record.attempt_id, connector_id="conn-a"))
    assert released.state is RunState.QUEUED and released.dequeue_count == 0
    assert len(line_repo.list_for_pool("pool-1")) == 1  # back in line


def test_a_machine_run_fails_after_the_maximum_claims(env, monkeypatch):
    monkeypatch.setenv("DISPATCH_MAX_DEQUEUE", "2")
    tunables.reset_tunables_cache()
    try:
        service, _, line_repo, _, _ = env
        record = run(service.start_run("1001", JobKind.TRACKING_RUN, user_id=1000, request=REQUEST, placement=MACHINE))
        # First try: the crash is retryable, the run goes back in line through the reconciler.
        claimed = run(service.claim_for_connector("1001", record.attempt_id, connector_id="conn-a", pool_id="pool-1"))
        run(service.heartbeat("1001", record.attempt_id, f"connector:{claimed.connector_id}"))
        run(service.fail("1001", record.attempt_id, "connector:conn-a", safe_message="Crashed.", retryable=True))
        run(service.reconcile(now=utcnow()))  # RETRYING -> QUEUED, back in the line
        # Second try: the tries are spent, so the same crash is final.
        claimed = run(service.claim_for_connector("1001", record.attempt_id, connector_id="conn-b", pool_id="pool-1"))
        run(service.heartbeat("1001", record.attempt_id, f"connector:{claimed.connector_id}"))
        failed = run(service.fail("1001", record.attempt_id, "connector:conn-b", safe_message="Crashed.", retryable=True))
        assert failed.state is RunState.FAILED
        assert run(service.get("1001", record.attempt_id)).dequeue_count == 2
        assert line_repo.list_for_pool("pool-1") == []  # a failed run is out of the line
    finally:
        monkeypatch.undo()
        tunables.reset_tunables_cache()


def test_a_queued_machine_run_at_the_dequeue_limit_cannot_be_claimed(env, monkeypatch):
    monkeypatch.setenv("DISPATCH_MAX_DEQUEUE", "2")
    tunables.reset_tunables_cache()
    try:
        service, _, line_repo, _, repo = env
        record = run(service.start_run("1001", JobKind.TRACKING_RUN, user_id=1000, request=REQUEST, placement=MACHINE))
        # The tries are spent while the run is still waiting in line.
        row = repo.get("1001", record.attempt_id)
        repo.update_if_match({**row, "dequeueCount": 2}, row["etag"])
        with pytest.raises(RunConflict, match="all its tries"):
            run(service.claim_for_connector("1001", record.attempt_id, connector_id="conn-a", pool_id="pool-1"))
        assert len(line_repo.list_for_pool("pool-1")) == 1  # still waiting, but no connector can take it
    finally:
        monkeypatch.undo()
        tunables.reset_tunables_cache()


# -- invariant 8: retarget to the cloud is refused at the user's cloud run limit


def test_retarget_to_the_cloud_at_the_user_limit_is_refused_and_the_run_keeps_waiting(env, monkeypatch):
    monkeypatch.setenv("DISPATCH_MAX_ACTIVE_RUNS_PER_USER", "1")
    tunables.reset_tunables_cache()
    try:
        service, queue, line_repo, _, _ = env
        run(service.start_run("1001", JobKind.TRACKING_RUN, user_id=1000, request=REQUEST))  # the user's one cloud run
        record = run(service.start_run("1002", JobKind.TRACKING_RUN, user_id=1000, request=REQUEST, placement=MACHINE))
        with pytest.raises(RunLimitReached):
            run(service.retarget_to_cloud("1002", record.attempt_id))
        current = run(service.get("1002", record.attempt_id))
        assert current.state is RunState.QUEUED and current.placement_type == "machine"
        assert len(line_repo.list_for_pool("pool-1")) == 1  # still waiting for the machine
        # The only message in the queue is the cloud run's; the machine run got none.
        jobs = []
        while (received := queue.receive("jobs-tracking", 1)) is not None:
            jobs.append(received.message.job_id)
            queue.delete(received)
        assert jobs == ["1001"]
    finally:
        monkeypatch.undo()
        tunables.reset_tunables_cache()


def test_retarget_moves_a_waiting_machine_run_to_the_cloud(env):
    service, queue, line_repo, _, _ = env
    record = run(service.start_run("1001", JobKind.TRACKING_RUN, user_id=1000, request=REQUEST, placement=MACHINE))
    moved = run(service.retarget_to_cloud("1001", record.attempt_id))
    assert moved.placement_type == "cloud" and moved.pool_id == ""
    assert line_repo.list_for_pool("pool-1") == []  # the line row is gone
    assert queue_has_message(queue, JobKind.TRACKING_RUN, record.attempt_id)  # the cloud message is sent


def test_retarget_only_from_queued(env):
    service, *_ = env
    record = run(service.start_run("1001", JobKind.TRACKING_RUN, user_id=1000, request=REQUEST, placement=MACHINE))
    run(service.claim_for_connector("1001", record.attempt_id, connector_id="conn-a", pool_id="pool-1"))
    with pytest.raises(RunConflict):
        run(service.retarget_to_cloud("1001", record.attempt_id))


# -- a queued machine run cancelled while waiting leaves the line


def test_cancelling_a_queued_machine_run_deletes_the_line_row(env):
    service, _, line_repo, _, _ = env
    record = run(service.start_run("1001", JobKind.TRACKING_RUN, user_id=1000, request=REQUEST, placement=MACHINE))
    cancelled = run(service.request_cancel("1001", record.attempt_id))
    assert cancelled.state is RunState.CANCELLED
    assert line_repo.list_for_pool("pool-1") == []
