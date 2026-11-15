"""Plan 03: RunService against the fake run table, in-memory queue and fake blob."""

import asyncio
from datetime import timedelta

import pytest

from foundry_api.dispatch.job_queue import InMemoryJobQueue
from foundry_api.dispatch.messages import JobKind
from foundry_api.dispatch.runs import utcnow
from foundry_api.dispatch.service import LeaseLost, RunConflict, RunService
from foundry_api.dispatch.state_machine import RunState
from foundry_api.tests.fakes.blob import FakeBlobClient
from foundry_api.tests.fakes.tables import FakeRunRepository

REQUEST = {"objects": [1, 2], "modelId": "base_plus"}


@pytest.fixture()
def env(tmp_path):
    repo, queue = FakeRunRepository(), InMemoryJobQueue()
    service = RunService(repo, queue, FakeBlobClient(tmp_path), "job-requests")
    return service, queue, repo


def run(coro):
    return asyncio.run(coro)


def start(service, job="1001", kind=JobKind.TRACKING_RUN):
    return run(service.start_run(job, kind, user_id=1000, request=REQUEST))


def test_start_persists_the_request_and_enqueues_a_pointer(env):
    service, queue, _ = env
    record = start(service)
    assert record.state is RunState.QUEUED
    assert run(service.read_request(record)) == REQUEST
    received = queue.receive("jobs-tracking", 60)
    assert received.message.attempt_id == record.attempt_id
    assert received.message.request_ref == record.request_ref


def test_a_second_active_run_of_the_same_kind_is_a_conflict(env):
    service, *_ = env
    start(service)
    with pytest.raises(RunConflict):
        start(service)
    start(service, kind=JobKind.REANCHOR_RUN)  # a different kind may run alongside


def test_happy_path_claim_heartbeat_complete(env):
    service, *_ = env
    record = start(service)
    claimed = run(service.claim("1001", record.attempt_id, "worker-a", dequeue_count=1))
    assert claimed.state is RunState.STARTING and claimed.lease_owner == "worker-a"

    beat = run(service.heartbeat("1001", record.attempt_id, "worker-a", stage="propagating",
                                 progress=42.5, current_frame=425, total_frames=1000))
    assert beat.state is RunState.RUNNING and beat.progress == 42.5 and beat.stage == "propagating"
    assert beat.lease_expires_at > claimed.lease_expires_at - timedelta(seconds=1)

    done = run(service.complete("1001", record.attempt_id, "worker-a", {"frames": 1000}))
    assert done.state is RunState.COMPLETED and done.result == {"frames": 1000} and done.finished_at


def test_a_second_worker_cannot_claim_or_heartbeat(env):
    service, *_ = env
    record = start(service)
    run(service.claim("1001", record.attempt_id, "worker-a", 1))
    with pytest.raises(RunConflict):
        run(service.claim("1001", record.attempt_id, "worker-b", 1))
    with pytest.raises(LeaseLost):
        run(service.heartbeat("1001", record.attempt_id, "worker-b"))


def test_duplicate_delivery_of_a_finished_attempt_cannot_be_claimed(env):
    service, *_ = env
    record = start(service)
    run(service.claim("1001", record.attempt_id, "a", 1))
    run(service.heartbeat("1001", record.attempt_id, "a"))
    run(service.complete("1001", record.attempt_id, "a", {}))
    with pytest.raises(RunConflict):
        run(service.claim("1001", record.attempt_id, "b", 2))


def test_cancel_while_queued_never_starts_and_while_running_is_cooperative(env):
    service, *_ = env
    queued = start(service)
    cancelled = run(service.request_cancel("1001", queued.attempt_id))
    assert cancelled.state is RunState.CANCELLED
    with pytest.raises(RunConflict):
        run(service.claim("1001", queued.attempt_id, "w", 1))

    second = start(service)
    run(service.claim("1001", second.attempt_id, "w", 1))
    run(service.heartbeat("1001", second.attempt_id, "w"))
    cancelling = run(service.request_cancel("1001", second.attempt_id))
    assert cancelling.state is RunState.CANCELLING and cancelling.cancel_requested
    # The worker sees the flag on its next heartbeat, then acknowledges.
    seen = run(service.heartbeat("1001", second.attempt_id, "w"))
    assert seen.cancel_requested and seen.state is RunState.CANCELLING
    ack = run(service.fail("1001", second.attempt_id, "w", safe_message="Cancelled.", retryable=False, cancelled=True))
    assert ack.state is RunState.CANCELLED


def test_dead_worker_is_retried_then_failed_when_attempts_run_out(env):
    service, *_ = env
    record = start(service)
    run(service.claim("1001", record.attempt_id, "w1", dequeue_count=1))
    run(service.heartbeat("1001", record.attempt_id, "w1"))

    later = utcnow() + timedelta(minutes=30)
    actions = run(service.reconcile(now=later))
    assert [a.to_state for a in actions] == [RunState.RETRYING]
    assert run(service.get("1001", record.attempt_id)).state is RunState.RETRYING

    # The redelivered message can be claimed straight from RETRYING.
    again = run(service.claim("1001", record.attempt_id, "w2", dequeue_count=2))
    assert again.state is RunState.STARTING and again.lease_owner == "w2"

    run(service.heartbeat("1001", record.attempt_id, "w2"))
    run(service.reconcile(now=utcnow() + timedelta(minutes=60)))
    third = run(service.claim("1001", record.attempt_id, "w3", dequeue_count=3))
    run(service.heartbeat("1001", record.attempt_id, "w3"))
    final = run(service.reconcile(now=utcnow() + timedelta(minutes=90)))
    assert final[0].to_state is RunState.FAILED
    assert run(service.get("1001", record.attempt_id)).state is RunState.FAILED


def test_retrying_run_is_moved_back_to_queued_by_the_reconciler(env):
    service, *_ = env
    record = start(service)
    run(service.claim("1001", record.attempt_id, "w", 1))
    run(service.reconcile(now=utcnow() + timedelta(minutes=30)))  # -> RETRYING
    run(service.reconcile(now=utcnow() + timedelta(minutes=31)))  # -> QUEUED
    assert run(service.get("1001", record.attempt_id)).state is RunState.QUEUED


def test_lost_enqueue_is_sent_again(env):
    service, queue, _ = env
    record = start(service)
    first = queue.receive("jobs-tracking", 1)
    queue.delete(first)  # simulate the message never arriving
    assert queue.receive("jobs-tracking", 1) is None

    run(service.reconcile(now=utcnow() + timedelta(hours=1)))
    resent = queue.receive("jobs-tracking", 60)
    assert resent is not None and resent.message.attempt_id == record.attempt_id


def test_non_retryable_failure_is_final_with_a_safe_message(env):
    service, *_ = env
    record = start(service)
    run(service.claim("1001", record.attempt_id, "w", 1))
    failed = run(service.fail("1001", record.attempt_id, "w", safe_message="Tracking failed.", retryable=False))
    assert failed.state is RunState.FAILED and failed.error == "Tracking failed."
    assert failed.lease_owner is None


def test_conditional_write_loses_when_the_row_changed_underneath(env):
    """The ETag guard: a stale writer must not overwrite a newer state."""
    service, _, repo = env
    record = start(service)
    stale_row = repo.get("1001", record.attempt_id)
    run(service.request_cancel("1001", record.attempt_id))  # row moves on
    assert repo.update_if_match({**stale_row, "state": "STARTING"}, stale_row["etag"]) is False
    assert run(service.get("1001", record.attempt_id)).state is RunState.CANCELLED


def test_a_user_at_their_active_run_limit_cannot_start_another(env, monkeypatch):
    from foundry_api.config import tunables
    from foundry_api.dispatch.service import RunLimitReached

    service, *_ = env
    monkeypatch.setenv("DISPATCH_MAX_ACTIVE_RUNS_PER_USER", "2")
    tunables.reset_tunables_cache()
    try:
        start(service, "1001")
        start(service, "1002")
        with pytest.raises(RunLimitReached):
            start(service, "1003")
        # Another user is unaffected, and the media check never counts.
        run(service.start_run("1004", JobKind.TRACKING_RUN, user_id=2000, request=REQUEST))
        run(service.start_run("1003", JobKind.MEDIA_PROBE, user_id=1000, request=REQUEST))
        # A finished run frees a slot.
        first = run(service.list_for_job("1001"))[0]
        run(service.request_cancel("1001", first.attempt_id))
        start(service, "1003")
    finally:
        monkeypatch.undo()
        tunables.reset_tunables_cache()
