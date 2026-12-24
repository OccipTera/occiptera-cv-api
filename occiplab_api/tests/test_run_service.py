"""RunService against the fake run table, in-memory queue and fake blob."""

import asyncio
from datetime import timedelta

import pytest

from cvf_core.domain.state_machine import RunState
from cvf_core.queue.job_queue import InMemoryJobQueue
from cvf_core.queue.messages import JobKind
from cvf_core.testing.blob import FakeBlobClient
from occiplab_api.dispatch.runs import RunRecord, utcnow
from occiplab_api.dispatch.service import LeaseLost, RunConflict, RunService
from occiplab_api.tests.fakes.tables import FakeRunRepository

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
    run(service.claim("1001", record.attempt_id, "w3", dequeue_count=3))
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


def test_a_lease_that_keeps_expiring_ends_failed_after_three_claims(env):
    """A re-sent message is a new message (dequeue count 1), so the claim itself must count."""
    service, *_ = env
    record = start(service)
    for attempt in range(3):
        run(service.claim("1001", record.attempt_id, f"w{attempt}", dequeue_count=1))
        run(service.heartbeat("1001", record.attempt_id, f"w{attempt}"))
        run(service.reconcile(now=utcnow() + timedelta(minutes=30 * (attempt + 1))))
        if attempt < 2:
            run(service.reconcile(now=utcnow() + timedelta(minutes=30 * (attempt + 1) + 1)))
    final = run(service.get("1001", record.attempt_id))
    assert final.state is RunState.FAILED
    assert final.dequeue_count == 3


class _Listener:
    def __init__(self):
        self.calls = []

    async def on_failed(self, record):
        self.calls.append("failed")

    async def on_cancelled(self, record):
        self.calls.append("cancelled")


def _pass(service, queue, at):
    """One reconciler pass; takes the message it sent, so the next pass starts with an empty queue."""
    run(service.reconcile(now=at))
    sent = queue.receive("jobs-tracking", 60)
    if sent is not None:
        queue.delete(sent)
    return sent is not None


def test_a_never_claimed_cloud_run_stops_being_resent_after_48_hours(env):
    service, queue, _ = env
    listener = _Listener()
    service.add_listener(JobKind.TRACKING_RUN, listener)
    record = start(service)
    queue.delete(queue.receive("jobs-tracking", 60))
    begin = utcnow()
    sent = [_pass(service, queue, begin + timedelta(minutes=minutes)) for minutes in range(16, 60 * 52, 16)]
    last = max(i for i, was_sent in enumerate(sent) if was_sent)
    assert all(sent[:last + 1]) and not any(sent[last + 1:])
    assert timedelta(hours=48) <= timedelta(minutes=16 * (last + 1)) <= timedelta(hours=49)
    # Nothing was failed or cleaned up: the run still waits, and the user can cancel it.
    assert run(service.get("1001", record.attempt_id)).state is RunState.QUEUED
    assert listener.calls == []
    assert run(service.request_cancel("1001", record.attempt_id)).state is RunState.CANCELLED


def test_a_run_that_waited_while_the_api_was_down_gets_one_more_message(env):
    service, queue, _ = env
    start(service)
    queue.delete(queue.receive("jobs-tracking", 60))
    assert _pass(service, queue, utcnow() + timedelta(hours=1))
    assert _pass(service, queue, utcnow() + timedelta(days=4))
    assert not _pass(service, queue, utcnow() + timedelta(days=5))


def test_a_claim_after_a_re_send_clears_waiting_since(env):
    service, queue, _ = env
    record = start(service)
    run(service.reconcile(now=utcnow() + timedelta(hours=1)))  # the re-send starts the clock
    assert run(service.get("1001", record.attempt_id)).waiting_since is not None
    claimed = run(service.claim("1001", record.attempt_id, "w", 1))
    assert claimed.waiting_since is None


def test_waiting_since_survives_the_entity_round_trip():
    record = RunRecord(
        job_id="1001", attempt_id="a", kind=JobKind.TRACKING_RUN, user_id=1, waiting_since=utcnow(),
    )
    assert RunRecord.from_entity(record.to_entity()).waiting_since == record.waiting_since
    # An entity without the key reads as None.
    entity = record.to_entity()
    entity.pop("waitingSince")
    assert RunRecord.from_entity(entity).waiting_since is None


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
    from cvf_core.settings import tunables
    from occiplab_api.dispatch.service import RunLimitReached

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
