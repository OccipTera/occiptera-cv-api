"""Foundations: message contract, queue semantics, state machine, reconciler."""

from datetime import datetime, timedelta, timezone

import pytest

from cvf_core.domain.state_machine import Event, InvalidTransition, RunState, apply
from cvf_core.queue.job_queue import InMemoryJobQueue
from cvf_core.queue.messages import JobKind, JobMessage, new_attempt_id, poison_queue_for
from occiplab_api.dispatch.reconciler import ActionKind, RunSnapshot, plan


def _msg(job="1001", kind=JobKind.TRACKING_RUN) -> JobMessage:
    attempt = new_attempt_id()
    return JobMessage(kind=kind, job_id=job, attempt_id=attempt, request_ref=f"{job}/{attempt}.json")


# --- messages ---------------------------------------------------------------

def test_message_roundtrips_in_camel_case():
    message = _msg()
    wire = message.to_wire()
    assert '"jobId"' in wire and '"attemptId"' in wire and '"schemaVersion":1' in wire
    assert JobMessage.from_wire(wire) == message


def test_future_schema_version_is_rejected():
    wire = _msg().to_wire().replace('"schemaVersion":1', '"schemaVersion":99')
    with pytest.raises(ValueError):
        JobMessage.from_wire(wire)


def test_attempt_ids_are_unique_time_ordered_and_26_chars():
    ids = []
    for _ in range(5):
        ids.append(new_attempt_id())
    assert all(len(i) == 26 for i in ids) and len(set(ids)) == 5
    import time

    first = new_attempt_id()
    time.sleep(0.005)
    assert new_attempt_id() > first


def test_kinds_route_to_their_queue():
    assert _msg(kind=JobKind.REANCHOR_RUN).queue == "jobs-reanchor"
    assert _msg(kind=JobKind.QUALITY_RUN).queue == "jobs-media"


# --- queue semantics ----------------------------------------------------------

class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_receive_hides_the_message_until_the_lease_expires():
    clock = Clock()
    queue = InMemoryJobQueue(clock)
    queue.send(_msg())

    first = queue.receive("jobs-tracking", visibility_timeout=60)
    assert first and first.dequeue_count == 1
    assert queue.receive("jobs-tracking", 60) is None  # leased

    clock.now += 61  # lease lapsed: worker died without deleting
    again = queue.receive("jobs-tracking", 60)
    assert again and again.dequeue_count == 2 and again.message_id == first.message_id


def test_extend_keeps_the_lease_and_stale_receipts_are_rejected():
    clock = Clock()
    queue = InMemoryJobQueue(clock)
    queue.send(_msg())
    received = queue.receive("jobs-tracking", 60)
    old_receipt = received.pop_receipt

    clock.now += 50
    queue.extend(received, 60)
    clock.now += 50  # past the original lease, inside the extended one
    assert queue.receive("jobs-tracking", 60) is None

    stale = type(received)(**{**received.__dict__, "pop_receipt": old_receipt})
    with pytest.raises(LookupError):
        queue.delete(stale)
    queue.delete(received)
    assert queue.depth("jobs-tracking") == 0


def test_poison_moves_the_message_to_the_poison_queue():
    queue = InMemoryJobQueue()
    queue.send(_msg())
    received = queue.receive("jobs-tracking", 60)
    queue.move_to_poison(received)
    assert queue.depth("jobs-tracking") == 0
    assert queue.depth(poison_queue_for("jobs-tracking")) == 1


# --- state machine -------------------------------------------------------------

S, E = RunState, Event


@pytest.mark.parametrize(
    "state,event,expected",
    [
        (S.DRAFT, E.START, S.QUEUED),
        (S.COMPLETED, E.START, S.QUEUED),  # re-run a finished job
        (S.QUEUED, E.CLAIM, S.STARTING),
        (S.RETRYING, E.CLAIM, S.STARTING),
        (S.STARTING, E.HEARTBEAT, S.RUNNING),
        (S.RUNNING, E.HEARTBEAT, S.RUNNING),
        (S.RUNNING, E.FINALIZE, S.FINALIZING),
        (S.FINALIZING, E.COMPLETE, S.COMPLETED),
        (S.RUNNING, E.COMPLETE, S.COMPLETED),
        (S.RETRYING, E.REQUEUE, S.QUEUED),
        (S.QUEUED, E.CANCEL, S.CANCELLED),
        (S.RUNNING, E.CANCEL, S.CANCELLING),
        (S.CANCELLING, E.CANCEL_ACK, S.CANCELLED),
        (S.CANCELLING, E.LEASE_EXPIRED, S.CANCELLED),
    ],
)
def test_valid_transitions(state, event, expected):
    assert apply(state, event) is expected


@pytest.mark.parametrize(
    "state,event",
    [
        (S.QUEUED, E.COMPLETE),       # cannot complete what no worker claimed
        (S.RUNNING, E.START),         # cannot start an active run
        (S.COMPLETED, E.CLAIM),       # a duplicate message must not re-run a finished attempt
        (S.CANCELLED, E.CLAIM),
        (S.FAILED, E.HEARTBEAT),
        (S.QUEUED, E.CANCEL_ACK),
    ],
)
def test_invalid_transitions_raise(state, event):
    with pytest.raises(InvalidTransition):
        apply(state, event)


def test_failure_retries_until_attempts_are_exhausted():
    assert apply(S.RUNNING, E.FAIL, dequeue_count=1, max_dequeue=3) is S.RETRYING
    assert apply(S.RUNNING, E.LEASE_EXPIRED, dequeue_count=2, max_dequeue=3) is S.RETRYING
    assert apply(S.RUNNING, E.FAIL, dequeue_count=3, max_dequeue=3) is S.FAILED
    assert apply(S.RUNNING, E.FAIL, dequeue_count=1, retryable=False) is S.FAILED


# --- reconciler ----------------------------------------------------------------

NOW = datetime(2026, 11, 13, 12, 0, tzinfo=timezone.utc)


def _run(state, **kw):
    return RunSnapshot(job_id="1", attempt_id="a", state=state, **kw)


def test_expired_lease_goes_to_retrying_then_failed_when_exhausted():
    expired = NOW - timedelta(minutes=5)
    retry = plan([_run(S.RUNNING, lease_expires_at=expired, dequeue_count=1)], NOW)
    assert [(a.kind, a.to_state) for a in retry] == [(ActionKind.EXPIRE_LEASE, S.RETRYING)]
    dead = plan([_run(S.RUNNING, lease_expires_at=expired, dequeue_count=3)], NOW)
    assert dead[0].to_state is S.FAILED


def test_live_lease_is_left_alone():
    live = NOW + timedelta(minutes=1)
    assert plan([_run(S.RUNNING, lease_expires_at=live)], NOW) == []
    # Within the grace window an apparently expired lease is still tolerated.
    barely = NOW - timedelta(seconds=10)
    assert plan([_run(S.RUNNING, lease_expires_at=barely)], NOW) == []


def test_retrying_runs_are_requeued():
    actions = plan([_run(S.RETRYING)], NOW)
    assert [(a.kind, a.to_state) for a in actions] == [(ActionKind.REQUEUE, S.QUEUED)]


def test_lost_enqueue_is_resent_after_the_threshold():
    old = NOW - timedelta(minutes=30)
    fresh = NOW - timedelta(minutes=1)
    assert plan([_run(S.QUEUED, queued_at=old)], NOW)[0].kind is ActionKind.REQUEUE
    assert plan([_run(S.QUEUED, queued_at=fresh)], NOW) == []


def test_an_unclaimed_cloud_run_stops_being_resent_once_its_resends_span_48_hours():
    since = NOW - timedelta(days=3)
    assert plan([_run(S.QUEUED, queued_at=since + timedelta(hours=48), waiting_since=since)], NOW) == []
    # Under the limit it is re-sent, and so is one whose last send was early however long ago it started
    # waiting (this API was down): it gets one more message.
    for queued_at in (since + timedelta(hours=47), since + timedelta(hours=1)):
        assert plan([_run(S.QUEUED, queued_at=queued_at, waiting_since=since)], NOW)[0].kind is ActionKind.REQUEUE
    assert plan([_run(S.QUEUED, queued_at=since)], NOW)[0].kind is ActionKind.REQUEUE


def test_a_machine_run_waiting_for_days_is_never_limited():
    since = NOW - timedelta(days=5)
    waiting = _run(S.QUEUED, queued_at=since + timedelta(days=3), placement_type="machine", waiting_since=since)
    assert [a.kind for a in plan([waiting], NOW)] == [ActionKind.REQUEUE]


def test_stuck_cancel_is_forced():
    live = NOW + timedelta(minutes=1)
    stuck = _run(S.CANCELLING, lease_expires_at=live, cancel_requested_at=NOW - timedelta(minutes=10))
    assert plan([stuck], NOW)[0].kind is ActionKind.FORCE_CANCEL
    recent = _run(S.CANCELLING, lease_expires_at=live, cancel_requested_at=NOW - timedelta(seconds=20))
    assert plan([recent], NOW) == []


def test_terminal_runs_are_ignored():
    assert plan([_run(S.COMPLETED), _run(S.FAILED), _run(S.CANCELLED), _run(S.DRAFT)], NOW) == []
