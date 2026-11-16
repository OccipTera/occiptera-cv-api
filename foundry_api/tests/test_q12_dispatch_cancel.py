"""Q12 Fix 5: the cancelled path in ``fail()`` must go through the state machine.

When ``cancelled=True`` and the run is not ``CANCELLING``, the code used to
assign ``RunState.CANCELLED`` directly, bypassing the single transition
authority. This proves the cancelled path now routes through
``apply(run.state, Event.CANCEL_ACK)`` so an invalid transition surfaces as a
409 (``RunConflict``) the way other invalid transitions do.
"""

import asyncio

import pytest

from foundry_api.dispatch.job_queue import InMemoryJobQueue
from foundry_api.dispatch.messages import JobKind
from foundry_api.dispatch.service import RunConflict, RunService
from foundry_api.dispatch.state_machine import RunState
from foundry_api.tests.fakes.blob import FakeBlobClient
from foundry_api.tests.fakes.tables import FakeRunRepository

REQUEST = {"objects": [1, 2]}


@pytest.fixture()
def env(tmp_path):
    repo, queue = FakeRunRepository(), InMemoryJobQueue()
    service = RunService(repo, queue, FakeBlobClient(tmp_path), "job-requests")
    return service, queue, repo


def run(coro):
    return asyncio.run(coro)


def start(service, job="1001", kind=JobKind.TRACKING_RUN):
    return run(service.start_run(job, kind, user_id=1000, request=REQUEST))


def test_cancelled_ack_from_cancelling_ends_cancelled(env):
    """A leased run that is CANCELLING acks to CANCELLED (the valid path)."""
    service, *_ = env
    record = start(service)
    run(service.claim("1001", record.attempt_id, "w", 1))
    run(service.heartbeat("1001", record.attempt_id, "w"))
    run(service.request_cancel("1001", record.attempt_id))
    assert run(service.get("1001", record.attempt_id)).state is RunState.CANCELLING

    ack = run(service.fail("1001", record.attempt_id, "w", safe_message="Cancelled.", retryable=False, cancelled=True))
    assert ack.state is RunState.CANCELLED


def test_cancelled_ack_from_running_is_refused(env):
    """A leased run that is RUNNING (not CANCELLING) cannot ack a cancel: the
    state machine refuses the transition and it surfaces as a 409."""
    service, *_ = env
    record = start(service)
    run(service.claim("1001", record.attempt_id, "w", 1))
    run(service.heartbeat("1001", record.attempt_id, "w"))
    assert run(service.get("1001", record.attempt_id)).state is RunState.RUNNING

    with pytest.raises(RunConflict):
        run(service.fail("1001", record.attempt_id, "w", safe_message="Cancelled.", retryable=False, cancelled=True))
    # The run is still RUNNING (the refused transition changed nothing).
    assert run(service.get("1001", record.attempt_id)).state is RunState.RUNNING


def test_cancelled_ack_from_queued_is_refused(env):
    """A QUEUED run is not leased, so ``fail(cancelled=True)`` is refused before
    it even reaches the transition (the lease check fails first)."""
    service, *_ = env
    record = start(service)
    assert run(service.get("1001", record.attempt_id)).state is RunState.QUEUED

    with pytest.raises(RunConflict):
        run(service.fail("1001", record.attempt_id, "w", safe_message="Cancelled.", retryable=False, cancelled=True))
    # The run is still QUEUED (nothing changed).
    assert run(service.get("1001", record.attempt_id)).state is RunState.QUEUED
