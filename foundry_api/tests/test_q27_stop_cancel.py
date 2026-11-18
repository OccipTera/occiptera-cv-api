"""Q27: a stopped run ends up terminal CANCELLED immediately, even with a dead worker.

The job is marked CANCELLED the moment the user stops it. The run record must
agree within seconds — it must not sit in STARTING/RUNNING/CANCELLING waiting
for a worker that is gone and will never ack. ``request_cancel(force=True)``
makes the run terminal CANCELLED on the spot.
"""

import asyncio

import pytest

from foundry_api.dispatch.job_queue import InMemoryJobQueue
from foundry_api.dispatch.messages import JobKind
from foundry_api.dispatch.service import RunService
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


def start(service, job="1001"):
    return run(service.start_run(job, JobKind.TRACKING_RUN, user_id=1000, request=REQUEST))


def test_force_cancel_makes_a_running_run_terminal_immediately(env):
    service, *_ = env
    record = start(service)
    run(service.claim("1001", record.attempt_id, "w", 1))
    run(service.heartbeat("1001", record.attempt_id, "w", stage="tracking", progress=40.0))
    assert run(service.get("1001", record.attempt_id)).state is RunState.RUNNING

    # The worker is gone (no ack will come). Forcing the cancel ends the run now.
    cancelled = run(service.request_cancel("1001", record.attempt_id, force=True))
    assert cancelled.state is RunState.CANCELLED
    assert cancelled.finished_at is not None
    # The lease is released so no stale worker can keep touching the run.
    assert cancelled.lease_owner is None
    assert cancelled.lease_expires_at is None


def test_force_cancel_makes_a_starting_run_terminal_immediately(env):
    service, *_ = env
    record = start(service)
    run(service.claim("1001", record.attempt_id, "w", 1))  # STARTING, no heartbeat yet
    assert run(service.get("1001", record.attempt_id)).state is RunState.STARTING

    cancelled = run(service.request_cancel("1001", record.attempt_id, force=True))
    assert cancelled.state is RunState.CANCELLED
    assert cancelled.finished_at is not None


def test_force_cancel_resolves_a_stuck_cancelling_run(env):
    service, *_ = env
    record = start(service)
    run(service.claim("1001", record.attempt_id, "w", 1))
    run(service.heartbeat("1001", record.attempt_id, "w"))
    # A cooperative cancel leaves it CANCELLING, waiting for an ack that never comes.
    run(service.request_cancel("1001", record.attempt_id))
    assert run(service.get("1001", record.attempt_id)).state is RunState.CANCELLING

    # The job was stopped; force it to terminal so the card stops showing a chip.
    cancelled = run(service.request_cancel("1001", record.attempt_id, force=True))
    assert cancelled.state is RunState.CANCELLED
    assert cancelled.finished_at is not None


def test_force_cancel_on_a_queued_run_is_terminal(env):
    service, *_ = env
    record = start(service)
    assert record.state is RunState.QUEUED
    cancelled = run(service.request_cancel("1001", record.attempt_id, force=True))
    assert cancelled.state is RunState.CANCELLED


def test_cancelling_a_terminal_run_is_a_conflict(env):
    """The endpoint guards ``state not in TERMINAL`` before cancelling; at the
    service level a terminal run rejects the cancel (it changes nothing)."""
    from foundry_api.dispatch.service import RunConflict

    service, *_ = env
    record = start(service)
    run(service.request_cancel("1001", record.attempt_id, force=True))
    with pytest.raises(RunConflict):
        run(service.request_cancel("1001", record.attempt_id, force=True))
    assert run(service.get("1001", record.attempt_id)).state is RunState.CANCELLED
