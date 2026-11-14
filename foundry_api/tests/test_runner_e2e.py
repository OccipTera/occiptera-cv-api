"""End-to-end dispatch: API (TestClient) + RunService + queue + worker Runner.

The API side uses the fake run table and an in-memory queue; the runner talks
to the real worker routes over the TestClient, so claim/heartbeat/complete/fail
are exercised through HTTP exactly as a deployed worker would.
"""

import dataclasses
import threading
import time

import pytest
from fastapi.testclient import TestClient

from foundry_api.dispatch.job_queue import InMemoryJobQueue
from foundry_api.dispatch.messages import JobKind
from foundry_api.dispatch.service import RunService
from foundry_api.dispatch.state_machine import RunState
from workers.runner import HttpWorkerApi, NonRetryable, Runner, RunnerConfig

SECRET = "s" * 40


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture()
def system(fake_container):
    from foundry_api.main import app

    container = fake_container
    container.settings = dataclasses.replace(container.settings, worker_shared_secret=SECRET)
    clock = Clock()
    queue = InMemoryJobQueue(clock)
    service = RunService(container.run_repo, queue, container.blob_client, "job-requests")
    container.services["runs"] = service
    container.job_queue = queue
    with TestClient(app, headers={"Authorization": f"Bearer {SECRET}"}) as client:
        api = HttpWorkerApi("http://testserver", SECRET, client=client)

        def make_runner(handlers, **cfg):
            config = RunnerConfig(heartbeat_seconds=cfg.pop("heartbeat_seconds", 1), **cfg)
            return Runner(queue, api, handlers, ["jobs-tracking"], config)

        yield service, queue, clock, make_runner, client


def start(service, job="1001"):
    import asyncio

    return asyncio.run(service.start_run(job, JobKind.TRACKING_RUN, 1000, {"objects": [1]}))


def get(service, run):
    import asyncio

    return asyncio.run(service.get(run.job_id, run.attempt_id))


def test_successful_run(system):
    service, queue, _, make_runner, _ = system
    run = start(service)
    seen = {}

    def handler(ctx):
        seen["request"] = ctx.request
        ctx.report("propagating", 50.0, 5, 10)
        return {"frames": 10}

    assert make_runner({JobKind.TRACKING_RUN: handler}).run_once() is True
    final = get(service, run)
    assert final.state is RunState.COMPLETED and final.result == {"frames": 10}
    assert seen["request"] == {"objects": [1]}
    assert queue.depth("jobs-tracking") == 0  # message deleted
    assert make_runner({}).run_once() is False  # nothing left


def test_cancel_during_a_run_stops_the_handler_via_heartbeat(system):
    import asyncio

    service, queue, _, make_runner, _ = system
    run = start(service)
    started = threading.Event()

    def handler(ctx):
        started.set()
        for _ in range(200):
            ctx.check_cancel()
            time.sleep(0.05)
        return {}

    runner = make_runner({JobKind.TRACKING_RUN: handler}, heartbeat_seconds=0.1)
    worker = threading.Thread(target=runner.run_once)
    worker.start()
    assert started.wait(5)
    asyncio.run(service.request_cancel(run.job_id, run.attempt_id))
    worker.join(10)
    assert not worker.is_alive()
    assert get(service, run).state is RunState.CANCELLED
    assert queue.depth("jobs-tracking") == 0


def test_crash_is_retried_then_succeeds_on_redelivery(system):
    service, queue, clock, make_runner, _ = system
    run = start(service)
    calls = {"n": 0}

    def flaky(ctx):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom with internal details /secret/path")
        return {"ok": True}

    runner = make_runner({JobKind.TRACKING_RUN: flaky})
    runner.run_once()
    failed = get(service, run)
    assert failed.state is RunState.RETRYING
    assert "secret" not in (failed.error or "")  # only a safe message is stored
    assert queue.depth("jobs-tracking") == 1  # message left in place

    clock.now += runner.config.lease_seconds + 1  # visibility timeout passes
    runner.run_once()
    assert get(service, run).state is RunState.COMPLETED and calls["n"] == 2


def test_non_retryable_failure_is_final_and_message_removed(system):
    service, queue, _, make_runner, _ = system
    run = start(service)

    def bad(ctx):
        raise NonRetryable("The video could not be decoded.")

    make_runner({JobKind.TRACKING_RUN: bad}).run_once()
    final = get(service, run)
    assert final.state is RunState.FAILED and final.error == "The video could not be decoded."
    assert queue.depth("jobs-tracking") == 0


def test_poison_after_max_dequeue(system):
    service, queue, clock, make_runner, _ = system
    run = start(service)
    runner = make_runner({JobKind.TRACKING_RUN: lambda ctx: (_ for _ in ()).throw(RuntimeError("x"))}, max_dequeue=2)
    for _ in range(2):
        runner.run_once()
        clock.now += runner.config.lease_seconds + 1
    runner.run_once()  # third delivery exceeds max_dequeue
    assert get(service, run).state is RunState.FAILED
    assert queue.depth("jobs-tracking") == 0
    assert queue.depth("jobs-tracking-poison") == 1


def test_redundant_delivery_of_a_finished_attempt_is_dropped(system):
    service, queue, clock, make_runner, _ = system
    run = start(service)
    make_runner({JobKind.TRACKING_RUN: lambda ctx: {}}).run_once()
    # A duplicate message for the same, already-completed attempt.
    import asyncio

    asyncio.run(service._send(get(service, run), ""))
    ran = {"n": 0}
    make_runner({JobKind.TRACKING_RUN: lambda ctx: ran.__setitem__("n", ran["n"] + 1) or {}}).run_once()
    assert ran["n"] == 0  # the handler never ran again
    assert queue.depth("jobs-tracking") == 0


def test_worker_api_requires_the_secret(system):
    *_, client = system
    res = client.post(
        "/internal/v1/worker/jobs/1/attempts/a/claim",
        json={"workerId": "w"}, headers={"Authorization": "Bearer wrong"},
    )
    assert res.status_code == 401
