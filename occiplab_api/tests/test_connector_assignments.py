"""Assignments: the line order, the filters, the claim race, releases, the env
allowlist, the GPUs by UUID, and the long poll."""

from __future__ import annotations

import asyncio
import re
import time

from cvf_core.domain.state_machine import RunState
from cvf_core.queue.messages import JobKind
from occiplab_api.compute.assignment import ENV_ALLOWLIST
from occiplab_api.compute.placement import Placement
from occiplab_api.tests.test_connector_fixtures import (  # noqa: F401  (env is a fixture)
    env,
    offer,
    pair_machine,
)

JWT_SHAPE = re.compile(r"eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")
REQUEST = {"objects": [1, 2]}


def _auth(credential: str) -> dict:
    return {"Authorization": f"Connector {credential}"}


def start_machine_run(container, kind: JobKind, pool_id: str, machine_id: str = "", job: str = "1001", user_id: int = 1000,
                      device_id: str = ""):
    return asyncio.run(
        container.services["runs"].start_run(
            job, kind, user_id, REQUEST,
            placement=Placement(type="machine", pool_id=pool_id, machine_id=machine_id, device_id=device_id),
        )
    )


def test_the_line_is_served_oldest_first_within_a_priority(env):
    client, container, fakes = env
    body = pair_machine(client)
    pool = body["poolId"]
    first = start_machine_run(container, JobKind.TRACKING_RUN, pool, job="1001")
    second = start_machine_run(container, JobKind.TRACKING_RUN, pool, job="1002")
    res = client.post("/connector/v1/assignments:next", json=offer(), headers=_auth(body["credential"]))
    assert res.status_code == 200
    assert res.json()["attemptId"] == first.attempt_id
    res = client.post("/connector/v1/assignments:next", json=offer(), headers=_auth(body["credential"]))
    assert res.status_code == 200
    assert res.json()["attemptId"] == second.attempt_id
    # Nothing left: 204 after the (injected) poll window.
    start = time.monotonic()
    res = client.post("/connector/v1/assignments:next", json=offer(), headers=_auth(body["credential"]))
    assert res.status_code == 204
    assert time.monotonic() - start < 2.0


def test_a_higher_priority_kind_is_served_first(env):
    client, container, _ = env
    body = pair_machine(client)
    pool = body["poolId"]
    tracking = start_machine_run(container, JobKind.TRACKING_RUN, pool, job="1001")  # priority 5
    reanchor = start_machine_run(container, JobKind.REANCHOR_RUN, pool, job="1002")  # priority 1
    res = client.post("/connector/v1/assignments:next", json=offer(), headers=_auth(body["credential"]))
    assert res.status_code == 200
    assert res.json()["attemptId"] == reanchor.attempt_id
    assert res.json()["kind"] == "reanchor.run"


def test_a_row_for_another_machine_is_skipped_by_this_one(env):
    client, container, _ = env
    a = pair_machine(client, name="A")
    b = pair_machine(client, name="B")
    pool = a["poolId"]
    start_machine_run(container, JobKind.TRACKING_RUN, pool, machine_id=b["connectorId"], job="1001")
    # A's poll finds nothing it may take: 204.
    res = client.post("/connector/v1/assignments:next", json=offer(), headers=_auth(a["credential"]))
    assert res.status_code == 204
    # B's poll takes it.
    res = client.post("/connector/v1/assignments:next", json=offer(), headers=_auth(b["credential"]))
    assert res.status_code == 200


def test_a_row_whose_vram_no_offered_gpu_meets_is_skipped(env):
    client, container, _ = env
    body = pair_machine(client)
    pool = body["poolId"]
    start_machine_run(container, JobKind.TRACKING_RUN, pool, job="1001")  # needs 6000 MB per GPU
    res = client.post("/connector/v1/assignments:next", json=offer(free_vram=4000), headers=_auth(body["credential"]))
    assert res.status_code == 204
    # With enough VRAM the same row is taken.
    res = client.post("/connector/v1/assignments:next", json=offer(free_vram=21000), headers=_auth(body["credential"]))
    assert res.status_code == 200


def test_a_row_whose_role_or_kind_is_not_offered_is_skipped(env):
    client, container, _ = env
    body = pair_machine(client)
    pool = body["poolId"]
    start_machine_run(container, JobKind.TRAINING_RUN, pool, job="1001")  # role "training"
    # The connector does not have the training role enabled.
    res = client.post("/connector/v1/assignments:next", json=offer(roles=["tracking"]), headers=_auth(body["credential"]))
    assert res.status_code == 204
    # It offers the role but not the kind.
    res = client.post(
        "/connector/v1/assignments:next",
        json=offer(roles=["training"], kinds=["tracking.run"]),
        headers=_auth(body["credential"]),
    )
    assert res.status_code == 204
    # Both offered: taken.
    res = client.post(
        "/connector/v1/assignments:next",
        json=offer(roles=["training"], kinds=["training.run"]),
        headers=_auth(body["credential"]),
    )
    assert res.status_code == 200


def test_two_connectors_for_one_run_exactly_one_wins(env):
    client, container, fakes = env
    a = pair_machine(client, name="A")
    b = pair_machine(client, name="B")
    pool = a["poolId"]
    run = start_machine_run(container, JobKind.TRACKING_RUN, pool, job="1001")
    res_a = client.post("/connector/v1/assignments:next", json=offer(), headers=_auth(a["credential"]))
    res_b = client.post("/connector/v1/assignments:next", json=offer(), headers=_auth(b["credential"]))
    winners = [r for r in (res_a, res_b) if r.status_code == 200]
    losers = [r for r in (res_a, res_b) if r.status_code == 204]
    assert len(winners) == 1 and len(losers) == 1
    winner = winners[0].json()
    assert winner["attemptId"] == run.attempt_id
    # The run is held by exactly one connector, and the line row is gone.
    fresh = asyncio.run(container.services["runs"].get("1001", run.attempt_id))
    assert fresh.state is RunState.STARTING
    assert fresh.connector_id in (a["connectorId"], b["connectorId"])
    assert fakes["line_repo"].list_for_pool(pool) == []


def test_the_env_is_exactly_the_allowlist_and_the_token_is_not_in_it(env):
    client, container, _ = env
    body = pair_machine(client)
    pool = body["poolId"]
    start_machine_run(container, JobKind.TRACKING_RUN, pool, job="1001")
    res = client.post("/connector/v1/assignments:next", json=offer(), headers=_auth(body["credential"]))
    assert res.status_code == 200
    assignment = res.json()
    assert set(assignment["env"]) == set(ENV_ALLOWLIST)
    assert assignment["env"]["WORKER_MODE"] == "assigned"
    assert assignment["env"]["WORKER_API_URL"] == "https://api.example.com"
    assert assignment["env"]["OCCIPLAB_WORKER_ID"] == f"connector:{body['connectorId']}"
    # The run token is a field, never an environment variable.
    assert "runToken" in assignment and JWT_SHAPE.match(assignment["runToken"])
    assert not any("token" in k.lower() for k in assignment["env"])


def test_gpus_are_chosen_by_uuid_most_free_vram_first(env):
    client, container, _ = env
    body = pair_machine(client)
    pool = body["poolId"]
    start_machine_run(container, JobKind.TRACKING_RUN, pool, job="1001")  # one GPU, 6000 MB
    body_offer = {
        "freeGpus": [
            {"uuid": "GPU-small", "freeVramMb": 7000},
            {"uuid": "GPU-big", "freeVramMb": 24000},
            {"uuid": "GPU-tiny", "freeVramMb": 1000},
        ],
        "freeRamMb": 40000,
        "freeDiskGb": 410,
        "freeSlots": 1,
        "roles": ["tracking"],
        "kinds": ["tracking.run"],
    }
    res = client.post("/connector/v1/assignments:next", json=body_offer, headers=_auth(body["credential"]))
    assert res.status_code == 200
    # The one GPU it takes is the most free that meets the minimum.
    assert res.json()["gpuUuids"] == ["GPU-big"]


def test_a_pinned_run_is_handed_exactly_the_pinned_gpu_even_when_another_has_more_free_memory(env):
    client, container, _ = env
    body = pair_machine(client)
    pool = body["poolId"]
    start_machine_run(container, JobKind.TRACKING_RUN, pool, job="1001", device_id="GPU-pinned")  # one GPU, 6000 MB
    body_offer = {
        "freeGpus": [
            {"uuid": "GPU-pinned", "freeVramMb": 7000},
            {"uuid": "GPU-big", "freeVramMb": 24000},
        ],
        "freeRamMb": 40000,
        "freeDiskGb": 410,
        "freeSlots": 1,
        "roles": ["tracking"],
        "kinds": ["tracking.run"],
    }
    res = client.post("/connector/v1/assignments:next", json=body_offer, headers=_auth(body["credential"]))
    assert res.status_code == 200
    # The pin wins over the most-free-VRAM rule: exactly the pinned GPU, not the bigger one.
    assert res.json()["gpuUuids"] == ["GPU-pinned"]


def test_a_pinned_run_is_not_handed_to_an_offer_without_its_gpu(env):
    client, container, fakes = env
    body = pair_machine(client)
    pool = body["poolId"]
    run = start_machine_run(container, JobKind.TRACKING_RUN, pool, job="1001", device_id="GPU-pinned")
    # The offer holds another GPU with plenty of memory, but not the pinned one: the row is skipped.
    res = client.post("/connector/v1/assignments:next", json=offer(gpu_uuid="GPU-other"), headers=_auth(body["credential"]))
    assert res.status_code == 204
    fresh = asyncio.run(container.services["runs"].get("1001", run.attempt_id))
    assert fresh.state is RunState.QUEUED
    assert fakes["line_repo"].list_for_pool(pool)  # the row stays in the line


def test_a_pinned_run_is_skipped_when_the_offered_pinned_gpu_has_too_little_free_memory(env):
    client, container, fakes = env
    body = pair_machine(client)
    pool = body["poolId"]
    run = start_machine_run(container, JobKind.TRACKING_RUN, pool, job="1001", device_id="GPU-pinned")  # needs 6000 MB
    # The pinned GPU is offered, but with too little free memory: the row is skipped.
    res = client.post("/connector/v1/assignments:next", json=offer(gpu_uuid="GPU-pinned", free_vram=4000),
                      headers=_auth(body["credential"]))
    assert res.status_code == 204
    fresh = asyncio.run(container.services["runs"].get("1001", run.attempt_id))
    assert fresh.state is RunState.QUEUED
    assert fakes["line_repo"].list_for_pool(pool)
    # With enough free memory the same row is taken, on exactly the pinned GPU.
    res = client.post("/connector/v1/assignments:next", json=offer(gpu_uuid="GPU-pinned", free_vram=21000),
                      headers=_auth(body["credential"]))
    assert res.status_code == 200
    assert res.json()["gpuUuids"] == ["GPU-pinned"]


def test_the_run_assigned_audit_says_whether_the_run_was_pinned(env, caplog):
    import logging

    client, container, _ = env
    body = pair_machine(client)
    pool = body["poolId"]
    headers = _auth(body["credential"])
    caplog.set_level(logging.INFO, logger="occiplab.audit")
    start_machine_run(container, JobKind.TRACKING_RUN, pool, job="1001")  # unpinned
    res = client.post("/connector/v1/assignments:next", json=offer(), headers=headers)
    assert res.status_code == 200
    start_machine_run(container, JobKind.TRACKING_RUN, pool, job="1002", device_id="GPU-pinned")
    res = client.post("/connector/v1/assignments:next", json=offer(gpu_uuid="GPU-pinned"), headers=headers)
    assert res.status_code == 200
    assigned = [r for r in caplog.records if r.name == "occiplab.audit" and r.audit_event == "compute.run_assigned"]
    # The line serves oldest first: the unpinned run's assignment is audited first.
    assert [r.audit_fields["pinned"] for r in assigned] == [False, True]


def test_release_does_not_use_up_a_try_and_three_releases_make_the_machine_busy(env):
    client, container, fakes = env
    body = pair_machine(client)
    pool = body["poolId"]
    run = start_machine_run(container, JobKind.TRACKING_RUN, pool, job="1001")
    headers = _auth(body["credential"])
    for i in range(3):
        res = client.post("/connector/v1/assignments:next", json=offer(), headers=headers)
        assert res.status_code == 200, res.text
        released = client.post(
            f"/connector/v1/assignments/{run.attempt_id}/release", json={"reason": "gpu_unavailable"}, headers=headers
        )
        assert released.status_code == 204
        fresh = asyncio.run(container.services["runs"].get("1001", run.attempt_id))
        # Back in line, and the try the claim counted is given back.
        assert fresh.state is RunState.QUEUED
        assert fresh.dequeue_count == 0
        assert fakes["line_repo"].list_for_pool(pool)  # the row is back
    # After three releases in a row the machine is held out: 204, and busyUntil is set.
    row = fakes["connector_repo"].get(pool, body["connectorId"])
    assert row["status"] == "busy"
    assert row["busyUntil"]
    res = client.post("/connector/v1/assignments:next", json=offer(), headers=headers)
    assert res.status_code == 204


def test_a_claim_after_releases_still_counts_and_the_run_fails_after_max_dequeue(env):
    client, container, _ = env
    body = pair_machine(client)
    pool = body["poolId"]
    run = start_machine_run(container, JobKind.TRACKING_RUN, pool, job="1001")
    headers = _auth(body["credential"])
    runs = container.services["runs"]
    # Crash on every try: claim, stop (crashed, retryable), until the tries are used up.
    # A reconciler pass requeues the RETRYING run back into the pool's line, as in production.
    for _ in range(3):  # dispatch_max_dequeue
        res = client.post("/connector/v1/assignments:next", json=offer(), headers=headers)
        assert res.status_code == 200, res.text
        stopped = client.post(
            f"/connector/v1/assignments/{run.attempt_id}/stopped",
            json={"exitCode": 1, "reason": "crashed", "logTail": "must-not-appear"},
            headers=headers,
        )
        assert stopped.status_code == 204
        asyncio.run(runs.reconcile())
    fresh = asyncio.run(runs.get("1001", run.attempt_id))
    # The fourth claim is refused: the tries are used up, so the run ends FAILED.
    res = client.post("/connector/v1/assignments:next", json=offer(), headers=headers)
    assert res.status_code == 204
    assert fresh.state is RunState.FAILED


def test_stopped_user_stopped_cancels_with_the_machine_name_and_never_fails(env):
    client, container, _ = env
    body = pair_machine(client, name="Desk PC")
    pool = body["poolId"]
    run = start_machine_run(container, JobKind.TRACKING_RUN, pool, job="1001")
    headers = _auth(body["credential"])
    res = client.post("/connector/v1/assignments:next", json=offer(), headers=headers)
    assert res.status_code == 200
    stopped = client.post(
        f"/connector/v1/assignments/{run.attempt_id}/stopped",
        json={"exitCode": 0, "reason": "user_stopped", "logTail": "secret-tail"},
        headers=headers,
    )
    assert stopped.status_code == 204
    fresh = asyncio.run(container.services["runs"].get("1001", run.attempt_id))
    assert fresh.state is RunState.CANCELLED
    assert fresh.error == "Stopped on Desk PC"


def test_stopped_crashed_fails_retryable_with_a_safe_message_and_never_the_log_tail(env):
    client, container, _ = env
    body = pair_machine(client)
    pool = body["poolId"]
    run = start_machine_run(container, JobKind.TRACKING_RUN, pool, job="1001")
    headers = _auth(body["credential"])
    res = client.post("/connector/v1/assignments:next", json=offer(), headers=headers)
    assert res.status_code == 200
    stopped = client.post(
        f"/connector/v1/assignments/{run.attempt_id}/stopped",
        json={"exitCode": 137, "reason": "oom", "logTail": "top-secret-log-line"},
        headers=headers,
    )
    assert stopped.status_code == 204
    fresh = asyncio.run(container.services["runs"].get("1001", run.attempt_id))
    # Retryable: back in RETRYING (tries remain), with the safe fixed message.
    assert fresh.state is RunState.RETRYING
    assert "top-secret-log-line" not in (fresh.error or "")
    assert fresh.error


def test_stopped_disk_limit_fails_with_its_own_message_and_is_not_retried(env):
    client, container, _ = env
    body = pair_machine(client)
    pool = body["poolId"]
    run = start_machine_run(container, JobKind.TRACKING_RUN, pool, job="1001")
    headers = _auth(body["credential"])
    res = client.post("/connector/v1/assignments:next", json=offer(), headers=headers)
    assert res.status_code == 200
    stopped = client.post(
        f"/connector/v1/assignments/{run.attempt_id}/stopped",
        json={"exitCode": 1, "reason": "disk_limit", "logTail": "top-secret-log-line"},
        headers=headers,
    )
    assert stopped.status_code == 204
    fresh = asyncio.run(container.services["runs"].get("1001", run.attempt_id))
    assert fresh.state is RunState.FAILED
    assert fresh.error == "The run stopped on the machine (it used more disk space than its limit)."


def test_a_run_started_while_a_poll_is_held_is_handed_out_right_away(env):
    client, container, _ = env
    body = pair_machine(client)
    pool = body["poolId"]
    import threading

    result = {}

    def hold():
        # A fresh client on the same app (one TestClient is not shared across threads).
        from fastapi.testclient import TestClient

        with TestClient(client.app) as other:
            result["start"] = time.monotonic()
            result["res"] = other.post("/connector/v1/assignments:next", json=offer(), headers=_auth(body["credential"]))

    thread = threading.Thread(target=hold)
    thread.start()
    time.sleep(0.1)  # the poll is now holding
    start_machine_run(container, JobKind.TRACKING_RUN, pool, job="1001")
    thread.join(5)
    assert result["res"].status_code == 200
    # The signal woke the hold: it came back well before the fallback re-read would have.
    assert time.monotonic() - result["start"] < 1.0


def test_with_a_dead_signal_the_fallback_reread_still_hands_out_the_run(env):
    client, container, _ = env
    body = pair_machine(client)
    pool = body["poolId"]
    # Kill the signal: publish no longer wakes anyone.
    fakes_signal = container.services["compute_signal"]
    original_publish = fakes_signal.publish

    async def dead_publish(pool_id):
        return None

    fakes_signal.publish = dead_publish
    try:
        import threading

        result = {}

        def hold():
            from fastapi.testclient import TestClient

            with TestClient(client.app) as other:
                result["start"] = time.monotonic()
                result["res"] = other.post("/connector/v1/assignments:next", json=offer(), headers=_auth(body["credential"]))

        thread = threading.Thread(target=hold)
        thread.start()
        time.sleep(0.1)  # the poll is now holding
        start_machine_run(container, JobKind.TRACKING_RUN, pool, job="1001")
        thread.join(5)
        # No signal woke it: the fallback re-read (the hold interval) handed the run out.
        assert result["res"].status_code == 200
    finally:
        fakes_signal.publish = original_publish


def test_the_assignment_carries_the_descriptor_limits_and_grace(env):
    client, container, _ = env
    body = pair_machine(client)
    pool = body["poolId"]
    start_machine_run(container, JobKind.TRACKING_RUN, pool, job="1001")
    res = client.post("/connector/v1/assignments:next", json=offer(), headers=_auth(body["credential"]))
    assert res.status_code == 200
    assignment = res.json()
    assert assignment["limits"] == {"maxRuntimeMinutes": 240, "ramMb": 8000, "scratchGb": 20}
    assert assignment["cancelGraceSeconds"] == 60
    assert assignment["scratchGb"] == 20
    assert assignment["runtime"]["role"] == "tracking"
    # No bundle is published in a development checkout: version 0.0.0, empty digest and key.
    assert assignment["runtime"]["version"] == "0.0.0"
    assert assignment["runtime"]["manifestSha256"] == ""
    assert assignment["runtime"]["bundleKey"] == ""


def test_no_credential_or_token_leaks_into_logs_or_audit(env, caplog):
    import logging

    client, container, _ = env
    body = pair_machine(client)
    pool = body["poolId"]
    start_machine_run(container, JobKind.TRACKING_RUN, pool, job="1001")
    headers = _auth(body["credential"])
    with caplog.at_level(logging.DEBUG):
        res = client.post("/connector/v1/assignments:next", json=offer(), headers=headers)
        assert res.status_code == 200
        client.post(
            f"/connector/v1/assignments/{res.json()['attemptId']}/stopped",
            json={"exitCode": 1, "reason": "crashed", "logTail": "leak-check-tail"},
            headers=headers,
        )
    everything = "\n".join(r.getMessage() for r in caplog.records)
    assert "cvfc_" not in everything
    assert not JWT_SHAPE.search(everything)
    assert "leak-check-tail" not in everything


def test_a_poll_whose_client_has_gone_does_not_claim_work(env, monkeypatch):
    from starlette.requests import Request

    client, container, fakes = env
    body = pair_machine(client)
    run = start_machine_run(container, JobKind.TRACKING_RUN, body["poolId"], job="1001")

    async def gone(self) -> bool:
        return True

    with monkeypatch.context() as patched:
        patched.setattr(Request, "is_disconnected", gone)
        res = client.post("/connector/v1/assignments:next", json=offer(), headers=_auth(body["credential"]))
        assert res.status_code == 204

    # The run is still waiting, and a connector that is still there takes it.
    res = client.post("/connector/v1/assignments:next", json=offer(), headers=_auth(body["credential"]))
    assert res.status_code == 200
    assert res.json()["attemptId"] == run.attempt_id


# -- the heartbeat names the runs the connector holds ---------------------------


def _claim(client, container, body, job="1001", kind=JobKind.TRACKING_RUN):
    run = start_machine_run(container, kind, body["poolId"], job=job)
    res = client.post("/connector/v1/assignments:next", json=offer(), headers=_auth(body["credential"]))
    assert res.status_code == 200 and res.json()["attemptId"] == run.attempt_id
    return run


def _beat(client, body, running, **extra):
    return client.post(
        "/connector/v1/heartbeat",
        json={"connectorVersion": "0.1.0", "status": "busy", "running": running, **extra},
        headers=_auth(body["credential"]),
    )


def test_the_heartbeat_names_the_connectors_own_run(env):
    client, container, _ = env
    body = pair_machine(client)
    run = _claim(client, container, body)
    res = _beat(client, body, [{"jobId": "1001", "attemptId": run.attempt_id}])
    assert res.status_code == 200
    runs = res.json()["runs"]
    assert len(runs) == 1
    assert runs[0]["attemptId"] == run.attempt_id
    assert runs[0]["kind"] == "tracking"
    assert "percent" in runs[0] and "jobName" in runs[0]


def test_the_heartbeat_leaves_out_another_connectors_run(env):
    client, container, _ = env
    mine = pair_machine(client, name="Mine")
    other = pair_machine(client, name="Other")
    run = _claim(client, container, other)
    res = _beat(client, mine, [{"jobId": "1001", "attemptId": run.attempt_id}, {"jobId": "9", "attemptId": "nope"}])
    assert res.status_code == 200
    assert res.json()["runs"] == []


def test_the_heartbeat_leaves_out_a_run_that_has_ended(env):
    client, container, _ = env
    body = pair_machine(client)
    run = _claim(client, container, body)
    runs = container.services["runs"]
    worker = f"connector:{body['connectorId']}"
    asyncio.run(runs.heartbeat("1001", run.attempt_id, worker))
    asyncio.run(runs.complete("1001", run.attempt_id, worker, {}))
    assert asyncio.run(runs.get("1001", run.attempt_id)).state is RunState.COMPLETED
    res = _beat(client, body, [{"jobId": "1001", "attemptId": run.attempt_id}])
    assert res.json()["runs"] == []


def test_the_heartbeat_names_at_most_eight_runs(env):
    client, container, _ = env
    body = pair_machine(client)
    running = []
    for n in range(10):
        run = _claim(client, container, body, job=str(2000 + n))
        running.append({"jobId": str(2000 + n), "attemptId": run.attempt_id})
    res = _beat(client, body, running)
    assert len(res.json()["runs"]) == 8


def test_the_wait_for_the_runtime_is_logged_once_per_attempt(env, caplog):
    client, container, _ = env
    body = pair_machine(client)
    run = _claim(client, container, body)
    preparing = {"role": "tracking", "version": "1.0", "doneMb": 10, "totalMb": 100}
    with caplog.at_level("INFO", logger="occiplab_api.api.connector.router"):
        for _ in range(3):
            _beat(client, body, [{"jobId": "1001", "attemptId": run.attempt_id}], preparing=preparing)
        _beat(client, body, [{"jobId": "1001", "attemptId": run.attempt_id}])
    lines = [r.getMessage() for r in caplog.records if "connector.run_waited_for_runtime" in r.getMessage()]
    assert len(lines) == 1
    assert run.attempt_id in lines[0] and body["connectorId"] in lines[0] and "role=tracking" in lines[0]
