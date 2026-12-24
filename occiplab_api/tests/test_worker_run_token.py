"""The run token on the worker API: a token is bound to one run attempt and one
claim (try); the body's workerId is ignored with a token; heartbeats rotate it.

The shared-secret and Entra paths are covered by the existing worker tests and
are unchanged.
"""

from __future__ import annotations

import asyncio
import dataclasses

import jwt as pyjwt
import pytest
from fastapi.testclient import TestClient

from cvf_core.domain.state_machine import RunState
from cvf_core.queue.messages import JobKind
from occiplab_api.api.internal.worker import router as worker_router
from occiplab_api.compute.placement import Placement
from occiplab_api.compute.run_token import mint_run_token
from occiplab_api.tests.test_connector_fixtures import SIGNING_KEY, build_env

REQUEST = {"objects": [1, 2]}


def _start_machine_run(container, job: str = "1001", kind: JobKind = JobKind.TRACKING_RUN):
    return asyncio.run(
        container.services["runs"].start_run(
            job, kind, 1000, REQUEST,
            placement=Placement(type="machine", pool_id="PL01TESTPOOL00000000000000000", machine_id=""),
        )
    )


@pytest.fixture()
def env(tmp_path):
    app, container, fakes = build_env(tmp_path)
    app.include_router(worker_router)
    with TestClient(app) as client:
        yield client, container, fakes


def _worker_headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def _claim_token(container, run, connector_id: str = "AG01TESTCONNECTOR000000000000") -> str:
    return mint_run_token(
        SIGNING_KEY,
        connector_id=connector_id,
        job_id=run.job_id,
        attempt_id=run.attempt_id,
        try_number=run.dequeue_count,
        kind=run.kind.value,
        lifetime_seconds=300,
    )


def test_a_token_from_an_earlier_try_of_the_same_attempt_is_a_403(env):
    client, container, fakes = env
    pool = "PL01TESTPOOL00000000000000000"
    run = _start_machine_run(container)
    runs = container.services["runs"]
    connector = "AG01TESTCONNECTOR000000000000"
    # Claim (try 1), crash (the try is not given back), requeue, claim again (try 2).
    # A release would give the try back, and the old token would still be current.
    asyncio.run(runs.claim_for_connector(run.job_id, run.attempt_id, connector_id=connector, pool_id=pool))
    stale = _claim_token(container, asyncio.run(runs.get(run.job_id, run.attempt_id)))
    asyncio.run(runs.fail(run.job_id, run.attempt_id, f"connector:{connector}", safe_message="crashed", retryable=True))
    asyncio.run(runs.reconcile())
    fresh_run = asyncio.run(runs.claim_for_connector(run.job_id, run.attempt_id, connector_id=connector, pool_id=pool))
    assert fresh_run.dequeue_count == 2
    # The token of the first try no longer matches the run's claim count.
    res = client.post(
        f"/internal/v1/worker/jobs/{run.job_id}/attempts/{run.attempt_id}/heartbeat",
        json={"workerId": f"connector:{connector}"},
        headers=_worker_headers(stale),
    )
    assert res.status_code == 403
    assert res.json()["code"] == "worker.run_token_scope"
    # A token of the current try passes.
    res = client.post(
        f"/internal/v1/worker/jobs/{run.job_id}/attempts/{run.attempt_id}/heartbeat",
        json={"workerId": f"connector:{connector}"},
        headers=_worker_headers(_claim_token(container, fresh_run, connector)),
    )
    assert res.status_code == 200


def test_a_wrong_job_or_attempt_in_the_path_is_a_403(env):
    client, container, _ = env
    run = _start_machine_run(container)
    runs = container.services["runs"]
    connector = "AG01TESTCONNECTOR000000000000"
    asyncio.run(runs.claim_for_connector(run.job_id, run.attempt_id, connector_id=connector, pool_id=run.pool_id))
    token = _claim_token(container, asyncio.run(runs.get(run.job_id, run.attempt_id)), connector)
    # Another job in the path.
    res = client.post(
        f"/internal/v1/worker/jobs/9999/attempts/{run.attempt_id}/heartbeat",
        json={"workerId": f"connector:{connector}"},
        headers=_worker_headers(token),
    )
    assert res.status_code == 403
    # Another attempt in the path.
    res = client.post(
        f"/internal/v1/worker/jobs/{run.job_id}/attempts/some-other-attempt/heartbeat",
        json={"workerId": f"connector:{connector}"},
        headers=_worker_headers(token),
    )
    assert res.status_code == 403


def test_an_expired_token_is_a_401(env):
    client, container, _ = env
    run = _start_machine_run(container)
    runs = container.services["runs"]
    connector = "AG01TESTCONNECTOR000000000000"
    asyncio.run(runs.claim_for_connector(run.job_id, run.attempt_id, connector_id=connector, pool_id=run.pool_id))
    expired = mint_run_token(
        SIGNING_KEY, connector_id=connector, job_id=run.job_id, attempt_id=run.attempt_id,
        try_number=1, kind=run.kind.value, lifetime_seconds=-60,
    )
    res = client.post(
        f"/internal/v1/worker/jobs/{run.job_id}/attempts/{run.attempt_id}/heartbeat",
        json={"workerId": f"connector:{connector}"},
        headers=_worker_headers(expired),
    )
    assert res.status_code == 401


def test_a_token_after_the_run_is_terminal_is_a_401(env):
    client, container, _ = env
    run = _start_machine_run(container)
    runs = container.services["runs"]
    connector = "AG01TESTCONNECTOR000000000000"
    asyncio.run(runs.claim_for_connector(run.job_id, run.attempt_id, connector_id=connector, pool_id=run.pool_id))
    token = _claim_token(container, asyncio.run(runs.get(run.job_id, run.attempt_id)), connector)
    # STARTING -> RUNNING (a complete is only legal from RUNNING/FINALIZING), then terminal.
    asyncio.run(runs.heartbeat(run.job_id, run.attempt_id, f"connector:{connector}"))
    asyncio.run(runs.complete(run.job_id, run.attempt_id, f"connector:{connector}", {}))
    res = client.post(
        f"/internal/v1/worker/jobs/{run.job_id}/attempts/{run.attempt_id}/heartbeat",
        json={"workerId": f"connector:{connector}"},
        headers=_worker_headers(token),
    )
    assert res.status_code == 401
    assert res.json()["code"] == "worker.run_token_invalid"


def test_a_heartbeat_returns_a_fresh_token_for_the_same_run_and_claim(env):
    client, container, _ = env
    run = _start_machine_run(container)
    runs = container.services["runs"]
    connector = "AG01TESTCONNECTOR000000000000"
    asyncio.run(runs.claim_for_connector(run.job_id, run.attempt_id, connector_id=connector, pool_id=run.pool_id))
    token = _claim_token(container, asyncio.run(runs.get(run.job_id, run.attempt_id)), connector)
    res = client.post(
        f"/internal/v1/worker/jobs/{run.job_id}/attempts/{run.attempt_id}/heartbeat",
        json={"workerId": f"connector:{connector}"},
        headers=_worker_headers(token),
    )
    assert res.status_code == 200
    rotated = res.json().get("runToken")
    assert rotated
    # Same run and claim: it decodes to the same job/att/try. (Minted in the same second it is
    # byte-identical to the old one; a later heartbeat gets a strictly newer exp.)
    claims = pyjwt.decode(rotated, SIGNING_KEY, algorithms=["HS256"], audience="cvf-worker", issuer="cvf-api")
    assert claims["job"] == run.job_id and claims["att"] == run.attempt_id and claims["try"] == 1
    # And the rotated token works.
    res = client.post(
        f"/internal/v1/worker/jobs/{run.job_id}/attempts/{run.attempt_id}/heartbeat",
        json={"workerId": f"connector:{connector}"},
        headers=_worker_headers(rotated),
    )
    assert res.status_code == 200


def test_a_body_worker_id_different_from_the_token_sub_is_ignored(env):
    client, container, _ = env
    run = _start_machine_run(container)
    runs = container.services["runs"]
    connector = "AG01TESTCONNECTOR000000000000"
    asyncio.run(runs.claim_for_connector(run.job_id, run.attempt_id, connector_id=connector, pool_id=run.pool_id))
    token = _claim_token(container, asyncio.run(runs.get(run.job_id, run.attempt_id)), connector)
    # The body names a different worker; the lease is checked against the token's subject.
    res = client.post(
        f"/internal/v1/worker/jobs/{run.job_id}/attempts/{run.attempt_id}/heartbeat",
        json={"workerId": "some-other-worker"},
        headers=_worker_headers(token),
    )
    assert res.status_code == 200
    # And a complete under the foreign body id still acts on the token's lease.
    res = client.post(
        f"/internal/v1/worker/jobs/{run.job_id}/attempts/{run.attempt_id}/complete",
        json={"workerId": "some-other-worker", "result": {}},
        headers=_worker_headers(token),
    )
    assert res.status_code == 200
    assert res.json()["state"] == "COMPLETED"


def test_claim_with_a_token_does_not_change_the_run_and_returns_its_request(env):
    client, container, _ = env
    run = _start_machine_run(container)
    runs = container.services["runs"]
    connector = "AG01TESTCONNECTOR000000000000"
    claimed = asyncio.run(runs.claim_for_connector(run.job_id, run.attempt_id, connector_id=connector, pool_id=run.pool_id))
    token = _claim_token(container, claimed, connector)
    before = asyncio.run(runs.get(run.job_id, run.attempt_id))
    res = client.post(
        f"/internal/v1/worker/jobs/{run.job_id}/attempts/{run.attempt_id}/claim",
        json={"workerId": f"connector:{connector}", "dequeueCount": 99},
        headers=_worker_headers(token),
    )
    assert res.status_code == 200
    body = res.json()
    assert body["request"] == REQUEST
    after = asyncio.run(runs.get(run.job_id, run.attempt_id))
    # The claim is not re-applied: the dequeue count is the one the connector claim set.
    assert after.dequeue_count == before.dequeue_count == 1
    assert after.state is RunState.STARTING


def test_the_shared_secret_path_is_unchanged(env, monkeypatch):
    client, container, _ = env
    secret = "s" * 40
    container.settings = dataclasses.replace(container.settings, worker_shared_secret=secret)
    run = _start_machine_run(container)
    res = client.post(
        f"/internal/v1/worker/jobs/{run.job_id}/attempts/{run.attempt_id}/claim",
        json={"workerId": "cloud-worker", "dequeueCount": 1},
        headers={"Authorization": f"Bearer {secret}"},
    )
    assert res.status_code == 200
    assert res.json()["run"]["state"] == "STARTING"
    # No run token in the response for a secret-authenticated worker.
    assert res.json().get("runToken") in (None, "") or "runToken" not in res.json()
