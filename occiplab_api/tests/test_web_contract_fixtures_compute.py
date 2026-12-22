"""The web app's fixtures for the machines screens are real API responses, like the others (see test_web_contract_fixtures).

Ids and times that change on every run are replaced by fixed ones before the response is compared or written, so the fixture files
stay stable.
"""

from __future__ import annotations

import json
import re

from cvf_core.queue.messages import JobKind
from occiplab_api.tests.test_compute_api_routes import _start_machine_run, env  # noqa: F401
from occiplab_api.tests.test_connector_fixtures import pair_machine
from occiplab_api.tests.test_web_contract_fixtures import _check

_ULID = re.compile(r"\b[0-9A-HJKMNP-TV-Z]{26}\b")
_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(\+00:00|Z)?")


def _stable(body, ids: dict[str, str]):
    """The same body with every known id swapped for a fixed one, every ULID for a fixed one and every timestamp for a fixed one."""
    text = json.dumps(body)
    for real, fixed in ids.items():
        text = text.replace(real, fixed)
    text = _ULID.sub("01J0000000000000000000FIXED", text)
    text = _STAMP.sub("2026-11-26T12:00:00+00:00", text)
    return json.loads(text)


def _heartbeat(client, paired, *, free_vram=21000, status="idle"):
    caps = {
        "gpus": [{"index": 0, "uuid": "GPU-5f1c", "name": "NVIDIA GeForce RTX 3090", "vramMb": 24576, "freeVramMb": free_vram,
                  "computeCapability": "8.6", "driver": "581.15"}],
        "platform": "win-x64", "diskFreeGb": 410, "maxConcurrentRuns": 1,
        "workloads": ["tracking.run", "reanchor.run", "training.run"],
    }
    res = client.post(
        "/connector/v1/heartbeat",
        json={"connectorVersion": "0.1.0", "status": status, "capabilities": caps},
        headers={"Authorization": f"Connector {paired['credential']}"},
    )
    assert res.status_code == 200, res.text


def test_machines_empty(env):
    client, _, _ = env
    res = client.get("/api/v1/compute/machines")
    assert res.status_code == 200
    _check("machines-empty.json", res.json())


def test_machines_and_targets_and_workloads(env):
    client, _, _ = env
    paired = pair_machine(client, name="Desk PC")
    _heartbeat(client, paired)
    ids = {paired["connectorId"]: "AG01J0000000000000000FIXED", paired["poolId"]: "PL01J0000000000000000FIXED"}

    machines = client.get("/api/v1/compute/machines")
    assert machines.status_code == 200
    _check("machines-list.json", _stable(machines.json(), ids))

    targets = client.get("/api/v1/compute/targets", params={"kind": JobKind.TRACKING_RUN.value})
    assert targets.status_code == 200
    _check("compute-targets-tracking.json", _stable(targets.json(), ids))

    workloads = client.get("/api/v1/compute/workloads")
    assert workloads.status_code == 200
    _check("compute-workloads.json", workloads.json())


def test_a_waiting_run_on_a_machine(env):
    client, container, fakes = env
    paired = pair_machine(client, name="Desk PC")
    _heartbeat(client, paired)
    run_id = _start_machine_run(client, container, fakes, paired)
    ids = {paired["connectorId"]: "AG01J0000000000000000FIXED", paired["poolId"]: "PL01J0000000000000000FIXED"}

    run = client.get(f"/api/v1/jobs/1004/tracking-runs/{run_id}")
    assert run.status_code == 200
    _check("tracking-run-waiting-on-machine.json", _stable(run.json(), ids))

    runs = client.get("/api/v1/jobs/1004/runs")
    assert runs.status_code == 200
    _check("job-runs-waiting-on-machine.json", _stable(runs.json(), ids))
