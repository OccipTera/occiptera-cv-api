"""The public compute routes the web app uses (design 05 §1): my machines, the
targets a workload can run on, the workloads, a ``target`` on the start routes,
the generic retarget, and the placement/waiting fields on the run views.

The full app is wired with the compute service over in-memory fakes (machines
enabled), so the routes run end to end the way the web app calls them.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import os
from datetime import UTC, datetime, timedelta

# The compute router is mounted at import time of ``occiplab_api.main`` (off the
# import-time settings). We do NOT set ``COMPUTE_MACHINES_ENABLED`` here because
# that would globally mount the compute router and change the OpenAPI schema for
# every other test in the process (the docs test compares against the committed
# schema, which is generated from the default configuration). Instead, the
# ``env`` fixture mounts the compute and connector routers on the app directly.
os.environ.setdefault("RUN_TOKEN_SIGNING_KEY", "t" * 48)
os.environ.setdefault("API_PUBLIC_URL", "https://api.example.com")

import pytest
from fastapi.testclient import TestClient

from cvf_core.domain.models import ObjectTrack, TrackingJob, TrackingJobStatus, User
from cvf_core.testing.blob import FakeBlobClient
from occiplab_api.config import load_settings
from occiplab_api.dependencies import get_current_user
from occiplab_api.storage import entities
from occiplab_api.tests.fakes.compute_tables import (
    FakeComputePoolRepository,
    FakeConnectorRepository,
    FakePairingCodeRepository,
)
from occiplab_api.tests.fakes.tables import (
    FakeClassRepository,
    FakeCounterRepository,
    FakeJobRepository,
    FakeLocalWorkRepository,
    FakeObjectRepository,
    FakeReannotationRepository,
    FakeReviewRepository,
    FakeRunRepository,
    FakeStepsRepository,
    FakeTrainingRepository,
    FakeUserIdentitiesRepository,
    FakeUserRepository,
    FakeVideoRepository,
)
from occiplab_api.tests.inline_worker import KindFilterQueue
from occiplab_api.tests.test_connector_fixtures import pair_machine

SIGNING_KEY = "t" * 48
API_URL = "https://api.example.com"
USER = User(user_id=1000, display_name="Test", email="test@example.com")
OTHER = User(user_id=2000, display_name="Other", email="other@example.com")


def _make_settings():
    settings = load_settings()
    return dataclasses.replace(
        settings,
        compute_machines_enabled=True,
        run_token_signing_key=SIGNING_KEY,
        api_public_url=API_URL,
        connector_min_version="0.1.0",
    )


def _seed_trackable(container, job_id="1004"):
    job = TrackingJob(
        job_id=job_id, video_file="clip.mp4", output_dir="x", objects=[], status=TrackingJobStatus.QUEUED,
        draft=True, created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00",
        user_id=USER.user_id,
    )
    container.job_repo.upsert(entities.job_to_entity(job))
    container.object_repo.upsert(entities.object_to_entity(job_id, ObjectTrack.from_dict({
        "object_id": 1, "class_id": 0, "class_name": "car", "start_frame": 12,
        "initial_bbox": {"x1": 10, "y1": 20, "x2": 110, "y2": 90}, "reanchors": [],
    })))
    container.class_repo.upsert(entities.class_to_entity(job_id, {"id": "0", "name": "car", "color": "#ef4444"}))


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """The full app with the compute service wired over fakes (machines enabled).

    The compute and connector routers are mounted on the global ``app`` for the
    duration of the test and removed afterwards, so the OpenAPI schema seen by
    other test modules (the docs test compares against the committed schema,
    generated from the default configuration without machines) is unchanged.
    """
    # Mount the compute and connector routers (not mounted at import time
    # because COMPUTE_MACHINES_ENABLED is not set globally).
    from occiplab_api.api.connector.router import router as connector_router
    from occiplab_api.api.v1.compute import reset_code_rate_limit
    from occiplab_api.api.v1.compute import router as compute_router
    from occiplab_api.config.container import build_container
    from occiplab_api.main import app
    saved_routes = list(app.routes)
    app.include_router(connector_router)
    app.include_router(compute_router)

    reset_code_rate_limit()
    settings = _make_settings()
    fake_blob = FakeBlobClient(tmp_path / "blob")
    fake_blob.ensure_containers(["job-requests"])

    pool_repo = FakeComputePoolRepository()
    connector_repo = FakeConnectorRepository()
    pairing_repo = FakePairingCodeRepository()
    run_repo = FakeRunRepository()
    line_repo = FakeLocalWorkRepository()

    container = build_container(
        settings,
        blob_client=fake_blob,
        job_repo=FakeJobRepository(),
        reannotation_repo=FakeReannotationRepository(),
        review_repo=FakeReviewRepository(),
        training_repo=FakeTrainingRepository(),
        video_repo=FakeVideoRepository(),
        counter_repo=FakeCounterRepository(),
        object_repo=FakeObjectRepository(),
        class_repo=FakeClassRepository(),
        steps_repo=FakeStepsRepository(),
        user_repo=FakeUserRepository(),
        user_identity_repo=FakeUserIdentitiesRepository(),
        run_repo=run_repo,
        local_work_repo=line_repo,
        compute_pool_repo=pool_repo,
        connector_repo=connector_repo,
        pairing_code_repo=pairing_repo,
        job_queue=KindFilterQueue(),
    )
    container.provision_storage = False

    import occiplab_api.config.container as container_module
    import occiplab_api.main as main_module

    monkeypatch.setattr(container_module, "build_container", lambda s: container)
    monkeypatch.setattr(main_module, "build_container", lambda s: container)

    from occiplab_api.tests.inline_worker import InlineWorker

    worker = InlineWorker(container, fake_blob, monkeypatch)
    worker.start()
    try:
        with TestClient(app) as client:
            yield client, container, {
                "pool_repo": pool_repo, "connector_repo": connector_repo,
                "pairing_repo": pairing_repo, "run_repo": run_repo,
                "line_repo": line_repo, "blob": fake_blob,
            }
    finally:
        worker.stop()
        # Restore the original routes so the OpenAPI schema is unchanged for
        # other test modules (the docs test compares against the committed
        # schema, generated from the default configuration without machines).
        app.router.routes[:] = saved_routes


@contextlib.contextmanager
def _as_user(client, user):
    """Act as ``user`` for the enclosed calls (the default is the fixed local-dev user)."""
    from occiplab_api.main import app

    app.dependency_overrides[get_current_user] = lambda: user
    try:
        yield client
    finally:
        app.dependency_overrides.pop(get_current_user, None)


# -- my machines -----------------------------------------------------------------


def test_machines_list_is_empty_until_one_is_paired(env):
    client, _, _ = env
    res = client.get("/api/v1/compute/machines")
    assert res.status_code == 200
    assert res.json() == {"items": []}


def test_a_paired_machine_appears_online_with_its_gpus(env):
    client, _, fakes = env
    paired = pair_machine(client, name="Desk PC")
    # A heartbeat with capabilities makes it online and carries its GPUs.
    headers = {"Authorization": f"Connector {paired['credential']}"}
    client.post("/connector/v1/heartbeat", json={
        "connectorVersion": "0.1.0", "status": "idle",
        "capabilities": {"gpus": [{"uuid": "GPU-0", "name": "RTX 3090", "vramMb": 24576, "freeVramMb": 21000}]},
    }, headers=headers)
    res = client.get("/api/v1/compute/machines")
    assert res.status_code == 200
    items = res.json()["items"]
    assert len(items) == 1
    machine = items[0]
    assert machine["machineId"] == paired["connectorId"]
    assert machine["name"] == "Desk PC"
    assert machine["online"] is True
    assert machine["status"] == "idle"
    assert machine["gpus"] == [{"name": "RTX 3090", "vramMb": 24576, "freeVramMb": 21000, "disabled": False}]
    assert machine["currentRun"] is None


def test_a_machine_below_the_minimum_connector_reads_update_required(env):
    client, _, _ = env
    paired = pair_machine(client, name="Old box", version="0.0.9")
    headers = {"Authorization": f"Connector {paired['credential']}"}
    client.post("/connector/v1/heartbeat", json={"connectorVersion": "0.0.9", "status": "idle"}, headers=headers)
    machine = client.get("/api/v1/compute/machines").json()["items"][0]
    assert machine["status"] == "update_required"


def test_another_users_machine_is_not_found(env):
    client, _, _ = env
    paired = pair_machine(client)
    with _as_user(client, OTHER) as other:
        assert other.get("/api/v1/compute/machines").json() == {"items": []}
        assert other.delete(f"/api/v1/compute/machines/{paired['connectorId']}").status_code == 404
        assert other.patch(f"/api/v1/compute/machines/{paired['connectorId']}", json={"name": "X"}).status_code == 404
    # The owner's machine is untouched.
    assert client.get("/api/v1/compute/machines").json()["items"][0]["name"] == "Desk PC"


def test_removing_a_machine_revokes_it_and_hides_it(env):
    client, _, fakes = env
    paired = pair_machine(client)
    res = client.delete(f"/api/v1/compute/machines/{paired['connectorId']}")
    assert res.status_code == 204
    assert client.get("/api/v1/compute/machines").json() == {"items": []}
    row = fakes["connector_repo"].get(paired["poolId"], paired["connectorId"])
    assert row["status"] == "revoked" and row["revokedAt"]


def test_renaming_a_machine_and_setting_its_workloads(env):
    client, _, fakes = env
    paired = pair_machine(client)
    res = client.patch(
        f"/api/v1/compute/machines/{paired['connectorId']}",
        json={"name": "Workstation", "allowedKinds": ["tracking.run"]},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["name"] == "Workstation"
    row = fakes["connector_repo"].get(paired["poolId"], paired["connectorId"])
    import json as _json

    assert _json.loads(row["allowedKindsJson"]) == ["tracking.run"]


# -- targets ---------------------------------------------------------------------


def test_targets_for_a_kind_with_no_machines_is_cloud_only(env):
    client, _, _ = env
    res = client.get("/api/v1/compute/targets", params={"kind": "tracking.run"})
    assert res.status_code == 200
    assert res.json() == {"default": "cloud", "targets": [{"type": "cloud", "available": True}]}


def test_targets_list_an_available_machine(env):
    client, _, _ = env
    paired = pair_machine(client, name="Desk PC")
    headers = {"Authorization": f"Connector {paired['credential']}"}
    client.post("/connector/v1/heartbeat", json={
        "connectorVersion": "0.1.0", "status": "idle",
        "capabilities": {"gpus": [{"uuid": "GPU-0", "name": "RTX 3090", "vramMb": 24576, "freeVramMb": 21000}]},
    }, headers=headers)
    res = client.get("/api/v1/compute/targets", params={"kind": "tracking.run"})
    body = res.json()
    assert body["default"] == "cloud"
    machine = [t for t in body["targets"] if t["type"] == "machine"][0]
    assert machine["available"] is True and "reason" not in machine
    assert machine["machineId"] == paired["connectorId"] and machine["name"] == "Desk PC"


def test_targets_reason_is_offline_when_the_machine_has_not_checked_in(env):
    client, _, _ = env
    paired = pair_machine(client, name="Desk PC")
    # No heartbeat: lastSeenAt is the pairing time, which is within the window, so
    # push it back to make it offline.
    fakes = env[2]
    row = fakes["connector_repo"].get(paired["poolId"], paired["connectorId"])
    fakes["connector_repo"].update_if_match(
        {"PartitionKey": paired["poolId"], "RowKey": paired["connectorId"],
         "lastSeenAt": (datetime.now(UTC) - timedelta(hours=1)).isoformat()},
        row["etag"],
    )
    machine = [t for t in client.get("/api/v1/compute/targets", params={"kind": "tracking.run"}).json()["targets"]
               if t["type"] == "machine"][0]
    assert machine["available"] is False and machine["reason"] == "offline"


def test_targets_reason_is_paused_when_the_machine_is_paused(env):
    client, _, fakes = env
    paired = pair_machine(client, name="Desk PC")
    headers = {"Authorization": f"Connector {paired['credential']}"}
    client.post("/connector/v1/heartbeat", json={
        "connectorVersion": "0.1.0", "status": "idle",
        "capabilities": {"gpus": [{"uuid": "GPU-0", "name": "RTX 3090", "vramMb": 24576, "freeVramMb": 21000}]},
    }, headers=headers)
    row = fakes["connector_repo"].get(paired["poolId"], paired["connectorId"])
    fakes["connector_repo"].update_if_match(
        {"PartitionKey": paired["poolId"], "RowKey": paired["connectorId"], "status": "paused"}, row["etag"],
    )
    machine = [t for t in client.get("/api/v1/compute/targets", params={"kind": "tracking.run"}).json()["targets"]
               if t["type"] == "machine"][0]
    assert machine["available"] is False and machine["reason"] == "paused"


def test_targets_reason_is_not_enough_vram_when_the_free_vram_is_low(env):
    client, _, _ = env
    paired = pair_machine(client, name="Laptop")
    headers = {"Authorization": f"Connector {paired['credential']}"}
    # 4 GB free, but tracking needs 6 GB.
    client.post("/connector/v1/heartbeat", json={
        "connectorVersion": "0.1.0", "status": "idle",
        "capabilities": {"gpus": [{"uuid": "GPU-0", "name": "RTX 3050", "vramMb": 8192, "freeVramMb": 4096}]},
    }, headers=headers)
    machine = [t for t in client.get("/api/v1/compute/targets", params={"kind": "tracking.run"}).json()["targets"]
               if t["type"] == "machine"][0]
    assert machine["available"] is False and machine["reason"] == "not_enough_vram"


def test_targets_reason_is_update_required_when_the_connector_is_old(env):
    client, _, _ = env
    paired = pair_machine(client, name="Old box", version="0.0.9")
    headers = {"Authorization": f"Connector {paired['credential']}"}
    client.post("/connector/v1/heartbeat", json={
        "connectorVersion": "0.0.9", "status": "idle",
        "capabilities": {"gpus": [{"uuid": "GPU-0", "name": "RTX 3090", "vramMb": 24576, "freeVramMb": 21000}]},
    }, headers=headers)
    machine = [t for t in client.get("/api/v1/compute/targets", params={"kind": "tracking.run"}).json()["targets"]
               if t["type"] == "machine"][0]
    assert machine["available"] is False and machine["reason"] == "update_required"


def test_targets_reason_is_workload_not_allowed_when_the_kind_is_switched_off(env):
    client, _, fakes = env
    paired = pair_machine(client, name="Desk PC")
    headers = {"Authorization": f"Connector {paired['credential']}"}
    client.post("/connector/v1/heartbeat", json={
        "connectorVersion": "0.1.0", "status": "idle",
        "capabilities": {"gpus": [{"uuid": "GPU-0", "name": "RTX 3090", "vramMb": 24576, "freeVramMb": 21000}]},
    }, headers=headers)
    # The machine only allows tracking, not training.
    row = fakes["connector_repo"].get(paired["poolId"], paired["connectorId"])
    import json as _json

    fakes["connector_repo"].update_if_match(
        {"PartitionKey": paired["poolId"], "RowKey": paired["connectorId"],
         "allowedKindsJson": _json.dumps(["tracking.run"])},
        row["etag"],
    )
    machine = [t for t in client.get("/api/v1/compute/targets", params={"kind": "training.run"}).json()["targets"]
               if t["type"] == "machine"][0]
    assert machine["available"] is False and machine["reason"] == "workload_not_allowed"


def test_targets_default_is_the_saved_choice_for_the_kind(env):
    client, _, _ = env
    paired = pair_machine(client, name="Desk PC")
    headers = {"Authorization": f"Connector {paired['credential']}"}
    client.post("/connector/v1/heartbeat", json={
        "connectorVersion": "0.1.0", "status": "idle",
        "capabilities": {"gpus": [{"uuid": "GPU-0", "name": "RTX 3090", "vramMb": 24576, "freeVramMb": 21000}]},
    }, headers=headers)
    client.patch("/api/v1/me/preferences", json={"computeTargets": {"tracking.run": "machine"}})
    body = client.get("/api/v1/compute/targets", params={"kind": "tracking.run"}).json()
    assert body["default"] == "machine"
    # A kind with no saved choice still defaults to cloud.
    assert client.get("/api/v1/compute/targets", params={"kind": "training.run"}).json()["default"] == "cloud"


def test_targets_default_names_a_remembered_machine_while_it_exists(env):
    client, _, _ = env
    paired = pair_machine(client, name="Desk PC")
    saved = f"machine:{paired['connectorId']}"
    assert client.patch("/api/v1/me/preferences", json={"computeTargets": {"tracking.run": saved}}).status_code == 200
    body = client.get("/api/v1/compute/targets", params={"kind": "tracking.run"}).json()
    assert body["default"] == saved
    # An id that is not one of the user's machines reads as any machine.
    client.patch("/api/v1/me/preferences", json={"computeTargets": {"tracking.run": "machine:GONE"}})
    assert client.get("/api/v1/compute/targets", params={"kind": "tracking.run"}).json()["default"] == "machine"


def test_saving_one_kinds_choice_keeps_the_others(env):
    client, _, _ = env
    paired = pair_machine(client, name="Desk PC")
    saved = f"machine:{paired['connectorId']}"
    assert client.patch("/api/v1/me/preferences", json={"computeTargets": {"training.run": saved}}).status_code == 200
    assert client.patch("/api/v1/me/preferences", json={"computeTargets": {"tracking.run": "cloud"}}).status_code == 200
    assert client.get("/api/v1/me/preferences").json()["computeTargets"] == {"training.run": saved, "tracking.run": "cloud"}
    assert client.get("/api/v1/compute/targets", params={"kind": "training.run"}).json()["default"] == saved


def test_other_preferences_still_save_beside_the_compute_choices(env):
    client, _, _ = env
    assert client.patch("/api/v1/me/preferences", json={"computeTargets": {"training.run": "cloud"}}).status_code == 200
    assert client.patch("/api/v1/me/preferences", json={
        "theme": "dark", "classPalette": ["#112233"], "terminalDockCollapsed": True,
    }).status_code == 200
    assert client.patch("/api/v1/me/preferences", json={
        "trainingDefaults": {"epochs": 10, "batchSize": 8, "imageSize": 640},
    }).status_code == 200
    body = client.get("/api/v1/me/preferences").json()
    assert body["theme"] == "dark"
    assert body["classPalette"] == ["#112233"]
    assert body["terminalDockCollapsed"] is True
    assert body["trainingDefaults"] == {"epochs": 10, "batchSize": 8, "imageSize": 640}
    assert body["computeTargets"] == {"training.run": "cloud"}
    # A sent list replaces the saved one, it is not appended to.
    assert client.patch("/api/v1/me/preferences", json={"classPalette": ["#445566"]}).status_code == 200
    assert client.get("/api/v1/me/preferences").json()["classPalette"] == ["#445566"]


def test_targets_for_an_unknown_kind_is_422(env):
    client, _, _ = env
    assert client.get("/api/v1/compute/targets", params={"kind": "nope.run"}).status_code == 422


def test_targets_for_a_kind_that_never_runs_on_a_machine_is_cloud_only(env):
    client, _, _ = env
    body = client.get("/api/v1/compute/targets", params={"kind": "media.probe"}).json()
    assert body == {"default": "cloud", "targets": [{"type": "cloud", "available": True}]}


# -- workloads -------------------------------------------------------------------


def test_worklists_the_visible_offloadable_kinds_with_their_needs(env):
    client, _, _ = env
    res = client.get("/api/v1/compute/workloads")
    assert res.status_code == 200
    kinds = {w["kind"] for w in res.json()}
    assert kinds == {"tracking.run", "reanchor.run", "training.run", "model.export", "model.evaluate", "model.predict"}  # the canary is not visible
    tracking = next(w for w in res.json() if w["kind"] == "tracking.run")
    assert "GPU" in tracking["needs"] and "6" in tracking["needs"]


def test_the_export_is_worded_as_a_model_export_that_needs_no_gpu(env):
    client, _, _ = env
    export = next(w for w in client.get("/api/v1/compute/workloads").json() if w["kind"] == "model.export")
    assert export["name"] == "Model export"
    assert export["needs"] == "a Windows machine with the connector"
    assert "GPU" not in export["needs"]  # #574: it used to say "an NVIDIA GPU with 0 GB"


# -- a target on the start routes ------------------------------------------------
#
# These are blocked by a gap in files this task does not own: the start routes
# resolve a placement, but the application/service layers that call
# ``RunService.start_run`` do not forward it (``start_tracking_run`` in
# ``application/tracking_runs.py`` and ``start_tracking``/``start_reanchors`` in
# ``services/tracking_service.py`` take no ``placement``). They are marked
# xfail and listed under "Needs the lead".


_PLACEMENT_GAP = (
    "the start route resolves a placement but the application/service layers do not forward it to "
    "RunService.start_run: start_tracking_run (application/tracking_runs.py) and start_tracking/"
    "start_reanchors (services/tracking_service.py) take no placement parameter"
)


def test_starting_tracking_on_a_machine_places_it_there(env):
    client, container, fakes = env
    _seed_trackable(container)
    paired = pair_machine(client, name="Desk PC")
    res = client.post(
        "/api/v1/jobs/1004/tracking-runs",
        json={"modelId": "-1", "target": {"type": "machine", "machineId": paired["connectorId"]}},
    )
    assert res.status_code == 202, res.text
    body = res.json()
    assert body["placement"]["type"] == "machine"
    assert body["placement"]["machineId"] == paired["connectorId"]
    # A machine run waits in the pool's line, not the cloud queue.
    assert fakes["line_repo"].list_for_pool(paired["poolId"])


def test_starting_tracking_with_no_target_goes_to_the_cloud(env):
    client, container, fakes = env
    _seed_trackable(container)
    res = client.post("/api/v1/jobs/1004/tracking-runs", json={"modelId": "-1"})
    assert res.status_code == 202, res.text
    assert res.json().get("placement") is None


def test_starting_tracking_for_a_machine_that_is_not_yours_is_404(env):
    client, container, _ = env
    _seed_trackable(container)
    res = client.post(
        "/api/v1/jobs/1004/tracking-runs",
        json={"modelId": "-1", "target": {"type": "machine", "machineId": "AGX"}},
    )
    assert res.status_code == 404
    assert res.json()["code"] == "compute.machine_not_found"


def test_starting_tracking_for_a_machine_with_none_paired_is_409(env):
    client, container, _ = env
    _seed_trackable(container)
    res = client.post(
        "/api/v1/jobs/1004/tracking-runs", json={"modelId": "-1", "target": {"type": "machine"}},
    )
    assert res.status_code == 409
    assert res.json()["code"] == "compute.no_machines"


# -- the generic retarget --------------------------------------------------------


def _start_machine_run(client, container, fakes, paired):
    _seed_trackable(container)
    res = client.post(
        "/api/v1/jobs/1004/tracking-runs",
        json={"modelId": "-1", "target": {"type": "machine", "machineId": paired["connectorId"]}},
    )
    assert res.status_code == 202, res.text
    return res.json()["runId"]


def test_retarget_moves_a_waiting_machine_run_to_the_cloud(env):
    client, container, fakes = env
    paired = pair_machine(client, name="Desk PC")
    run_id = _start_machine_run(client, container, fakes, paired)
    res = client.post(f"/api/v1/jobs/1004/runs/{run_id}/retarget", json={"target": {"type": "cloud"}})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body.get("placement") is None  # now a cloud run
    # The line row is gone.
    assert fakes["line_repo"].list_for_pool(paired["poolId"]) == []


def test_retarget_is_409_when_a_connector_already_claimed_it(env):
    client, container, fakes = env
    paired = pair_machine(client, name="Desk PC")
    run_id = _start_machine_run(client, container, fakes, paired)
    runs = container.services["runs"]
    asyncio.run(runs.claim_for_connector(
        "1004", run_id, connector_id=paired["connectorId"], pool_id=paired["poolId"], machine_id=paired["connectorId"],
    ))
    res = client.post(f"/api/v1/jobs/1004/runs/{run_id}/retarget", json={"target": {"type": "cloud"}})
    assert res.status_code == 409
    assert res.json()["code"] == "compute.retarget_conflict"


def test_retarget_of_a_run_that_is_not_yours_is_404(env):
    client, container, fakes = env
    paired = pair_machine(client, name="Desk PC")
    run_id = _start_machine_run(client, container, fakes, paired)
    with _as_user(client, OTHER) as other:
        assert other.post(f"/api/v1/jobs/1004/runs/{run_id}/retarget", json={"target": {"type": "cloud"}}).status_code == 404


# -- placement and waiting on the run views --------------------------------------


def test_a_waiting_machine_run_carries_placement_and_waiting(env):
    client, container, fakes = env
    paired = pair_machine(client, name="Desk PC")
    run_id = _start_machine_run(client, container, fakes, paired)
    res = client.get(f"/api/v1/jobs/1004/tracking-runs/{run_id}")
    assert res.status_code == 200
    body = res.json()
    assert body["placement"]["type"] == "machine"
    assert body["placement"]["machineId"] == paired["connectorId"]
    assert body["placement"]["requested"] == paired["connectorId"]
    assert body["waiting"] is not None
    assert body["waiting"]["reason"] in ("queued", "machine_offline", "machine_busy", "machine_preparing")
    assert body["waiting"]["since"]


def test_a_cloud_run_has_no_placement_or_waiting(env):
    client, container, _ = env
    _seed_trackable(container)
    res = client.post("/api/v1/jobs/1004/tracking-runs", json={"modelId": "-1"})
    assert res.status_code == 202, res.text
    body = res.json()
    assert body.get("placement") is None
    assert body.get("waiting") is None


def test_a_pinned_run_view_shows_the_device(env):
    client, container, fakes = env
    paired = pair_machine(client, name="Desk PC")
    _beat_gpus(client, paired, [{"uuid": "GPU-0", "name": "RTX 3090", "vramMb": 24576, "freeVramMb": 21000}])
    res = _start_pinned(client, container, paired, "GPU-0")
    assert res.status_code == 202, res.text
    body = res.json()
    assert body["placement"]["deviceId"] == "GPU-0"
    assert body["placement"]["deviceName"] == "RTX 3090"


def test_an_unpinned_machine_run_view_has_no_device_fields(env):
    client, container, fakes = env
    paired = pair_machine(client, name="Desk PC")
    run_id = _start_machine_run(client, container, fakes, paired)
    body = client.get(f"/api/v1/jobs/1004/tracking-runs/{run_id}").json()
    assert body["placement"]["deviceId"] is None
    assert body["placement"]["deviceName"] is None


def test_a_pinned_queued_run_whose_device_is_gone_says_device_unavailable(env):
    client, container, fakes = env
    paired = pair_machine(client, name="Desk PC")
    _beat_gpus(client, paired, [{"uuid": "GPU-0", "name": "RTX 3090", "vramMb": 24576, "freeVramMb": 21000}])
    res = _start_pinned(client, container, paired, "GPU-0")
    assert res.status_code == 202, res.text
    run_id = res.json()["runId"]
    # The machine stops reporting the pinned GPU.
    _beat_gpus(client, paired, [{"uuid": "GPU-1", "name": "Other", "vramMb": 24576, "freeVramMb": 21000}])
    body = client.get(f"/api/v1/jobs/1004/tracking-runs/{run_id}").json()
    assert body["waiting"]["reason"] == "device_unavailable"


def test_a_pinned_queued_run_whose_device_is_disabled_says_device_unavailable(env):
    client, container, fakes = env
    paired = pair_machine(client, name="Desk PC")
    _beat_gpus(client, paired, [{"uuid": "GPU-0", "name": "RTX 3090", "vramMb": 24576, "freeVramMb": 21000}])
    res = _start_pinned(client, container, paired, "GPU-0")
    assert res.status_code == 202, res.text
    run_id = res.json()["runId"]
    # The pinned GPU is disabled afterwards.
    _beat_gpus(client, paired, [{"uuid": "GPU-0", "name": "RTX 3090", "vramMb": 24576, "freeVramMb": 21000, "disabled": True}])
    body = client.get(f"/api/v1/jobs/1004/tracking-runs/{run_id}").json()
    assert body["waiting"]["reason"] == "device_unavailable"


def test_a_pinned_run_on_an_offline_machine_still_says_machine_offline(env):
    client, container, fakes = env
    paired = pair_machine(client, name="Desk PC")
    _beat_gpus(client, paired, [{"uuid": "GPU-0", "name": "RTX 3090", "vramMb": 24576, "freeVramMb": 21000}])
    res = _start_pinned(client, container, paired, "GPU-0")
    assert res.status_code == 202, res.text
    run_id = res.json()["runId"]
    # The machine goes offline: the offline reason stays first, whatever the device says.
    row = fakes["connector_repo"].get(paired["poolId"], paired["connectorId"])
    fakes["connector_repo"].update_if_match(
        {"PartitionKey": paired["poolId"], "RowKey": paired["connectorId"],
         "lastSeenAt": (datetime.now(UTC) - timedelta(hours=1)).isoformat()},
        row["etag"],
    )
    body = client.get(f"/api/v1/jobs/1004/tracking-runs/{run_id}").json()
    assert body["waiting"]["reason"] == "machine_offline"


def test_a_healthy_pinned_queued_run_shows_the_old_waiting_reasons(env):
    client, container, fakes = env
    paired = pair_machine(client, name="Desk PC")
    _beat_gpus(client, paired, [{"uuid": "GPU-0", "name": "RTX 3090", "vramMb": 24576, "freeVramMb": 21000}])
    res = _start_pinned(client, container, paired, "GPU-0")
    assert res.status_code == 202, res.text
    run_id = res.json()["runId"]
    # The machine is online and idle and the pinned GPU is healthy: the reason is the old one.
    body = client.get(f"/api/v1/jobs/1004/tracking-runs/{run_id}").json()
    assert body["waiting"]["reason"] == "queued"


# -- the remembered choice -------------------------------------------------------


def test_compute_targets_preference_is_validated(env):
    client, _, _ = env
    # Valid: an offloadable kind with a cloud/machine value.
    assert client.patch("/api/v1/me/preferences", json={"computeTargets": {"tracking.run": "machine"}}).status_code == 200
    assert client.get("/api/v1/me/preferences").json()["computeTargets"] == {"tracking.run": "machine"}
    # Invalid: a kind that never runs on a machine.
    assert client.patch("/api/v1/me/preferences", json={"computeTargets": {"media.probe": "machine"}}).status_code == 422
    # Valid: one named machine.
    assert client.patch("/api/v1/me/preferences", json={"computeTargets": {"tracking.run": "machine:AG01"}}).status_code == 200
    # Invalid: a machine id that is empty.
    assert client.patch("/api/v1/me/preferences", json={"computeTargets": {"tracking.run": "machine:"}}).status_code == 422
    # Invalid: a value that is not cloud/machine.
    assert client.patch("/api/v1/me/preferences", json={"computeTargets": {"tracking.run": "gpu"}}).status_code == 422
    # Invalid: an unknown kind.
    assert client.patch("/api/v1/me/preferences", json={"computeTargets": {"nope.run": "cloud"}}).status_code == 422


def _beat_gpus(client, paired, gpus):
    client.post("/connector/v1/heartbeat", json={
        "connectorVersion": "0.1.0", "status": "idle", "capabilities": {"gpus": gpus},
    }, headers={"Authorization": f"Connector {paired['credential']}"})


def _target(client, kind="tracking.run"):
    return [t for t in client.get("/api/v1/compute/targets", params={"kind": kind}).json()["targets"] if t["type"] == "machine"][0]


def test_machines_report_a_disabled_gpu(env):
    client, _, _ = env
    paired = pair_machine(client)
    _beat_gpus(client, paired, [
        {"uuid": "GPU-0", "name": "A", "vramMb": 24576, "freeVramMb": 21000, "disabled": True},
        {"uuid": "GPU-1", "name": "B", "vramMb": 24576, "freeVramMb": 21000},
        {"uuid": "GPU-2", "name": "C", "vramMb": 24576, "freeVramMb": 21000, "disabled": "yes"},
    ])
    gpus = client.get("/api/v1/compute/machines").json()["items"][0]["gpus"]
    assert [g["disabled"] for g in gpus] == [True, False, False]


def test_targets_reason_is_gpus_disabled_when_every_gpu_is_off(env):
    client, _, _ = env
    paired = pair_machine(client)
    _beat_gpus(client, paired, [{"uuid": "GPU-0", "name": "A", "vramMb": 24576, "freeVramMb": 21000, "disabled": True}])
    machine = _target(client)
    assert machine["available"] is False and machine["reason"] == "gpus_disabled"


def test_a_disabled_gpu_that_would_fit_does_not_hide_not_enough_vram(env):
    client, _, _ = env
    paired = pair_machine(client)
    _beat_gpus(client, paired, [
        {"uuid": "GPU-0", "name": "Small", "vramMb": 8192, "freeVramMb": 4096},
        {"uuid": "GPU-1", "name": "Big", "vramMb": 24576, "freeVramMb": 21000, "disabled": True},
    ])
    machine = _target(client)
    assert machine["available"] is False and machine["reason"] == "not_enough_vram"


def test_a_machine_with_an_enabled_gpu_that_fits_is_available_beside_a_disabled_one(env):
    client, _, _ = env
    paired = pair_machine(client)
    _beat_gpus(client, paired, [
        {"uuid": "GPU-0", "name": "Off", "vramMb": 24576, "freeVramMb": 21000, "disabled": True},
        {"uuid": "GPU-1", "name": "On", "vramMb": 24576, "freeVramMb": 21000},
    ])
    assert _target(client)["available"] is True


# -- the device pin -----------------------------------------------------------------


def _start_pinned(client, container, paired, device_id):
    _seed_trackable(container)
    return client.post(
        "/api/v1/jobs/1004/tracking-runs",
        json={"modelId": "-1", "target": {"type": "machine", "machineId": paired["connectorId"], "deviceId": device_id}},
    )


def test_starting_tracking_with_a_device_pin_records_it_on_the_run(env):
    client, container, fakes = env
    paired = pair_machine(client, name="Desk PC")
    _beat_gpus(client, paired, [{"uuid": "GPU-0", "name": "RTX 3090", "vramMb": 24576, "freeVramMb": 21000}])
    res = _start_pinned(client, container, paired, "GPU-0")
    assert res.status_code == 202, res.text
    row = fakes["run_repo"].get("1004", res.json()["runId"])
    assert row["requestedDeviceId"] == "GPU-0"
    assert row["requestedMachineId"] == paired["connectorId"]


def test_starting_tracking_for_an_unknown_device_is_404(env):
    client, container, _ = env
    paired = pair_machine(client, name="Desk PC")
    _beat_gpus(client, paired, [{"uuid": "GPU-0", "name": "RTX 3090", "vramMb": 24576, "freeVramMb": 21000}])
    res = _start_pinned(client, container, paired, "GPU-X")
    assert res.status_code == 404
    assert res.json()["code"] == "compute.device_not_found"


def test_starting_tracking_for_another_users_device_is_404(env):
    client, container, _ = env
    _seed_trackable(container)
    paired = pair_machine(client, name="Desk PC")
    with _as_user(client, OTHER) as other:
        other_machine = pair_machine(other, name="Other box")
    _beat_gpus(client, paired, [{"uuid": "GPU-0", "name": "RTX 3090", "vramMb": 24576, "freeVramMb": 21000}])
    client.post("/connector/v1/heartbeat", json={
        "connectorVersion": "0.1.0", "status": "idle",
        "capabilities": {"gpus": [{"uuid": "GPU-X", "name": "RTX 3090", "vramMb": 24576, "freeVramMb": 21000}]},
    }, headers={"Authorization": f"Connector {other_machine['credential']}"})
    # The pin is looked up in the chosen machine's own GPUs only: the other user's device is not found.
    res = _start_pinned(client, container, paired, "GPU-X")
    assert res.status_code == 404
    assert res.json()["code"] == "compute.device_not_found"


def test_each_machine_target_lists_its_own_devices(env):
    client, container, _ = env
    _seed_trackable(container)
    first = pair_machine(client, name="Desk PC")
    second = pair_machine(client, name="Laptop")
    _beat_gpus(client, first, [
        {"uuid": "GPU-A0", "name": "A0", "vramMb": 24576, "freeVramMb": 21000},
        {"uuid": "GPU-A1", "name": "A1", "vramMb": 24576, "freeVramMb": 21000},
    ])
    _beat_gpus(client, second, [
        {"uuid": "GPU-B0", "name": "B0", "vramMb": 24576, "freeVramMb": 21000},
        {"uuid": "GPU-B1", "name": "B1", "vramMb": 24576, "freeVramMb": 21000},
    ])
    body = client.get("/api/v1/compute/targets", params={"kind": "tracking.run"}).json()
    by_id = {t["machineId"]: t for t in body["targets"] if t["type"] == "machine"}
    assert [d["deviceId"] for d in by_id[first["connectorId"]]["devices"]] == ["GPU-A0", "GPU-A1"]
    assert [d["deviceId"] for d in by_id[second["connectorId"]]["devices"]] == ["GPU-B0", "GPU-B1"]
    # A device of the first machine sent with the second machine's id is not found.
    res = client.post(
        "/api/v1/jobs/1004/tracking-runs",
        json={"modelId": "-1", "target": {"type": "machine", "machineId": second["connectorId"], "deviceId": "GPU-A0"}},
    )
    assert res.status_code == 404
    assert res.json()["code"] == "compute.device_not_found"


def test_starting_tracking_for_a_disabled_device_is_409(env):
    client, container, _ = env
    paired = pair_machine(client, name="Desk PC")
    _beat_gpus(client, paired, [{"uuid": "GPU-0", "name": "RTX 3090", "vramMb": 24576, "freeVramMb": 21000, "disabled": True}])
    res = _start_pinned(client, container, paired, "GPU-0")
    assert res.status_code == 409
    assert res.json()["code"] == "compute.device_disabled"


def test_starting_tracking_for_a_too_small_device_is_422(env):
    client, container, _ = env
    paired = pair_machine(client, name="Desk PC")
    # 4 GB of memory, but tracking needs 6 GB.
    _beat_gpus(client, paired, [{"uuid": "GPU-0", "name": "RTX 3050", "vramMb": 4096, "freeVramMb": 21000}])
    res = _start_pinned(client, container, paired, "GPU-0")
    assert res.status_code == 422
    assert res.json()["code"] == "compute.device_too_small"


def test_starting_tracking_for_a_busy_device_is_409(env):
    client, container, _ = env
    paired = pair_machine(client, name="Desk PC")
    # The GPU has the memory, but only 4 GB of it is free and tracking needs 6 GB.
    _beat_gpus(client, paired, [{"uuid": "GPU-0", "name": "RTX 3090", "vramMb": 24576, "freeVramMb": 4096}])
    res = _start_pinned(client, container, paired, "GPU-0")
    assert res.status_code == 409
    assert res.json()["code"] == "compute.device_busy"


def test_a_device_id_without_a_machine_id_or_with_the_cloud_is_422(env):
    client, container, _ = env
    _seed_trackable(container)
    assert client.post("/api/v1/jobs/1004/tracking-runs",
                       json={"modelId": "-1", "target": {"type": "machine", "deviceId": "GPU-0"}}).status_code == 422
    assert client.post("/api/v1/jobs/1004/tracking-runs",
                       json={"modelId": "-1", "target": {"type": "cloud", "deviceId": "GPU-0"}}).status_code == 422


def test_an_offline_machines_devices_carry_no_free_vram_and_a_pin_is_accepted(env):
    client, container, fakes = env
    _seed_trackable(container)
    paired = pair_machine(client, name="Desk PC")
    _beat_gpus(client, paired, [{"uuid": "GPU-0", "name": "RTX 3090", "vramMb": 24576, "freeVramMb": 4096}])
    row = fakes["connector_repo"].get(paired["poolId"], paired["connectorId"])
    fakes["connector_repo"].update_if_match(
        {"PartitionKey": paired["poolId"], "RowKey": paired["connectorId"],
         "lastSeenAt": (datetime.now(UTC) - timedelta(hours=1)).isoformat()},
        row["etag"],
    )
    machine = _target(client)
    assert machine["reason"] == "offline"
    devices = machine["devices"]
    assert len(devices) == 1
    assert devices[0]["deviceId"] == "GPU-0"
    # An offline machine's free memory is stale: it is not sent, and busy is not judged.
    assert "freeVramMb" not in devices[0]
    assert devices[0]["available"] is True and "reason" not in devices[0]
    # A pin on the offline machine's device is accepted: the run waits for it.
    res = _start_pinned(client, container, paired, "GPU-0")
    assert res.status_code == 202, res.text
    assert fakes["run_repo"].get("1004", res.json()["runId"])["requestedDeviceId"] == "GPU-0"


def test_a_saved_device_pin_that_is_gone_starts_on_the_machine_with_no_device(env):
    client, container, fakes = env
    _seed_trackable(container)
    paired = pair_machine(client, name="Desk PC")
    _beat_gpus(client, paired, [{"uuid": "GPU-0", "name": "RTX 3090", "vramMb": 24576, "freeVramMb": 21000}])
    saved = f"machine:{paired['connectorId']}:GPU-X"
    assert client.patch("/api/v1/me/preferences", json={"computeTargets": {"tracking.run": saved}}).status_code == 200
    res = client.post("/api/v1/jobs/1004/tracking-runs", json={"modelId": "-1"})
    assert res.status_code == 202, res.text
    row = fakes["run_repo"].get("1004", res.json()["runId"])
    assert row["requestedMachineId"] == paired["connectorId"]
    assert row["requestedDeviceId"] == ""


def test_a_saved_good_device_pin_is_used(env):
    client, container, fakes = env
    _seed_trackable(container)
    paired = pair_machine(client, name="Desk PC")
    _beat_gpus(client, paired, [{"uuid": "GPU-0", "name": "RTX 3090", "vramMb": 24576, "freeVramMb": 21000}])
    saved = f"machine:{paired['connectorId']}:GPU-0"
    assert client.patch("/api/v1/me/preferences", json={"computeTargets": {"tracking.run": saved}}).status_code == 200
    res = client.post("/api/v1/jobs/1004/tracking-runs", json={"modelId": "-1"})
    assert res.status_code == 202, res.text
    assert fakes["run_repo"].get("1004", res.json()["runId"])["requestedDeviceId"] == "GPU-0"


def test_compute_targets_preference_accepts_and_refuses_device_forms(env):
    client, _, _ = env
    paired = pair_machine(client)
    machine_id = paired["connectorId"]
    # Accepted: a device pin, and a device id that contains a colon.
    assert client.patch("/api/v1/me/preferences",
                       json={"computeTargets": {"tracking.run": f"machine:{machine_id}:GPU-0"}}).status_code == 200
    assert client.patch("/api/v1/me/preferences",
                       json={"computeTargets": {"tracking.run": f"machine:{machine_id}:GPU-0:extra"}}).status_code == 200
    # Refused: an empty machine id, an empty device, a device that does not match the pattern, a device over the limit.
    assert client.patch("/api/v1/me/preferences", json={"computeTargets": {"tracking.run": "machine:"}}).status_code == 422
    assert client.patch("/api/v1/me/preferences",
                       json={"computeTargets": {"tracking.run": f"machine:{machine_id}:"}}).status_code == 422
    assert client.patch("/api/v1/me/preferences",
                       json={"computeTargets": {"tracking.run": f"machine:{machine_id}:GPU 0"}}).status_code == 422
    assert client.patch("/api/v1/me/preferences",
                       json={"computeTargets": {"tracking.run": f"machine:{machine_id}:{'G' * 129}"}}).status_code == 422


def test_targets_default_device_id_is_the_saved_device_while_the_machine_reports_it(env):
    client, _, _ = env
    paired = pair_machine(client, name="Desk PC")
    _beat_gpus(client, paired, [
        {"uuid": "GPU-0", "name": "A", "vramMb": 24576, "freeVramMb": 21000},
        {"uuid": "GPU-1", "name": "B", "vramMb": 24576, "freeVramMb": 21000},
    ])
    # No saved choice: no default device.
    assert "defaultDeviceId" not in client.get("/api/v1/compute/targets", params={"kind": "tracking.run"}).json()
    # A saved device the machine reports: offered, and the default names the machine.
    saved = f"machine:{paired['connectorId']}:GPU-1"
    assert client.patch("/api/v1/me/preferences", json={"computeTargets": {"tracking.run": saved}}).status_code == 200
    body = client.get("/api/v1/compute/targets", params={"kind": "tracking.run"}).json()
    assert body["defaultDeviceId"] == "GPU-1"
    assert body["default"] == f"machine:{paired['connectorId']}"
    # A saved device the machine does not report: not offered.
    client.patch("/api/v1/me/preferences", json={"computeTargets": {"tracking.run": f"machine:{paired['connectorId']}:GPU-X"}})
    assert "defaultDeviceId" not in client.get("/api/v1/compute/targets", params={"kind": "tracking.run"}).json()


def test_retarget_clears_the_requested_device_id(env):
    client, container, fakes = env
    _seed_trackable(container)
    paired = pair_machine(client, name="Desk PC")
    _beat_gpus(client, paired, [{"uuid": "GPU-0", "name": "RTX 3090", "vramMb": 24576, "freeVramMb": 21000}])
    res = _start_pinned(client, container, paired, "GPU-0")
    assert res.status_code == 202, res.text
    run_id = res.json()["runId"]
    assert fakes["run_repo"].get("1004", run_id)["requestedDeviceId"] == "GPU-0"
    res = client.post(f"/api/v1/jobs/1004/runs/{run_id}/retarget", json={"target": {"type": "cloud"}})
    assert res.status_code == 200, res.text
    row = fakes["run_repo"].get("1004", run_id)
    assert row["requestedDeviceId"] == ""
    assert row["requestedMachineId"] == ""


def test_the_evaluation_is_worded_as_a_model_evaluation_that_needs_windows_and_a_gpu(env):
    client, _, _ = env
    evaluation = next(w for w in client.get("/api/v1/compute/workloads").json() if w["kind"] == "model.evaluate")
    assert evaluation["name"] == "Model evaluation"
    assert "Windows machine" in evaluation["needs"] and "NVIDIA GPU" in evaluation["needs"]
