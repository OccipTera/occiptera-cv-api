"""Shared fixtures for the connector and compute tests.

Builds a small FastAPI app with the connector router (and the pairing-code
route) over in-memory fakes: machines enabled, a run token signing key, and a
public API URL. The long-poll hold and poll window are set to milliseconds so
the tests run fast.
"""

from __future__ import annotations

import dataclasses

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cvf_core.domain.models import User
from cvf_core.queue.job_queue import InMemoryJobQueue
from cvf_core.testing.blob import FakeBlobClient
from occiplab_api.api.connector.router import build_router
from occiplab_api.api.problem import install_problem_handlers
from occiplab_api.api.v1.compute import router as v1_compute_router
from occiplab_api.compute.signal import PoolSignal
from occiplab_api.config import load_settings
from occiplab_api.dependencies import get_current_user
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
    FakeVideoRepository,
)

SIGNING_KEY = "t" * 48
API_URL = "https://api.example.com"
USER = User(user_id=1000, display_name="Test", email="test@example.com")


def make_settings() -> object:
    settings = load_settings()
    return dataclasses.replace(
        settings,
        compute_machines_enabled=True,
        run_token_signing_key=SIGNING_KEY,
        api_public_url=API_URL,
        connector_min_version="0.1.0",
    )


def build_env(tmp_path):
    """The app, the container, and the fakes it is wired with."""
    from occiplab_api.config.container import build_container

    settings = make_settings()
    fake_blob = FakeBlobClient(tmp_path / "blob")
    fake_blob.ensure_containers(["job-requests"])

    pool_repo = FakeComputePoolRepository()
    connector_repo = FakeConnectorRepository()
    pairing_repo = FakePairingCodeRepository()
    run_repo = FakeRunRepository()
    line_repo = FakeLocalWorkRepository()
    queue = InMemoryJobQueue()
    signal = PoolSignal()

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
        run_repo=run_repo,
        local_work_repo=line_repo,
        compute_pool_repo=pool_repo,
        connector_repo=connector_repo,
        pairing_code_repo=pairing_repo,
        job_queue=queue,
    )
    container.provision_storage = False
    # build_container already wired the RunService (with the line) and the
    # compute service from the fakes; keep the signal reference for the tests.
    container.services["compute_signal"] = signal

    app = FastAPI()
    install_problem_handlers(app)
    app.include_router(build_router())
    app.include_router(v1_compute_router)
    app.state.container = container
    app.state.connector_hold_seconds = 0.05
    app.state.connector_poll_seconds = 0.2
    app.dependency_overrides[get_current_user] = lambda: USER
    return app, container, {
        "pool_repo": pool_repo,
        "connector_repo": connector_repo,
        "pairing_repo": pairing_repo,
        "run_repo": run_repo,
        "line_repo": line_repo,
        "signal": signal,
        "blob": fake_blob,
    }


@pytest.fixture()
def env(tmp_path):
    from occiplab_api.api.v1.compute import reset_code_rate_limit

    reset_code_rate_limit()
    app, container, fakes = build_env(tmp_path)
    with TestClient(app) as client:
        yield client, container, fakes


def pair_machine(client, user_id: int = 1000, name: str = "Desk PC", version: str = "0.1.0") -> dict:
    """Create a pairing code as the user and pair a machine with it. Returns the pair response."""
    code = client.post("/api/v1/compute/pairing-codes").json()["code"]
    res = client.post(
        "/connector/v1/pair",
        json={"code": code, "machine": {"name": name, "os": "windows", "osVersion": "10.0", "arch": "x64", "connectorVersion": version}},
    )
    assert res.status_code == 201, res.text
    return res.json()


def offer(gpu_uuid: str = "GPU-1", free_vram: int = 21000, kinds=None, roles=None) -> dict:
    return {
        "freeGpus": [{"uuid": gpu_uuid, "freeVramMb": free_vram}],
        "freeRamMb": 40000,
        "freeDiskGb": 410,
        "freeSlots": 1,
        "roles": roles or ["tracking", "training"],
        "kinds": kinds or ["tracking.run", "reanchor.run", "training.run", "compute.selftest"],
    }
