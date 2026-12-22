"""The public compute routes are part of the contract whether or not this server has machines enabled."""

from __future__ import annotations

from fastapi.testclient import TestClient

from occiplab_api.main import app

_PUBLIC = (
    "/api/v1/compute/machines", "/api/v1/compute/machines/{machine_id}", "/api/v1/compute/targets",
    "/api/v1/compute/workloads", "/api/v1/compute/pairing-codes",
)


def test_the_openapi_contract_carries_the_public_compute_routes_with_machines_off():
    paths = app.openapi()["paths"]
    for path in _PUBLIC:
        assert path in paths, f"{path} is missing from the contract"
    assert not any(path.startswith("/connector/") for path in paths)  # the connector API is never public


def test_with_machines_off_targets_lists_only_the_cloud_and_machines_say_they_are_not_enabled(fake_container):
    with TestClient(app) as client:
        targets = client.get("/api/v1/compute/targets", params={"kind": "tracking.run"})
        assert targets.status_code == 200
        assert targets.json() == {"default": "cloud", "targets": [{"available": True, "type": "cloud"}]}
        assert client.get("/api/v1/compute/machines").status_code == 503
        assert client.get("/api/v1/compute/workloads").status_code == 200
        assert client.get("/api/v1/compute/targets", params={"kind": "no.such"}).status_code == 422
