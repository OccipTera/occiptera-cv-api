"""The bundle route and the code key: what a connector is given from the private bundle store."""

from __future__ import annotations

import base64
import hashlib
import json
import logging

import pytest
import yaml

from cvf_core.queue.messages import JobKind
from occiplab_api.compute import workloads
from occiplab_api.tests.test_connector_assignments import _auth, start_machine_run
from occiplab_api.tests.test_connector_fixtures import env, offer, pair_machine  # noqa: F401

ROLE, VERSION, PLATFORM = "tracking", "1.0.0", "win-x64"
LAYERS = [
    {"name": "base", "kind": "base", "sha256": "1" * 64, "sizeBytes": 3_000_000_000},
    {"name": "tracking", "kind": "role", "sha256": "2" * 64, "sizeBytes": 400_000_000},
    {"name": "code", "kind": "code", "sha256": "3" * 64, "sizeBytes": 20_000_000},
]
KEY_B64 = base64.b64encode(b"k" * 32).decode()


def _manifest() -> bytes:
    return json.dumps({"role": ROLE, "version": VERSION, "platform": PLATFORM, "layers": LAYERS}, sort_keys=True).encode()


@pytest.fixture()
def published(env, tmp_path, monkeypatch):
    """A bundle published for the tracking role: bundles.yaml, and its manifest, signature and key in the (fake) private container."""
    client, container, fakes = env
    manifest = _manifest()
    path = tmp_path / "bundles.yaml"
    path.write_text(yaml.safe_dump({"bundles": {ROLE: {
        "version": VERSION, "manifestSha256": hashlib.sha256(manifest).hexdigest(), "platforms": [PLATFORM],
    }}}), encoding="utf-8")
    monkeypatch.setattr(workloads, "BUNDLES_PATH", path)
    workloads._release_data.cache_clear()
    blob = fakes["blob"]
    blob.ensure_containers(["compute-bundles"])
    blob.upload_bytes(manifest, "compute-bundles", f"{ROLE}/{VERSION}/{PLATFORM}/manifest.json")
    blob.upload_bytes(b"signature-bytes", "compute-bundles", f"{ROLE}/{VERSION}/{PLATFORM}/manifest.sig")
    blob.upload_bytes(KEY_B64.encode(), "compute-bundles", f"{ROLE}/{VERSION}/code.key")
    yield client, container, fakes, manifest
    workloads._release_data.cache_clear()


def test_a_connector_gets_the_manifest_the_signature_and_a_link_per_layer(published):
    client, _, _, manifest = published
    paired = pair_machine(client)
    res = client.get(f"/connector/v1/bundles/{ROLE}", params={"platform": PLATFORM}, headers=_auth(paired["credential"]))
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["version"] == VERSION and body["manifestSha256"] == hashlib.sha256(manifest).hexdigest()
    assert body["manifest"]["url"].startswith("http") and body["signature"]["url"].startswith("http")
    assert [layer["sha256"] for layer in body["layers"]] == [layer["sha256"] for layer in LAYERS]
    assert all(layer["url"].startswith("http") for layer in body["layers"])
    assert body["expiresAt"]
    # The shared layers are stored once, by digest, and the key is nowhere in the answer.
    assert any(f"layers/{'1' * 64}" in layer["url"] for layer in body["layers"])
    assert KEY_B64 not in json.dumps(body)


def test_nothing_is_given_for_a_role_or_platform_with_no_published_bundle(published):
    client, _, _, _ = published
    credential = pair_machine(client)["credential"]
    assert client.get("/connector/v1/bundles/training", params={"platform": PLATFORM}, headers=_auth(credential)).status_code == 404
    assert client.get(f"/connector/v1/bundles/{ROLE}", params={"platform": "linux-x64"}, headers=_auth(credential)).status_code == 404
    assert client.get("/connector/v1/bundles/..%2Fevil", params={"platform": PLATFORM}, headers=_auth(credential)).status_code == 404
    assert client.get(f"/connector/v1/bundles/{ROLE}", headers=_auth(credential)).status_code == 422  # a platform is required


def test_without_a_credential_or_for_a_revoked_machine_there_are_no_links(published):
    client, container, fakes, _ = published
    paired = pair_machine(client)
    assert client.get(f"/connector/v1/bundles/{ROLE}", params={"platform": PLATFORM}).status_code == 401
    import asyncio

    asyncio.run(container.services["compute"].revoke(paired["poolId"], paired["connectorId"]))
    res = client.get(f"/connector/v1/bundles/{ROLE}", params={"platform": PLATFORM}, headers=_auth(paired["credential"]))
    assert res.status_code == 401


def test_a_stored_manifest_that_is_not_the_published_one_is_not_served(published):
    client, _, fakes, _ = published
    fakes["blob"].upload_bytes(b'{"layers": []}', "compute-bundles", f"{ROLE}/{VERSION}/{PLATFORM}/manifest.json")
    credential = pair_machine(client)["credential"]
    res = client.get(f"/connector/v1/bundles/{ROLE}", params={"platform": PLATFORM}, headers=_auth(credential))
    assert res.status_code == 503


def test_a_store_that_cannot_be_read_is_unavailable_not_a_crash(published):
    client, _, fakes, _ = published
    fakes["blob"].delete("compute-bundles", f"{ROLE}/{VERSION}/{PLATFORM}/manifest.json")
    credential = pair_machine(client)["credential"]
    res = client.get(f"/connector/v1/bundles/{ROLE}", params={"platform": PLATFORM}, headers=_auth(credential))
    assert res.status_code == 503


def test_the_assignment_carries_the_code_key_of_the_published_version(published):
    client, container, _, manifest = published
    paired = pair_machine(client)
    start_machine_run(container, JobKind.TRACKING_RUN, paired["poolId"])
    res = client.post("/connector/v1/assignments:next", json=offer(), headers=_auth(paired["credential"]))
    assert res.status_code == 200
    runtime = res.json()["runtime"]
    assert runtime["bundleKey"] == KEY_B64 and runtime["version"] == VERSION
    assert runtime["manifestSha256"] == hashlib.sha256(manifest).hexdigest()


def test_a_run_whose_bundle_key_cannot_be_read_is_not_handed_out(published):
    client, container, fakes, _ = published
    fakes["blob"].delete("compute-bundles", f"{ROLE}/{VERSION}/code.key")
    paired = pair_machine(client)
    run = start_machine_run(container, JobKind.TRACKING_RUN, paired["poolId"])
    res = client.post("/connector/v1/assignments:next", json=offer(), headers=_auth(paired["credential"]))
    assert res.status_code == 204  # nothing to hand out: the run stays in line instead of being given to a machine that cannot decrypt it
    import asyncio

    assert asyncio.run(container.services["runs"].get("1001", run.attempt_id)).state.value == "QUEUED"


def test_without_a_published_bundle_the_assignment_has_no_key(env):
    client, container, _ = env
    workloads._release_data.cache_clear()
    paired = pair_machine(client)
    start_machine_run(container, JobKind.TRACKING_RUN, paired["poolId"])
    res = client.post("/connector/v1/assignments:next", json=offer(), headers=_auth(paired["credential"]))
    assert res.status_code == 200
    assert res.json()["runtime"]["bundleKey"] == ""


def test_neither_the_key_nor_a_link_signature_appears_in_the_logs(published, caplog):
    caplog.set_level(logging.DEBUG)
    client, container, _, _ = published
    paired = pair_machine(client)
    client.get(f"/connector/v1/bundles/{ROLE}", params={"platform": PLATFORM}, headers=_auth(paired["credential"]))
    start_machine_run(container, JobKind.TRACKING_RUN, paired["poolId"])
    client.post("/connector/v1/assignments:next", json=offer(), headers=_auth(paired["credential"]))
    text = "\n".join(record.getMessage() for record in caplog.records)
    assert KEY_B64 not in text and "sig=" not in text
