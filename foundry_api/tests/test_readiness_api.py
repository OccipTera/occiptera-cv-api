"""classNames and readiness on the version routes: ready versions get them, others and the dataset list do not."""

from __future__ import annotations

import asyncio
import json

from cvf_core.blob import keys
from foundry_api.tests.test_readiness import NAMES  # noqa: F401
from foundry_api.tests.test_versions_api import (  # noqa: F401  (env is a fixture)
    JOB,
    _publish,
    _wait_ready,
    env,
)
from foundry_api.tests.test_web_contract_fixtures import _check


def _ready(client, **body):
    return _wait_ready(client, _publish(client, **body).json()["versionId"])


def _routes(version):
    ds, vid = version["datasetId"], version["versionId"]
    return {
        "dataset list": lambda c: c.get(f"/api/v1/datasets/{ds}/versions").json()["items"][0],
        "dataset one": lambda c: c.get(f"/api/v1/datasets/{ds}/versions/{vid}").json(),
        "job list": lambda c: c.get(f"/api/v1/jobs/{JOB}/versions").json()["items"][0],
        "job one": lambda c: c.get(f"/api/v1/jobs/{JOB}/versions/{vid}").json(),
    }


def test_every_version_route_gives_names_and_readiness_for_a_ready_version(env):
    client, _ = env
    version = _ready(client)
    for name, get in _routes(version).items():
        body = get(client)
        assert body["classNames"] == {"0": "car"}, name
        codes = [w["code"] for w in body["readiness"]]
        assert codes == ["few_frames", "single_class"], name
        one = next(w for w in body["readiness"] if w["code"] == "few_frames")
        assert set(one) == {"code", "severity", "reason", "nextStep", "classIds"} and one["severity"] == "warn"


def test_a_publishing_or_failed_version_has_neither_field_and_the_dataset_list_leaves_them_null(env):
    client, container = env
    version = _ready(client)
    row = container.version_repo.get(JOB, version["versionId"])
    assert row is not None
    from foundry_api.storage import entities

    failed = {**entities.version_from_entity(row), "versionId": "dsv_failed", "number": 2, "state": "failed", "error": "x"}
    container.version_repo.upsert(entities.version_to_entity(JOB, failed))
    items = client.get(f"/api/v1/jobs/{JOB}/versions").json()["items"]
    broken = next(i for i in items if i["versionId"] == "dsv_failed")
    assert broken["classNames"] is None and broken["readiness"] is None
    newest = client.get("/api/v1/datasets").json()["items"][0]["newestVersion"]
    assert newest["state"] == "ready" and newest["classNames"] is None and newest["readiness"] is None


def test_a_missing_or_malformed_manifest_means_unknown_names(env):
    client, container = env
    for blob in (None, b"not json", b"[1]", json.dumps({"classes": {"x": "a", "0": 5}}).encode()):
        version = _ready(client)
        key = keys.version_key(JOB, version["versionId"], "manifest.json")
        container_name = container.settings.blob.dataset_version_container
        if blob is None:
            container.blob_client.delete_prefix(container_name, key)
        else:
            container.blob_client.upload_bytes(blob, container_name, key)
        container.services["versions"]._class_names.clear()  # the build's own polling already cached the real names
        body = client.get(f"/api/v1/jobs/{JOB}/versions/{version['versionId']}").json()
        assert body["classNames"] is None
        assert "unnamed_class" not in [w["code"] for w in body["readiness"]]


def test_names_are_read_once_per_version(env):
    client, container = env
    version = _ready(client)
    blob = container.blob_client
    calls: list[str] = []
    original = blob.download_bytes

    def counting(container_name, key):
        calls.append(key)
        return original(container_name, key)

    blob.download_bytes = counting
    try:
        for _ in range(3):
            client.get(f"/api/v1/jobs/{JOB}/versions/{version['versionId']}")
            client.get(f"/api/v1/datasets/{version['datasetId']}/versions")
    finally:
        del blob.download_bytes
    assert len([k for k in calls if k.endswith("manifest.json")]) <= 1


def test_another_users_dataset_is_a_404(env):
    from foundry_api.auth.service import USER_ID_BASE

    client, container = env
    theirs = asyncio.run(container.services["datasets"].create(USER_ID_BASE + 7, "theirs", []))
    base = f"/api/v1/datasets/{theirs['datasetId']}"
    assert client.get(f"{base}/versions").status_code == 404
    assert client.get(f"{base}/versions/dsv_x").status_code == 404


def test_the_openapi_marks_both_fields_optional(env):
    client, _ = env
    schema = client.get("/openapi.json").json()["components"]["schemas"]["DatasetVersion"]
    assert "classNames" in schema["properties"] and "readiness" in schema["properties"]
    assert "classNames" not in schema["required"] and "readiness" not in schema["required"]


def test_ui_fixture_dataset_versions_readiness(env):
    client, _ = env
    version = _ready(client, name="Readiness")
    body = client.get(f"/api/v1/datasets/{version['datasetId']}/versions").json()
    for item in body["items"]:
        item.update(versionId="dsv_fixture", datasetId="dst_fixture", createdAt="2026-11-14T00:00:00+00:00", sizeBytes=None)
    _check("dataset-versions-readiness.json", body)
