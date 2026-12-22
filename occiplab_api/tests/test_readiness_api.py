"""classNames and readiness on the version routes: ready versions get them, others and the dataset list do not."""

from __future__ import annotations

import asyncio
import json

from cvf_core.blob import keys
from occiplab_api.tests.test_readiness import NAMES  # noqa: F401
from occiplab_api.tests.test_versions_api import (  # noqa: F401  (env is a fixture)
    JOB,
    _publish,
    _wait_ready,
    env,
)
from occiplab_api.tests.test_web_contract_fixtures import _check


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


def test_a_replayed_publish_returns_the_same_view_as_reading_the_version(env):
    client, _ = env
    headers = {"Idempotency-Key": "pub-key-0001-abcdefgh"}
    first = client.post(f"/api/v1/jobs/{JOB}/versions", json={}, headers=headers)
    assert first.status_code in (200, 201, 202)
    vid = first.json()["versionId"]
    if first.json()["state"] != "ready":
        assert "classNames" not in first.json() or first.json()["classNames"] is None
    _wait_ready(client, vid)
    replay = client.post(f"/api/v1/jobs/{JOB}/versions", json={}, headers=headers).json()
    read = client.get(f"/api/v1/jobs/{JOB}/versions/{vid}").json()
    assert replay["versionId"] == vid
    assert replay["classNames"] == {"0": "car"}
    assert [w["code"] for w in replay["readiness"]] == ["few_frames", "single_class"]
    assert replay["readiness"] == read["readiness"] and replay["classNames"] == read["classNames"]


def test_a_publishing_or_failed_version_has_neither_field_and_the_dataset_list_leaves_them_null(env):
    client, container = env
    version = _ready(client)
    row = container.version_repo.get(JOB, version["versionId"])
    assert row is not None
    from occiplab_api.storage import entities

    failed = {**entities.version_from_entity(row), "versionId": "dsv_failed", "number": 2, "state": "failed", "error": "x"}
    container.version_repo.upsert(entities.version_to_entity(JOB, failed))
    items = client.get(f"/api/v1/jobs/{JOB}/versions").json()["items"]
    broken = next(i for i in items if i["versionId"] == "dsv_failed")
    assert broken["classNames"] is None and broken["readiness"] is None
    newest = client.get("/api/v1/datasets").json()["items"][0]["newestVersion"]
    assert newest["state"] == "ready" and newest["classNames"] is None and newest["readiness"] is None


def test_a_missing_or_malformed_manifest_means_unknown_names(env):
    client, container = env
    for blob in (None, b"not json", b"[1]", b"[" * 100_000 + b"]" * 100_000,
                 json.dumps({"classes": {"x": "a", "0": 5}}).encode()):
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


def _count_reads(blob, fail_first: int = 0):
    calls: list[str] = []
    original = blob.download_bytes

    def counting(container_name, key):
        if key.endswith("manifest.json"):
            calls.append(key)
            if len(calls) <= fail_first:
                raise OSError("storage unavailable")
        return original(container_name, key)

    blob.download_bytes = counting
    return calls


def test_names_are_read_once_per_version(env):
    client, container = env
    version = _ready(client)
    container.services["versions"]._class_names.clear()
    blob = container.blob_client
    calls = _count_reads(blob)
    try:
        client.get(f"/api/v1/jobs/{JOB}/versions/{version['versionId']}")
        assert len(calls) == 1
        for _ in range(2):
            client.get(f"/api/v1/jobs/{JOB}/versions/{version['versionId']}")
            client.get(f"/api/v1/datasets/{version['datasetId']}/versions")
        assert len(calls) == 1
    finally:
        del blob.download_bytes


def test_a_failed_manifest_read_is_not_remembered(env):
    client, container = env
    version = _ready(client)
    container.services["versions"]._class_names.clear()
    blob = container.blob_client
    calls = _count_reads(blob, fail_first=1)
    try:
        url = f"/api/v1/jobs/{JOB}/versions/{version['versionId']}"
        assert client.get(url).json()["classNames"] is None
        assert client.get(url).json()["classNames"] == {"0": "car"}
        assert len(calls) == 2
        client.get(url)
        assert len(calls) == 2
    finally:
        del blob.download_bytes


def test_another_users_dataset_is_a_404(env):
    from occiplab_api.auth.service import USER_ID_BASE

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
