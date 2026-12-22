"""The background publish queue: a user's builds run one at a time (or at the limit), the rest
wait as queued, the activity list keeps only the last five that ended, and a deleted or broken
build never blocks the next one."""

from __future__ import annotations

import asyncio
import time

import pytest

from cvf_core.settings import tunables
from occiplab_api.auth.service import USER_ID_BASE
from occiplab_api.services import version_service as vs
from occiplab_api.tests.test_versions_api import JOB, _hold_build, _publish, _wait_ready, env  # noqa: F401

USER = USER_ID_BASE
OTHER = USER_ID_BASE + 9


@pytest.fixture()
def publish_limit(request, monkeypatch):
    """Set PUBLISH_MAX_CONCURRENT_PER_USER for one test and leave the tunables cache clean afterwards.

    The cache is process-wide, so it is cleared after monkeypatch has restored the environment (a finalizer added
    here runs before monkeypatch's own undo), otherwise the override leaks into the next test."""
    def _set(limit: int) -> None:
        monkeypatch.setenv("PUBLISH_MAX_CONCURRENT_PER_USER", str(limit))
        tunables.reset_tunables_cache()
    request.addfinalizer(tunables.reset_tunables_cache)
    yield _set


def _publish_entries(service) -> list[dict]:
    return [e for e in service.publish_activity(USER) if not e["ended"]]


def test_two_publishes_run_at_once_when_the_limit_is_two(env, monkeypatch, publish_limit):
    """With the limit at 2 the user's second publish does not wait: both hold a build slot at once."""
    publish_limit(2)
    client, container = env
    service = container.services["versions"]
    releases = [_hold_build(monkeypatch, container) for _ in range(2)]
    try:
        first = _publish(client, name="first").json()
        second = _publish(client, name="second").json()
        assert first["state"] == "publishing" and second["state"] == "publishing"
        running = [e for e in _publish_entries(service) if e["state"] == "RUNNING"]
        assert {e["runId"] for e in running} == {first["versionId"], second["versionId"]}
    finally:
        for release in releases:
            release.set()
    _wait_ready(client, first["versionId"])
    _wait_ready(client, second["versionId"])


def test_no_publish_is_queued_when_the_limit_is_zero(env, monkeypatch, publish_limit):
    """0 means no limit: even a second publish asked while the first is building goes straight to publishing."""
    publish_limit(0)
    client, container = env
    service = container.services["versions"]
    releases = [_hold_build(monkeypatch, container) for _ in range(2)]
    try:
        first = _publish(client, name="first").json()
        second = _publish(client, name="second")
        assert second.status_code == 202 and second.json()["state"] == "publishing"
        assert [e["state"] for e in _publish_entries(service)] == ["RUNNING", "RUNNING"]
    finally:
        for release in releases:
            release.set()
    _wait_ready(client, first["versionId"])
    _wait_ready(client, second.json()["versionId"])


def test_finished_publishes_leave_the_activity_and_are_told_as_notifications(env):
    """A publish that ended is gone from the activity list (nothing finished is kept); the user is told instead."""
    client, container = env
    service = container.services["versions"]
    ids = []
    for i in range(3):
        body = _publish(client, name=f"v{i + 1}").json()
        _wait_ready(client, body["versionId"])
        ids.append(body["versionId"])
    # Nothing finished is kept in the activity: every ended publish has left the list.
    assert [e for e in service.publish_activity(USER) if e["ended"]] == []
    # But each one was told: one publish.completed notification per finished publish, newest first.
    body = client.get("/api/v1/me/notifications").json()
    told = [n for n in body["items"] if n["type"] == "publish.completed"]
    assert [n["source"]["versionId"] for n in told] == list(reversed(ids))
    # The versions themselves are untouched; only the activity list forgot them.
    assert [v["versionId"] for v in client.get(f"/api/v1/jobs/{JOB}/versions").json()["items"]] == list(reversed(ids))


def test_a_queued_version_deleted_before_its_turn_is_never_built_and_does_not_come_back(env, monkeypatch):
    client, container = env
    release = _hold_build(monkeypatch, container)
    try:
        first = _publish(client, name="first").json()
        second = _publish(client, name="second").json()
        assert second["state"] == "queued"
        assert client.delete(f"/api/v1/jobs/{JOB}/versions/{second['versionId']}").status_code == 204
    finally:
        release.set()
    _wait_ready(client, first["versionId"])
    # The deleted version is gone from the store and from the registry: nothing rebuilds it.
    assert client.get(f"/api/v1/jobs/{JOB}/versions/{second['versionId']}").status_code == 404
    assert second["versionId"] not in container.services["versions"]._publishes
    assert [v["number"] for v in client.get(f"/api/v1/jobs/{JOB}/versions").json()["items"]] == [1]


def test_a_failing_build_ends_failed_and_the_next_queued_publish_still_runs(env, monkeypatch):
    import threading

    client, container = env
    service = container.services["versions"]
    original = vs.build_version
    release = threading.Event()
    calls = []

    def build(blob, **kwargs):
        release.wait(timeout=10)
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("boom")  # only the first build fails; the queued one behind it must still run
        return original(blob, **kwargs)

    monkeypatch.setattr(vs, "build_version", build)
    try:
        first = _publish(client, name="first").json()
        second = _publish(client, name="second").json()
        assert first["state"] == "publishing" and second["state"] == "queued"
    finally:
        release.set()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if client.get(f"/api/v1/jobs/{JOB}/versions/{first['versionId']}").json()["state"] == "failed":
            break
        time.sleep(0.05)
    else:
        raise AssertionError("the failing build never ended failed")
    # The failure message, and the queued publish that follows it.
    failed = client.get(f"/api/v1/jobs/{JOB}/versions/{first['versionId']}").json()
    assert failed["error"] == "The version could not be built. Try publishing again."
    _wait_ready(client, second["versionId"])
    # Nothing finished is kept in the activity list; the user is told instead.
    assert [e for e in service.publish_activity(USER) if e["ended"]] == []
    told = {n["source"]["versionId"]: n["type"] for n in client.get("/api/v1/me/notifications").json()["items"]}
    assert told == {first["versionId"]: "publish.failed", second["versionId"]: "publish.completed"}
    failed_note = next(n for n in client.get("/api/v1/me/notifications").json()["items"] if n["type"] == "publish.failed")
    assert failed_note["body"] == "The version could not be built. Try publishing again."


def test_another_users_publishes_are_not_in_this_users_activity(env):
    from cvf_core.domain.models import TrackingJob, TrackingJobStatus
    from occiplab_api.storage import entities

    client, container = env
    other = TrackingJob(
        job_id="job-else", video_file="x.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00", user_id=OTHER,
    )
    container.job_repo.upsert(entities.job_to_entity(other))
    service = container.services["versions"]
    other_version = {
        "versionId": "dsv_else", "jobId": other.job_id, "number": 1, "name": "v1", "notes": "",
        "createdAt": "2026-11-21T00:00:00+00:00", "createdBy": OTHER, "source": "draft", "state": "publishing",
        "split": {"seed": 42, "valShare": 0.2}, "videoEtag": "", "draftFingerprint": "",
        "datasetId": "ds_else",
    }
    container.version_repo.upsert(entities.version_to_entity(other.job_id, other_version))
    service._register(OTHER, other_version, "else dataset")
    try:
        mine = _publish(client, name="mine").json()
        assert [e["runId"] for e in _publish_entries(service)] == [mine["versionId"]]
        # The other user's publish is visible to that user, not to this one.
        assert [e["runId"] for e in service.publish_activity(OTHER)] == ["dsv_else"]
    finally:
        service._publishes.pop("dsv_else", None)
    _wait_ready(client, mine["versionId"])


def test_a_ready_version_records_the_draft_fingerprint_it_was_built_from(env):
    from occiplab_api.storage import entities

    client, container = env
    service = container.services["versions"]
    version = _publish(client, name="fingerprinted").json()
    ready = _wait_ready(client, version["versionId"])
    assert ready["state"] == "ready"
    # The build stores the draft fingerprint when it starts (the row is first written with an empty one).
    row = entities.version_from_entity(container.version_repo.get(JOB, version["versionId"]))
    assert row["draftFingerprint"] == asyncio.run(service.fingerprint(JOB))


def test_one_worker_builds_the_same_files_as_the_default(env):
    """The build is storage-bound, not CPU-bound: fewer workers change the speed, not the output."""
    from cvf_core.blob import keys
    from cvf_core.domain.version_build import build_version

    client, container = env
    version = _publish(client, name="single worker").json()  # built with the default publish_copy_workers
    _wait_ready(client, version["versionId"])
    blob = container.blob_client
    dataset, versions = container.settings.blob.dataset_container, container.settings.blob.dataset_version_container
    prefix = keys.version_prefix(JOB, version["versionId"])
    default_files = {b["name"][len(prefix):]: blob.download_bytes(versions, b["name"]) for b in blob.list_blobs(versions, prefix)}
    assert default_files

    # The same draft, a fresh version id, the same split: one worker must write byte-identical files.
    manifest = build_version(
        blob, dataset_container=dataset, version_container=versions, job_id=JOB,
        version_id="dsv_single_worker", number=99, val_share=0.2, seed=42,
        video_file="clip.mp4", video_etag="", workers=1,
    )
    single_prefix = keys.version_prefix(JOB, "dsv_single_worker")
    single_files = {
        b["name"][len(single_prefix):]: blob.download_bytes(versions, b["name"])
        for b in blob.list_blobs(versions, single_prefix)
    }
    assert set(single_files) == set(default_files)
    for name in default_files:
        if name.endswith("manifest.json"):
            continue  # carries the version id and build time
        assert single_files[name] == default_files[name], name
    assert manifest["frameCount"] == 3 and manifest["classCounts"] == {"0": 3}
