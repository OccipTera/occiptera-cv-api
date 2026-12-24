"""The dataset-health check of a version: starting it, its state and report, its limits and its cleanup (#266)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from cvf_core.blob import keys
from cvf_core.domain.dataset_health import (
    HEALTH_DOCUMENT_MAX_BYTES,
    analyse_version,
    build_health_document,
    health_document_bytes,
)
from cvf_core.domain.state_machine import RunState
from cvf_core.queue.messages import JobKind
from occiplab_api.auth.service import USER_ID_BASE
from occiplab_api.tests.test_versions_api import (  # noqa: F401  (env is a fixture)
    JOB,
    _publish,
    _wait_ready,
    env,
)

UNREADABLE = "The health report could not be read. Check again."


def _runs(container, job_id=JOB, kind=JobKind.DATASET_HEALTH):
    return [r for r in asyncio.run(container.services["runs"].list_for_job(job_id)) if r.kind is kind]


def _newest(container):
    return max(_runs(container), key=lambda r: (r.queued_at, r.attempt_id))


@pytest.fixture()
def tunable(monkeypatch):
    """Set a tunable for one test: the environment wins over the defaults, and the cache is cleared both ways."""
    from cvf_core.settings import tunables

    def setter(name: str, value: str) -> None:
        monkeypatch.setenv(name, value)
        tunables.reset_tunables_cache()

    yield setter
    monkeypatch.undo()
    tunables.reset_tunables_cache()


def _ready(client, **body):
    return _wait_ready(client, _publish(client, **body).json()["versionId"])


def _url(version) -> str:
    return f"/api/v1/datasets/{version['datasetId']}/versions/{version['versionId']}/health"


def _document(container, tmp_path: Path, version_id: str, job_id: str = JOB) -> bytes:
    """A real document for the version published in the fake blob store, made with core."""
    blob, bucket = container.blob_client, container.settings.blob.dataset_version_container
    prefix = keys.version_prefix(job_id, version_id)
    for entry in blob.list_blobs(bucket, prefix):
        target = tmp_path / entry["name"][len(prefix):]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(blob.download_bytes(bucket, entry["name"]))
    return health_document_bytes(build_health_document(job_id, version_id, analyse_version(tmp_path)))


def _put(container, version_id: str, data: bytes, job_id: str = JOB) -> None:
    container.blob_client.upload_bytes(
        data, container.settings.blob.dataset_version_container, keys.version_health_key(job_id, version_id),
    )


def _finish(container, run, *, fail: str | None = None) -> None:
    runs = container.services["runs"]

    async def go():
        await runs.claim(run.job_id, run.attempt_id, "w1", 1)
        await runs.heartbeat(run.job_id, run.attempt_id, "w1")
        if fail is None:
            await runs.complete(run.job_id, run.attempt_id, "w1", {})
        else:
            await runs.fail(run.job_id, run.attempt_id, "w1", safe_message=fail, retryable=False)

    asyncio.run(go())


def _clear(container, version_id: str, job_id: str = JOB) -> None:
    container.blob_client.delete_prefix(
        container.settings.blob.dataset_version_container, keys.version_analysis_prefix(job_id, version_id),
    )


# -- publishing starts the check ----------------------------------------------------------------------------------------


def test_publishing_starts_one_health_run_with_ids_only(env):
    client, container = env
    version = _ready(client)

    (run,) = _runs(container)
    assert run.attempt_id.startswith(f"hc_{version['versionId'].removeprefix('dsv_')}_") and len(run.attempt_id) == 3 + 12 + 1 + 6
    request = asyncio.run(container.services["runs"].read_request(run))
    assert request == {
        "job_id": JOB, "version_id": version["versionId"], "tenant_id": str(USER_ID_BASE),
        "video_source": "job", "video_file": "clip.mp4", "video_etag": None,
    }
    assert client.get(_url(version)).json()["state"] == "queued"


def test_with_auto_start_off_publishing_starts_no_check(env, tunable):
    client, container = env
    tunable("HEALTH_AUTO_START", "false")
    version = _ready(client)
    assert _runs(container) == []
    assert client.get(_url(version)).json() == {
        "state": "none", "percent": 0.0, "error": None, "startedAt": None, "finishedAt": None, "report": None,
    }


def test_a_failed_start_leaves_the_version_ready(env, monkeypatch):
    client, container = env

    async def boom(*a, **k):
        raise RuntimeError("queue is down")

    monkeypatch.setattr(container.services["runs"], "start_run", boom)
    version = _ready(client)
    assert version["state"] == "ready"
    assert client.get(_url(version)).json()["state"] == "none"


# -- the routes: ownership ------------------------------------------------------------------------------------------------


def test_another_users_dataset_and_a_version_of_another_dataset_are_a_404(env):
    client, container = env
    first = _ready(client)
    other = _ready(client, target={"newDataset": "other"})
    stolen = asyncio.run(container.services["datasets"].create(USER_ID_BASE + 7, "theirs", []))
    foreign = f"/api/v1/datasets/{stolen['datasetId']}/versions/{first['versionId']}/health"
    wrong = f"/api/v1/datasets/{first['datasetId']}/versions/{other['versionId']}/health"
    missing = f"/api/v1/datasets/{first['datasetId']}/versions/dsv_000000000000/health"
    odd = f"/api/v1/datasets/{first['datasetId']}/versions/dsv_nothex/health"
    before = len(_runs(container))
    for url in (foreign, wrong, missing, odd):
        assert client.get(url).status_code == 404, url
        assert client.post(url).status_code == 404, url
    assert len(_runs(container)) == before
    # A foreign dataset and a missing dataset look the same.
    gone = client.get("/api/v1/datasets/dst_missing/versions/dsv_000000000000/health")
    assert gone.status_code == 404 and client.get(foreign).json()["detail"] == gone.json()["detail"]


# -- POST ----------------------------------------------------------------------------------------------------------------


def test_post_is_refused_while_a_check_runs_and_once_a_report_exists(env, tmp_path):
    client, container = env
    version = _ready(client)
    (auto,) = _runs(container)

    running = client.post(_url(version))
    assert running.status_code == 409 and "in progress" in running.json()["detail"]
    assert len(_runs(container)) == 1

    _finish(container, auto)
    _put(container, version["versionId"], _document(container, tmp_path, version["versionId"]))
    done = client.post(_url(version))
    assert done.status_code == 409 and done.json()["detail"] == "This version is already checked."
    assert len(_runs(container)) == 1


def test_a_failed_check_can_be_started_again_until_the_failure_limit(env):
    client, container = env
    version = _ready(client)
    url = _url(version)
    _finish(container, _newest(container), fail="Cannot open /mnt/work/job-pub/clip.mp4 (C:\\staging\\x)")
    failed = client.get(url).json()
    # The worker's text (it may hold a path) is logged, never sent.
    assert failed["state"] == "failed" and failed["error"] == "The health check could not be completed. Check again."
    assert "/mnt" not in json.dumps(failed) and "staging" not in json.dumps(failed) and failed["report"] is None

    for _ in (2, 3):
        started = client.post(url)
        assert started.status_code == 202 and started.json()["state"] == "queued"
        assert started.headers["cache-control"] == "no-store"
        _finish(container, _newest(container), fail="again")

    refused = client.post(url)
    assert refused.status_code == 409 and "could not be checked" in refused.json()["detail"]
    assert len(_runs(container)) == 3


def test_a_version_that_is_not_ready_is_a_409(env):
    client, container = env
    version = _ready(client)
    row = container.version_repo.get(JOB, version["versionId"])
    container.version_repo.upsert({**row, "state": "failed"})
    res = client.post(_url(version))
    assert res.status_code == 409 and res.json()["detail"] == "That version is not ready yet."


def test_a_check_past_the_users_active_limit_is_a_429(env, tunable):
    client, container = env
    tunable("HEALTH_AUTO_START", "false")
    version = _ready(client)
    runs = container.services["runs"]
    for job in ("job-b", "job-c"):  # two checks of the same user on other jobs fill the limit of two
        asyncio.run(runs.start_run(job, JobKind.DATASET_HEALTH, USER_ID_BASE, {"job_id": job}, attempt_id=f"hc_aaaaaaaaaaaa_{job[-1] * 6}"))

    refused = client.post(_url(version))
    assert refused.status_code == 429
    assert _runs(container) == []

    # Another user's checks do not count, and a limit of 0 means no limit.
    tunable("HEALTH_MAX_ACTIVE_PER_USER", "0")
    assert client.post(_url(version)).status_code == 202


def test_an_automatic_start_past_the_limit_is_skipped_not_raised(env, tunable):
    client, container = env
    tunable("HEALTH_MAX_ACTIVE_PER_USER", "1")
    runs = container.services["runs"]
    asyncio.run(runs.start_run("job-b", JobKind.DATASET_HEALTH, USER_ID_BASE, {"job_id": "job-b"}, attempt_id="hc_aaaaaaaaaaaa_bbbbbb"))
    version = _ready(client)
    assert version["state"] == "ready" and _runs(container) == []
    assert client.get(_url(version)).json()["state"] == "none"


# -- GET -----------------------------------------------------------------------------------------------------------------


def test_get_follows_the_run_and_returns_the_validated_report(env, tmp_path):
    client, container = env
    version = _ready(client)
    url = _url(version)
    (run,) = _runs(container)

    assert client.get(url).json()["state"] == "queued"
    runs = container.services["runs"]
    asyncio.run(runs.claim(JOB, run.attempt_id, "w1", 1))
    asyncio.run(runs.heartbeat(JOB, run.attempt_id, "w1", stage="extracting", progress=50.0))
    body = client.get(url)
    assert body.json()["state"] == "running" and 60 < body.json()["percent"] < 70 and body.json()["startedAt"]
    assert body.headers["cache-control"] == "no-store"

    _put(container, version["versionId"], _document(container, tmp_path, version["versionId"]))
    asyncio.run(runs.complete(JOB, run.attempt_id, "w1", {}))
    ready = client.get(url).json()
    assert ready["state"] == "ready" and ready["percent"] == 100.0 and ready["finishedAt"]
    report = ready["report"]
    assert report["schema"] == "dataset-health" and report["version"] == 1
    assert report["jobId"] == JOB and report["versionId"] == version["versionId"]
    assert report["summary"]["frames"] == 3


def test_a_document_without_a_run_row_is_still_a_report(env, tmp_path):
    client, container = env
    version = _ready(client)
    container.run_repo.delete_by_job(JOB)
    _put(container, version["versionId"], _document(container, tmp_path, version["versionId"]))
    body = client.get(_url(version)).json()
    assert body["state"] == "ready" and body["report"]["versionId"] == version["versionId"]


def test_an_oversized_document_is_never_downloaded_or_returned(env, monkeypatch):
    client, container = env
    version = _ready(client)
    _finish(container, _runs(container)[0])
    _put(container, version["versionId"], b" " * (HEALTH_DOCUMENT_MAX_BYTES + 1))

    def no_download(*a, **k):
        raise AssertionError("an oversized document must not be downloaded")

    monkeypatch.setattr(container.blob_client, "download_bytes", no_download)
    monkeypatch.setattr(container.blob_client, "download_range", no_download)
    body = client.get(_url(version)).json()
    assert body["state"] == "failed" and body["error"] == UNREADABLE and body["report"] is None


@pytest.mark.parametrize("bad", ["not json", "{}", '{"schema":"dataset-health","version":1}'])
def test_an_invalid_document_is_failed_with_a_generic_sentence(env, bad):
    client, container = env
    version = _ready(client)
    _finish(container, _runs(container)[0])
    _put(container, version["versionId"], bad.encode())
    body = client.get(_url(version)).json()
    assert body["state"] == "failed" and body["error"] == UNREADABLE and body["report"] is None
    # An unreadable report allows a new check.
    assert client.post(_url(version)).status_code == 202


def test_a_document_that_names_another_version_is_failed(env, tmp_path):
    client, container = env
    version = _ready(client)
    other = _ready(client)
    _finish(container, _runs(container)[0])
    data = _document(container, tmp_path, other["versionId"])
    _put(container, version["versionId"], data)
    body = client.get(_url(version)).json()
    assert body["state"] == "failed" and body["error"] == UNREADABLE and body["report"] is None


def test_a_completed_run_with_no_document_is_failed(env):
    client, container = env
    version = _ready(client)
    _finish(container, _runs(container)[0])
    assert client.get(_url(version)).json()["error"] == UNREADABLE


def test_the_report_is_read_with_a_bounded_range(env, tmp_path, monkeypatch):
    client, container = env
    version = _ready(client)
    _finish(container, _runs(container)[0])
    _put(container, version["versionId"], _document(container, tmp_path, version["versionId"]))
    calls = []
    real = container.blob_client.download_range

    def spy(bucket, key, offset, length):
        calls.append((offset, length))
        return real(bucket, key, offset, length)

    monkeypatch.setattr(container.blob_client, "download_range", spy)
    assert client.get(_url(version)).json()["state"] == "ready"
    assert calls == [(0, HEALTH_DOCUMENT_MAX_BYTES + 1)]


def test_a_storage_error_while_looking_for_the_report_refuses_a_new_check(env):
    client, container = env
    version = _ready(client)
    _finish(container, _runs(container)[0], fail="x")
    _put(container, version["versionId"], b"{}")

    def broken(*a, **k):
        raise OSError("storage down")

    original = container.blob_client.download_range
    container.blob_client.download_range = broken
    try:
        refused = client.post(_url(version))
    finally:
        container.blob_client.download_range = original
    assert refused.status_code == 409 and "storage" not in refused.json()["detail"].lower()
    assert len(_runs(container)) == 1


def test_a_body_with_a_field_is_refused_and_an_empty_one_is_fine(env):
    client, container = env
    version = _ready(client)
    _finish(container, _runs(container)[0], fail="x")
    assert client.post(_url(version), json={"force": True}).status_code == 422
    assert len(_runs(container)) == 1
    assert client.post(_url(version), json={}).status_code == 202


# -- idempotency ----------------------------------------------------------------------------------------------------------


def test_a_repeated_post_with_the_same_key_answers_with_the_state(env):
    client, container = env
    version = _ready(client)
    _finish(container, _runs(container)[0], fail="x")
    first = client.post(_url(version), headers={"Idempotency-Key": "k-health-1"})
    again = client.post(_url(version), headers={"Idempotency-Key": "k-health-1"})
    assert first.status_code == 202 and again.status_code == 202
    assert len(_runs(container)) == 2


# -- the kept copy of the video -------------------------------------------------------------------------------------------


def test_a_kept_version_sends_the_copy_and_its_etag(env):
    client, container = env
    version = _ready(client)
    _finish(container, _runs(container)[0], fail="x")
    row = container.version_repo.get(JOB, version["versionId"])
    container.version_repo.upsert({**row, "videoKey": f"{JOB}/source/clip.mp4", "videoEtag": "0xABC"})
    assert client.post(_url(version)).status_code == 202
    request = asyncio.run(container.services["runs"].read_request(_newest(container)))
    assert request["video_source"] == "kept" and request["video_file"] == "clip.mp4" and request["video_etag"] == "0xABC"
    assert set(request) == {"job_id", "version_id", "tenant_id", "video_source", "video_file", "video_etag"}


# -- deleting -------------------------------------------------------------------------------------------------------------


def test_deleting_a_version_removes_its_analysis_and_cancels_its_run(env, tmp_path):
    client, container = env
    version = _ready(client)
    vid = version["versionId"]
    (run,) = _runs(container)
    asyncio.run(container.services["runs"].claim(JOB, run.attempt_id, "w1", 1))
    _put(container, vid, b"{}")
    bucket = container.settings.blob.dataset_version_container

    res = client.delete(f"/api/v1/datasets/{version['datasetId']}/versions/{vid}")
    assert res.status_code == 204
    assert container.blob_client.list_blobs(bucket, keys.version_analysis_prefix(JOB, vid)) == []
    assert asyncio.run(container.services["runs"].get(JOB, run.attempt_id)).state is RunState.CANCELLING


def test_a_run_that_ends_after_its_version_was_deleted_leaves_no_analysis_blob(env):
    client, container = env
    version = _ready(client)
    vid = version["versionId"]
    (run,) = _runs(container)
    runs = container.services["runs"]
    asyncio.run(runs.claim(JOB, run.attempt_id, "w1", 1))
    assert client.delete(f"/api/v1/datasets/{version['datasetId']}/versions/{vid}").status_code == 204
    # The worker was between its last cancel check and its upload.
    _put(container, vid, b"{}")
    asyncio.run(runs.fail(JOB, run.attempt_id, "w1", safe_message="cancelled", retryable=False, cancelled=True))
    assert container.blob_client.list_blobs(
        container.settings.blob.dataset_version_container, keys.version_analysis_prefix(JOB, vid)) == []
