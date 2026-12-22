"""The storage size of dataset versions: measured once per version, stored, and shown with datasets.

A version's ``sizeBytes`` is the sum of its files' sizes, measured when the build succeeds and stored on the row;
the dataset listing shows the newest ready version's size and fills a missing one in the background.
"""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from cvf_core.blob import keys
from occiplab_api.storage import entities
from occiplab_api.storage.repositories.version_repository import DatasetVersionRepository
from occiplab_api.tests.fakes.sdk_table import SdkTableFactory
from occiplab_api.tests.test_versions_api import (  # noqa: F401  (env is a fixture)
    JOB,
    _publish,
    _wait_ready,
    env,
)

VERSION_ID = "dsv_size"


def _version(size: int | None = None) -> dict:
    version = {
        "versionId": VERSION_ID, "jobId": JOB, "number": 1, "name": "v1", "notes": "",
        "createdAt": "2026-12-10T00:00:00+00:00", "createdBy": 1, "source": "draft",
        "state": "ready", "frameCount": 3, "classCounts": {"0": 3}, "split": {},
        "videoEtag": "", "draftFingerprint": "", "datasetId": "ds_size",
    }
    if size is not None:
        version["sizeBytes"] = size
    return version


# -- the row and the repository ------------------------------------------------


@pytest.mark.parametrize("size", [2**31, 20 * 1024**3])
def test_a_size_beyond_int32_is_stored_as_int64_and_read_back_as_a_plain_int(size):
    factory = SdkTableFactory()
    repo = DatasetVersionRepository(factory)
    version = _version(size)
    repo.upsert(entities.version_to_entity(JOB, version))
    assert factory.client.wire[VERSION_ID]["sizeBytes@odata.type"] == "Edm.Int64"
    assert type(version["sizeBytes"]) is int  # the caller's dict is not changed
    for row in [repo.get(JOB, VERSION_ID), *repo.list(JOB)]:
        assert type(row["sizeBytes"]) is int and row["sizeBytes"] == size


def test_a_version_without_a_size_writes_no_size_property_and_reads_as_none():
    factory = SdkTableFactory()
    repo = DatasetVersionRepository(factory)
    repo.upsert(entities.version_to_entity(JOB, _version()))
    assert "sizeBytes" not in factory.client.wire[VERSION_ID]
    assert "sizeBytes" not in repo.get(JOB, VERSION_ID)
    assert entities.version_from_entity(repo.get(JOB, VERSION_ID))["sizeBytes"] is None


def test_update_size_on_a_missing_row_returns_false_and_creates_nothing():
    factory = SdkTableFactory()
    repo = DatasetVersionRepository(factory)
    assert repo.update_size(JOB, VERSION_ID, 1234) is False
    assert repo.get(JOB, VERSION_ID) is None
    assert factory.client.wire == {}


def test_update_size_sets_the_size_and_keeps_the_other_columns():
    factory = SdkTableFactory()
    repo = DatasetVersionRepository(factory)
    repo.upsert(entities.version_to_entity(JOB, _version()))
    assert repo.update_size(JOB, VERSION_ID, 2**31) is True
    row = repo.get(JOB, VERSION_ID)
    assert type(row["sizeBytes"]) is int and row["sizeBytes"] == 2**31
    assert row["state"] == "ready" and row["name"] == "v1" and row["frameCount"] == 3
    assert factory.client.wire[VERSION_ID]["sizeBytes@odata.type"] == "Edm.Int64"


# -- the API ------------------------------------------------------------------


def _published_size(client, container) -> tuple[dict, int]:
    """Publish, wait for ready, and return the version and the sum of its files' sizes."""
    version = _wait_ready(client, _publish(client).json()["versionId"])
    expected = sum(
        blob["size"] for blob in container.blob_client.list_blobs(
            container.settings.blob.dataset_version_container, keys.version_prefix(JOB, version["versionId"])
        )
    )
    return version, expected


def test_a_published_version_reports_the_size_of_its_files_and_the_dataset_shows_it(env):
    client, container = env
    version, expected = _published_size(client, container)
    assert version["state"] == "ready" and expected > 0
    assert version["sizeBytes"] == expected
    items = client.get("/api/v1/datasets").json()["items"]
    assert items[0]["sizeBytes"] == expected
    assert items[0]["newestVersion"]["sizeBytes"] == expected


def test_a_size_listing_failure_leaves_the_version_ready_without_a_size(env, monkeypatch):
    client, container = env
    original = container.blob_client.list_blobs

    def flaky(name, prefix=""):
        if name == container.settings.blob.dataset_version_container:
            raise RuntimeError("the listing failed")
        return original(name, prefix)

    monkeypatch.setattr(container.blob_client, "list_blobs", flaky)
    version = _wait_ready(client, _publish(client).json()["versionId"])
    assert version["state"] == "ready"
    assert version["sizeBytes"] is None
    # The measurement failure did not touch the version's files.
    blobs = original(container.settings.blob.dataset_version_container, keys.version_prefix(JOB, version["versionId"]))
    assert blobs


def test_the_dataset_listing_fills_in_a_missing_size_in_the_background(env, monkeypatch):
    client, container = env
    original = container.blob_client.list_blobs

    def flaky(name, prefix=""):
        if name == container.settings.blob.dataset_version_container:
            raise RuntimeError("the listing failed")
        return original(name, prefix)

    monkeypatch.setattr(container.blob_client, "list_blobs", flaky)
    version = _wait_ready(client, _publish(client).json()["versionId"])
    assert version["state"] == "ready" and version["sizeBytes"] is None
    monkeypatch.setattr(container.blob_client, "list_blobs", original)

    first = client.get("/api/v1/datasets").json()["items"]
    assert first[0]["sizeBytes"] is None  # the listing answers null now and starts the measurement
    deadline = time.monotonic() + 10.0
    items = first
    while time.monotonic() < deadline:
        items = client.get("/api/v1/datasets").json()["items"]
        if items[0]["sizeBytes"] is not None:
            break
        time.sleep(0.05)
    else:
        raise AssertionError("the size never appeared")
    expected = sum(
        blob["size"] for blob in original(
            container.settings.blob.dataset_version_container, keys.version_prefix(JOB, version["versionId"])
        )
    )
    assert items[0]["sizeBytes"] == expected


def test_a_version_deleted_before_the_background_measurement_writes_is_not_recreated(env, monkeypatch):
    client, container = env
    service = container.services["versions"]
    version = _wait_ready(client, _publish(client).json()["versionId"])
    version_id = version["versionId"]
    started = threading.Event()
    release = threading.Event()

    def slow(job_id, vid):
        started.set()
        assert release.wait(10)
        return 42

    monkeypatch.setattr(service, "_measure_size", slow)

    async def drive():
        service.measure_size_later(JOB, version_id)
        deadline = time.monotonic() + 10.0
        while not started.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert started.is_set()
        await service.delete(JOB, version_id)
        release.set()
        while service._measuring and time.monotonic() < deadline:
            await asyncio.sleep(0.01)

    asyncio.run(drive())
    assert container.version_repo.get(JOB, version_id) is None


def test_measure_size_later_starts_only_one_measurement_while_one_is_running(env, monkeypatch):
    client, container = env
    service = container.services["versions"]
    version = _wait_ready(client, _publish(client).json()["versionId"])
    version_id = version["versionId"]
    started = threading.Event()
    release = threading.Event()
    calls: list[str] = []
    real = service._measure_size

    def slow(job_id, vid):
        calls.append(vid)
        started.set()
        assert release.wait(10)
        return real(job_id, vid)

    monkeypatch.setattr(service, "_measure_size", slow)

    async def drive():
        service.measure_size_later(JOB, version_id)
        service.measure_size_later(JOB, version_id)  # the first is still running: deduped
        deadline = time.monotonic() + 10.0
        while not started.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert started.is_set()
        release.set()
        while service._measuring and time.monotonic() < deadline:
            await asyncio.sleep(0.01)

    asyncio.run(drive())
    assert calls == [version_id]

def test_measurements_of_different_versions_run_one_at_a_time(env, monkeypatch):
    client, container = env
    service = container.services["versions"]
    lock = threading.Lock()
    state = {"running": 0, "max": 0}
    both_started = threading.Event()
    calls: list[str] = []

    def slow(job_id, vid):
        with lock:
            calls.append(vid)
            state["running"] += 1
            state["max"] = max(state["max"], state["running"])
            if len(calls) == 2:
                both_started.set()
        time.sleep(0.3)  # long enough for a second measurement to overlap when nothing serialises them
        with lock:
            state["running"] -= 1
        return None

    monkeypatch.setattr(service, "_measure_size", slow)

    async def drive():
        service.measure_size_later(JOB, "dsv_a")
        service.measure_size_later(JOB, "dsv_b")  # a different version: not deduped, must wait its turn
        deadline = time.monotonic() + 10.0
        while service._measuring and time.monotonic() < deadline:
            await asyncio.sleep(0.01)

    asyncio.run(drive())
    assert sorted(calls) == ["dsv_a", "dsv_b"]
    assert state["max"] == 1


def test_the_dataset_listing_answers_null_without_waiting_for_the_blob_listing(env, monkeypatch):
    client, container = env
    original = container.blob_client.list_blobs
    version_container = container.settings.blob.dataset_version_container

    def failing(name, prefix=""):
        if name == version_container:
            raise RuntimeError("the listing failed")
        return original(name, prefix)

    monkeypatch.setattr(container.blob_client, "list_blobs", failing)
    version = _wait_ready(client, _publish(client).json()["versionId"])
    assert version["state"] == "ready" and version["sizeBytes"] is None

    release = threading.Event()
    inline_calls: list[str] = []
    version_listings: list[str] = []

    def gated(name, prefix=""):
        if name != version_container or not prefix.startswith(keys.version_prefix(JOB, version["versionId"])):
            return original(name, prefix)
        version_listings.append(prefix)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            assert release.wait(10)  # a worker thread: held until the test lets it go
        else:
            inline_calls.append(prefix)  # on the event loop, i.e. inside the request: the bug
        return original(name, prefix)

    monkeypatch.setattr(container.blob_client, "list_blobs", gated)

    first = client.get("/api/v1/datasets").json()["items"]
    assert first[0]["sizeBytes"] is None
    assert inline_calls == []
    release.set()
    expected = sum(blob["size"] for blob in original(version_container, keys.version_prefix(JOB, version["versionId"])))
    deadline = time.monotonic() + 10.0
    items = first
    while time.monotonic() < deadline:
        items = client.get("/api/v1/datasets").json()["items"]
        if items[0]["sizeBytes"] is not None:
            break
        time.sleep(0.05)
    else:
        raise AssertionError("the size never appeared")
    assert items[0]["sizeBytes"] == expected
    assert version_listings and inline_calls == []
