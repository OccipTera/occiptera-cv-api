"""The dataset list's health summary and sample pictures (#831): what the listing shows, what it reads and what it never starts."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest

from cvf_core.blob import keys
from cvf_core.domain.dataset_health import analyse_version, build_health_document, health_document_bytes
from occiplab_api.auth.service import USER_ID_BASE
from occiplab_api.tests.test_versions_api import (  # noqa: F401  (env is a fixture)
    JOB,
    _publish,
    _wait_ready,
    env,
)


def _ready(client, container, *, etag: str | None = "etag-1", **body):
    """Publish a version of the job; the video row (and its ETag) is in place before, as it is for a real upload."""
    if etag is not None:
        container.video_repo.upsert({"PartitionKey": "videos", "RowKey": "clip.mp4", "blobEtag": etag})
    return _wait_ready(client, _publish(client, **body).json()["versionId"])


def _bucket(container) -> str:
    return container.settings.blob.dataset_version_container


def _set_label(container, version, frame: int, text: str) -> None:
    container.blob_client.upload_bytes(text.encode(), _bucket(container), keys.version_key(JOB, version["versionId"], f"labels/{frame:06d}.txt"))


def _preview(container, frame: int) -> None:
    container.blob_client.upload_bytes(b"jpeg", container.settings.blob.dataset_container, keys.dataset_key(JOB, f"previews/{frame:06d}.jpg"))


def _runs(container, job_id: str = JOB):
    from cvf_core.queue.messages import JobKind

    return [r for r in asyncio.run(container.services["runs"].list_for_job(job_id)) if r.kind is JobKind.DATASET_HEALTH]


def _build_index(client, version) -> None:
    """Build the version's index the deterministic way: the images route builds it inline."""
    res = client.get(f"/api/v1/datasets/{version['datasetId']}/versions/{version['versionId']}/images")
    assert res.status_code == 200, res.text


def _document(container, tmp_path: Path, version_id: str) -> bytes:
    """A real health document for the version published in the fake blob store, made with core."""
    blob, bucket = container.blob_client, _bucket(container)
    prefix = keys.version_prefix(JOB, version_id)
    for entry in blob.list_blobs(bucket, prefix):
        target = tmp_path / entry["name"][len(prefix):]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(blob.download_bytes(bucket, entry["name"]))
    return health_document_bytes(build_health_document(JOB, version_id, analyse_version(tmp_path)))


def _put_health(container, version_id: str, document: dict) -> None:
    container.blob_client.upload_bytes(
        health_document_bytes(document), _bucket(container), keys.version_health_key(JOB, version_id),
    )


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


# -- the health summary --------------------------------------------------------------------------------


def test_the_listing_shows_the_saved_health_of_the_newest_ready_version(env, tmp_path):
    client, container = env
    version = _ready(client, container)
    document = json.loads(_document(container, tmp_path, version["versionId"]))
    document["headline"] = {"title": "Looks good", "text": "No leakage found.", "nextStep": "Publish it."}
    document["summary"]["warnings"] = 3
    _put_health(container, version["versionId"], document)

    item = client.get("/api/v1/datasets").json()["items"][0]
    assert item["health"] == {
        "state": "ready",
        "headline": {"title": "Looks good", "text": "No leakage found.", "nextStep": "Publish it."},
        "warnings": 3,
    }
    # The single-dataset routes carry no extras: they are for the listing only.
    one = client.get(f"/api/v1/datasets/{version['datasetId']}").json()
    assert one["health"] is None and one["samples"] is None
    renamed = client.patch(f"/api/v1/datasets/{version['datasetId']}", json={"name": "renamed"})
    assert renamed.status_code == 200 and renamed.json()["health"] is None and renamed.json()["samples"] is None


def test_health_is_absent_when_never_checked_and_the_listing_starts_nothing(env, tunable):
    client, container = env
    tunable("HEALTH_AUTO_START", "false")
    version = _ready(client, container)
    item = client.get("/api/v1/datasets").json()["items"][0]
    assert item["health"] is None
    assert _runs(container) == []  # the listing did not queue a check
    assert not container.blob_client.exists(_bucket(container), keys.version_health_key(JOB, version["versionId"]))


def test_a_dataset_with_neither_health_nor_index_still_lists(env, tunable):
    client, container = env
    tunable("HEALTH_AUTO_START", "false")
    version = _ready(client, container)
    res = client.get("/api/v1/datasets")
    assert res.status_code == 200, res.text
    item = res.json()["items"][0]
    assert item["health"] is None and item["samples"] is None


# -- the sample pictures --------------------------------------------------------------------------------


def test_samples_are_the_first_four_rows_of_the_index_in_the_images_route_shape(env):
    client, container = env
    version = _ready(client, container)
    vid = version["versionId"]
    blob, bucket = container.blob_client, _bucket(container)
    frames = list(range(6))
    for frame in frames:
        _set_label(container, version, frame, "0 0.5 0.5 0.2 0.2\n")
    blob.upload_bytes(
        json.dumps({"train": frames, "val": []}).encode(), bucket, keys.version_key(JOB, vid, "split.json"),
    )
    blob.delete_prefix(bucket, keys.version_analysis_prefix(JOB, vid))
    for frame in (0, 2):
        _preview(container, frame)
    _build_index(client, version)

    item = client.get("/api/v1/datasets").json()["items"][0]
    samples = item["samples"]
    assert [s["frame"] for s in samples] == [0, 1, 2, 3]  # the first four rows of the index
    for sample in samples:
        assert set(sample) == {"frame", "split", "boxes", "findings", "jobId", "previewUrl"}
        assert sample["findings"] == [] and sample["jobId"] == JOB and sample["split"] == "train"
        (box,) = sample["boxes"]
        assert box["classId"] == 0 and box["className"] == "car" and box["box"] == pytest.approx([25.6, 19.2, 12.8, 9.6], abs=0.2)
    assert [s["previewUrl"] is not None for s in samples] == [True, False, True, False]
    assert samples[0]["previewUrl"].startswith(f"/api/v1/jobs/{JOB}/dataset/files/content?path=previews/000000.jpg&v=")


def test_the_first_listing_has_no_samples_and_a_later_one_does(env):
    client, container = env
    version = _ready(client, container)
    assert client.get("/api/v1/datasets").json()["items"][0]["samples"] is None  # no index yet
    for _ in range(200):  # the background build runs on the app's loop; poll briefly for it
        samples = client.get("/api/v1/datasets").json()["items"][0]["samples"]
        if samples is not None:
            break
        time.sleep(0.05)
    assert samples is not None and [s["frame"] for s in samples] == [0, 1, 2]


def test_a_deleted_job_still_lists_the_labels_with_null_preview_urls(env):
    client, container = env
    version = _ready(client, container)
    for frame in range(3):
        _preview(container, frame)
    _build_index(client, version)
    assert client.get("/api/v1/datasets").json()["items"][0]["samples"] is not None  # the index is read
    assert client.delete(f"/api/v1/jobs/{JOB}").status_code == 200  # the published data is kept
    item = client.get("/api/v1/datasets").json()["items"][0]
    assert item["samples"] is not None and all(s["previewUrl"] is None for s in item["samples"])


# -- the read budget and the concurrency ----------------------------------------------------------------


def test_the_listing_reads_at_most_one_health_document_one_index_and_one_picture_call_per_dataset(env, monkeypatch):
    client, container = env
    for n in range(50):
        _ready(client, container, target={"newDataset": f"ds-{n}"})

    assert client.get("/api/v1/datasets").status_code == 200  # the first listing starts the background index builds
    for _ in range(600):  # wait for the builds to finish
        if all(item["samples"] is not None for item in client.get("/api/v1/datasets").json()["items"]):
            break
        time.sleep(0.05)
    else:
        pytest.fail("the background index builds did not finish")

    counts = {"health": 0, "index": 0, "pictures": 0}
    health_service, images_service = container.services["health"], container.services["version_images"]
    real_load_report, real_load_sync, real_picture_links = (
        health_service._load_report, images_service._load_head_sync, images_service.picture_links,
    )

    async def load_report(job_id, version_id):
        counts["health"] += 1
        return await real_load_report(job_id, version_id)

    def load_sync(job_id, version_id):
        counts["index"] += 1
        return real_load_sync(job_id, version_id)

    async def picture_links(user, version, frames):
        counts["pictures"] += 1
        return await real_picture_links(user, version, frames)

    monkeypatch.setattr(health_service, "_load_report", load_report)
    monkeypatch.setattr(images_service, "_load_head_sync", load_sync)
    monkeypatch.setattr(images_service, "picture_links", picture_links)

    res = client.get("/api/v1/datasets")
    assert res.status_code == 200
    items = res.json()["items"]
    assert len(items) == 50 and all(item["samples"] is not None for item in items)  # the reads happened, not skipped
    assert counts["health"] <= 50 and counts["index"] <= 50 and counts["pictures"] <= 50


def test_the_listing_builds_at_most_eight_views_at_a_time_and_keeps_the_order(env, monkeypatch):
    client, container = env
    from occiplab_api.api.v1 import published

    for n in range(24):
        _ready(client, container, target={"newDataset": f"ds-{n}"})

    state = {"running": 0, "peak": 0, "order": []}
    real = published._dataset_view

    async def slow(request, dataset, user, **kw):
        state["order"].append(dataset["datasetId"])
        state["running"] += 1
        state["peak"] = max(state["peak"], state["running"])
        try:
            await asyncio.sleep(0.05)
            return await real(request, dataset, user, **kw)
        finally:
            state["running"] -= 1

    monkeypatch.setattr(published, "_dataset_view", slow)
    items = client.get("/api/v1/datasets").json()["items"]
    assert len(items) == 24
    assert state["peak"] == 8  # the semaphore bounds the views built at once
    assert [d["datasetId"] for d in items] == state["order"]  # gather keeps the order of the datasets


def test_another_users_dataset_is_not_listed(env):
    client, container = env
    stolen = asyncio.run(container.services["datasets"].create(USER_ID_BASE + 7, "theirs", []))
    items = client.get("/api/v1/datasets").json()["items"]
    assert all(d["datasetId"] != stolen["datasetId"] for d in items)

# -- the cost of the background builds (#831) -----------------------------------------------------------


def test_a_failed_background_build_is_not_started_again_until_its_cooldown_ends(env, monkeypatch):
    client, container = env
    _ready(client, container)
    images = container.services["version_images"]
    starts = []

    async def failing(job_id, version_id):
        starts.append(version_id)
        from occiplab_api.services.version_images_service import ImagesUnavailable

        raise ImagesUnavailable("no")

    monkeypatch.setattr(images, "index", failing)
    for _ in range(3):
        assert client.get("/api/v1/datasets").json()["items"][0]["samples"] is None
        time.sleep(0.2)
    assert len(starts) == 1  # the later listings left the version alone

    for version_id in list(images._cooldown):
        images._cooldown[version_id] = 0.0  # the cooldown has ended
    client.get("/api/v1/datasets")
    for _ in range(100):
        if len(starts) == 2:
            break
        time.sleep(0.05)
    assert len(starts) == 2


def test_background_builds_are_capped_across_versions(env, monkeypatch):
    client, container = env
    images = container.services["version_images"]
    from occiplab_api.services import version_images_service as module

    started: list[str] = []

    async def never(job_id, version_id):
        started.append(version_id)
        await asyncio.sleep(30)

    monkeypatch.setattr(images, "_background_build", never)

    async def run():
        for n in range(module.MAX_PENDING_BACKGROUND + 5):
            images._build_background(JOB, f"v{n}")
        count = len(started)
        await asyncio.sleep(0)
        for task in list(images._background.values()):
            task.cancel()
        return count, len(images._background)

    _count, pending = asyncio.run(run())
    assert pending == module.MAX_PENDING_BACKGROUND


def test_the_listing_reads_only_the_small_head_never_the_whole_index(env, monkeypatch):
    client, container = env
    version = _ready(client, container)
    _build_index(client, version)
    images = container.services["version_images"]

    def no_whole_index(*_a, **_k):
        raise AssertionError("the listing read the whole index")

    monkeypatch.setattr(images, "_load_sync", no_whole_index)
    samples = client.get("/api/v1/datasets").json()["items"][0]["samples"]
    assert samples is not None and len(samples) <= 4
