"""The images of a published version with its own labels: the index, the filters, the pictures and the limits (#830)."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest

from cvf_core.blob import keys
from cvf_core.domain.dataset_health import analyse_version, build_health_document, health_document_bytes
from occiplab_api.auth.service import USER_ID_BASE
from occiplab_api.services import version_images_service as vis
from occiplab_api.tests.test_versions_api import (  # noqa: F401  (env is a fixture)
    JOB,
    H,
    W,
    _publish,
    _wait_ready,
    env,
)


def _ready(client, container, *, etag: str | None = "etag-1", **body):
    """Publish a version of the job; the video row (and its ETag) is in place before, as it is for a real upload."""
    if etag is not None:
        container.video_repo.upsert({"PartitionKey": "videos", "RowKey": "clip.mp4", "blobEtag": etag})
    return _wait_ready(client, _publish(client, **body).json()["versionId"])


def _url(version, **params) -> str:
    query = "&".join(f"{k}={v}" for k, v in params.items())
    base = f"/api/v1/datasets/{version['datasetId']}/versions/{version['versionId']}/images"
    return f"{base}?{query}" if query else base


def _bucket(container) -> str:
    return container.settings.blob.dataset_version_container


def _preview(container, frame: int) -> None:
    container.blob_client.upload_bytes(b"jpeg", container.settings.blob.dataset_container, keys.dataset_key(JOB, f"previews/{frame:06d}.jpg"))


def _set_label(container, version, frame: int, text: str) -> None:
    container.blob_client.upload_bytes(text.encode(), _bucket(container), keys.version_key(JOB, version["versionId"], f"labels/{frame:06d}.txt"))


def _index_key(version) -> str:
    return vis.VersionImagesService.index_key(JOB, version["versionId"])


def test_the_labels_are_the_versions_own_files_in_source_pixels_after_the_job_was_edited(env):
    client, container = env
    version = _ready(client, container)
    # The job's working labels change after publishing; the version does not.
    container.blob_client.upload_bytes(
        b"1 0.5 0.5 0.1 0.1\n", container.settings.blob.dataset_container, keys.dataset_key(JOB, "labels/000000.txt"))
    res = client.get(_url(version))
    assert res.status_code == 200, res.text
    body = res.json()
    assert res.headers["cache-control"] == "no-store"
    assert body["total"] == 3 and [i["frame"] for i in body["items"]] == [0, 1, 2]
    assert body["frame"] == {"width": W, "height": H}
    first = body["items"][0]
    assert first["jobId"] == JOB and first["split"] in ("train", "val")
    (box,) = first["boxes"]
    assert box["classId"] == 0 and box["className"] == "car" and box["outline"] is None
    # 0.296875 / 0.333333 / 0.34375 / 0.333333 of 64 x 48 pixels
    assert box["box"] == pytest.approx([8.0, 8.0, 22.0, 16.0], abs=0.2)
    assert body["filters"]["classes"] == [{"classId": 0, "name": "car", "images": 3}]
    assert sum(body["filters"]["splits"].values()) == 3


def test_a_picture_is_a_signed_in_content_link_never_a_storage_address(env):
    client, container = env
    for frame in range(3):
        _preview(container, frame)
    version = _ready(client, container)
    body = client.get(_url(version)).json()
    assert body["pictures"] == {"available": True, "reason": None, "message": None}
    for item in body["items"]:
        assert item["previewUrl"].startswith(f"/api/v1/jobs/{JOB}/dataset/files/content?path=previews/{item['frame']:06d}.jpg&v=")
    text = json.dumps(body).lower()
    assert "blob.core" not in text and "sig=" not in text and "http" not in text and "127.0.0.1" not in text
    assert client.get(body["items"][0]["previewUrl"]).status_code == 200


def test_a_frame_without_a_preview_file_has_no_link_but_keeps_its_labels(env):
    client, container = env
    _preview(container, 1)
    body = client.get(_url(_ready(client, container))).json()
    assert [i["previewUrl"] is not None for i in body["items"]] == [False, True, False]
    assert all(i["boxes"] for i in body["items"])


def test_a_deleted_job_gives_the_labels_and_no_picture_with_the_reason(env):
    client, container = env
    for frame in range(3):
        _preview(container, frame)
    version = _ready(client, container)
    assert client.delete(f"/api/v1/jobs/{JOB}").status_code == 200  # the published data is kept
    res = client.get(_url(version))
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["total"] == 3 and all(i["boxes"] and i["previewUrl"] is None for i in body["items"])
    assert body["pictures"]["available"] is False and body["pictures"]["reason"] == "job_deleted"
    assert "deleted" in body["pictures"]["message"]


def test_a_replaced_video_gives_the_labels_and_no_picture(env):
    client, container = env
    for frame in range(3):
        _preview(container, frame)
    version = _ready(client, container)
    container.video_repo.upsert({"PartitionKey": "videos", "RowKey": "clip.mp4", "blobEtag": "etag-2"})
    body = client.get(_url(version)).json()
    assert body["pictures"]["reason"] == "video_replaced"
    assert all(i["previewUrl"] is None and i["boxes"] for i in body["items"])


def test_a_version_made_without_a_known_video_etag_links_no_picture(env):
    client, container = env
    _preview(container, 0)
    version = _ready(client, container, etag=None)
    body = client.get(_url(version)).json()
    assert body["pictures"]["reason"] == "unavailable" and all(i["previewUrl"] is None for i in body["items"])


def test_another_users_dataset_a_foreign_version_and_bad_ids_are_a_404(env):
    client, container = env
    first = _ready(client, container)
    other = _ready(client, container, target={"newDataset": "other"})
    stolen = asyncio.run(container.services["datasets"].create(USER_ID_BASE + 7, "theirs", []))
    urls = [
        f"/api/v1/datasets/{stolen['datasetId']}/versions/{first['versionId']}/images",
        f"/api/v1/datasets/{first['datasetId']}/versions/{other['versionId']}/images",
        f"/api/v1/datasets/{first['datasetId']}/versions/dsv_000000000000/images",
        f"/api/v1/datasets/{first['datasetId']}/versions/dsv_nothex/images",
        "/api/v1/datasets/dst_missing/versions/dsv_000000000000/images",
    ]
    for url in urls:
        assert client.get(url).status_code == 404, url
    assert not container.blob_client.exists(_bucket(container), _index_key(first))  # nothing was built for a refused call


def test_a_version_that_is_not_ready_is_a_409(env):
    client, container = env
    version = _ready(client, container)
    row = asyncio.run(container.services["versions"].get(JOB, version["versionId"]))
    from occiplab_api.storage import entities

    container.services["versions"]._repo.upsert(entities.version_to_entity(JOB, {**row, "state": "failed", "error": "x"}))
    assert client.get(_url(version)).status_code == 409


def test_filters_every_and_the_pages_of_a_cursor(env):
    client, container = env
    version = _ready(client, container)
    _set_label(container, version, 1, "0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n")
    container.blob_client.delete_prefix(_bucket(container), keys.version_analysis_prefix(JOB, version["versionId"]))

    everything = client.get(_url(version)).json()
    assert everything["filters"]["classes"] == [
        {"classId": 0, "name": "car", "images": 3}, {"classId": 1, "name": None, "images": 1}]
    assert [i["frame"] for i in client.get(_url(version, classId=1)).json()["items"]] == [1]
    assert client.get(_url(version, classId=7)).json() == {**client.get(_url(version, classId=7)).json(), "total": 0, "items": []}

    train = client.get(_url(version, split="train")).json()
    val = client.get(_url(version, split="val")).json()
    assert train["total"] == everything["filters"]["splits"]["train"] and val["total"] == everything["filters"]["splits"]["val"]
    assert {i["frame"] for i in train["items"]} | {i["frame"] for i in val["items"]} == {0, 1, 2}

    every = client.get(_url(version, every=2)).json()
    assert [i["frame"] for i in every["items"]] == [0, 2] and every["total"] == 2

    page1 = client.get(_url(version, limit=2)).json()
    assert [i["frame"] for i in page1["items"]] == [0, 1] and page1["total"] == 3 and page1["nextCursor"] == "2"
    page2 = client.get(_url(version, limit=2, cursor=page1["nextCursor"])).json()
    assert [i["frame"] for i in page2["items"]] == [2] and page2["nextCursor"] is None
    assert client.get(_url(version, limit=2, cursor=99)).json()["items"] == []


@pytest.mark.parametrize("params", [
    {"split": "test"}, {"classId": -1}, {"classId": 100001}, {"classId": "x"}, {"every": 0}, {"every": 1001}, {"limit": 0},
    {"limit": 201}, {"cursor": "abc"}, {"cursor": "-1"}, {"cursor": "1234567890"}, {"finding": ""}, {"finding": "x" * 101},
])
def test_bad_input_is_a_422(env, params):
    client, container = env
    assert client.get(_url(_ready(client, container), **params)).status_code == 422


def test_findings_come_from_the_health_report_and_without_one_it_says_so(env, tmp_path: Path):
    client, container = env
    version = _ready(client, container)
    vid = version["versionId"]
    unchecked = client.get(_url(version)).json()
    assert unchecked["filters"]["findings"]["checked"] is False and unchecked["filters"]["findings"]["items"] == []
    assert "not been checked" in unchecked["filters"]["findings"]["message"]
    assert client.get(_url(version, finding="Tiny box")).json()["items"] == []

    blob, bucket = container.blob_client, _bucket(container)
    prefix = keys.version_prefix(JOB, vid)
    for entry in blob.list_blobs(bucket, prefix):
        target = tmp_path / entry["name"][len(prefix):]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(blob.download_bytes(bucket, entry["name"]))
    document = build_health_document(JOB, vid, analyse_version(tmp_path))
    document["flagged"] = [
        {"frame": 1, "split": "both", "reasons": ["Tiny box", "No boxes"], "detail": "2 boxes under 8 px"},
        {"frame": 2, "split": "val", "reasons": ["Tiny box"], "detail": "1 box under 8 px"},
    ]
    blob.upload_bytes(health_document_bytes(document), bucket, keys.version_health_key(JOB, vid))

    body = client.get(_url(version)).json()
    assert body["filters"]["findings"]["checked"] is True
    assert body["filters"]["findings"]["items"] == [{"reason": "No boxes", "images": 1}, {"reason": "Tiny box", "images": 2}]
    by_frame = {i["frame"]: i["findings"] for i in body["items"]}
    assert by_frame[0] == [] and [f["reason"] for f in by_frame[1]] == ["Tiny box", "No boxes"]
    assert [i["frame"] for i in client.get(_url(version, finding="Tiny box")).json()["items"]] == [1, 2]
    side = next(i["split"] for i in body["items"] if i["frame"] == 1)
    assert [i["frame"] for i in client.get(_url(version, finding="No boxes", split=side)).json()["items"]] == [1]
    assert client.get(_url(version, finding="Unknown")).json()["total"] == 0


def test_unreadable_lines_are_skipped_and_counted_and_outlines_are_read(env):
    client, container = env
    version = _ready(client, container)
    _set_label(container, version, 0, "\n".join([
        "0 0.5 0.5 0.2 0.2",
        "0 nan 0.5 0.2 0.2", "0 inf 0.5 0.2 0.2", "0 0.5 0.5 -0.2 0.2", "0 0.5 0.5 0 0.2", "abc 0.5 0.5 0.2 0.2",
        "0 0.5 0.5", "-1 0.5 0.5 0.2 0.2", "0 9 9 9 9", "0 0.1 0.1 0.2 0.2 0.3",
        "2 0.25 0.25 0.75 0.25 0.5 0.75",
    ]))
    container.blob_client.delete_prefix(_bucket(container), keys.version_analysis_prefix(JOB, version["versionId"]))
    body = client.get(_url(version)).json()
    first = body["items"][0]
    assert [b["classId"] for b in first["boxes"]] == [0, 2]
    assert first["boxes"][1]["outline"] == [[16.0, 12.0], [48.0, 12.0], [32.0, 36.0]]
    assert first["boxes"][1]["box"] == [16.0, 12.0, 32.0, 24.0]
    assert body["skippedLines"] == 9 and body["skippedFiles"] == 0


def test_an_oversized_label_file_and_too_many_boxes_are_capped(env):
    client, container = env
    version = _ready(client, container)
    _set_label(container, version, 0, "0 0.5 0.5 0.2 0.2\n" * (vis.MAX_LABEL_BYTES // 16))
    _set_label(container, version, 1, "0 0.5 0.5 0.2 0.2\n" * (vis.MAX_BOXES_PER_FRAME + 5))
    container.blob_client.delete_prefix(_bucket(container), keys.version_analysis_prefix(JOB, version["versionId"]))
    body = client.get(_url(version, limit=5)).json()
    assert body["skippedFiles"] == 1 and body["items"][0]["boxes"] == []
    assert len(body["items"][1]["boxes"]) == vis.MAX_BOXES_PER_FRAME and body["skippedLines"] == 5


def test_a_broken_or_foreign_index_is_rebuilt_from_the_version(env):
    client, container = env
    version = _ready(client, container)
    assert client.get(_url(version)).status_code == 200
    blob, bucket, key = container.blob_client, _bucket(container), _index_key(version)
    for bad in (b"not json", json.dumps({"schema": "dataset-images", "version": 1, "jobId": "other", "versionId": version["versionId"], "frames": []}).encode()):
        blob.upload_bytes(bad, bucket, key)
        body = client.get(_url(version)).json()
        assert body["total"] == 3
    assert json.loads(blob.download_bytes(bucket, key))["jobId"] == JOB


def test_the_index_is_built_once_and_the_next_reads_read_one_blob(env, monkeypatch):
    client, container = env
    version = _ready(client, container)
    service = container.services["version_images"]
    builds = []
    original = service._build_sync
    monkeypatch.setattr(service, "_build_sync", lambda *a: builds.append(a) or original(*a))

    async def many():
        return await asyncio.gather(*[service.index(JOB, version["versionId"]) for _ in range(6)])

    docs = asyncio.run(many())
    assert len(builds) == 1 and all(d["frames"] == docs[0]["frames"] for d in docs)
    assert not service._locks  # nothing is kept per version once the build is over

    reads: list[str] = []
    blob = container.blob_client
    for name in ("download_bytes", "download_range"):
        real = getattr(blob, name)
        monkeypatch.setattr(blob, name, lambda c, k, *a, _real=real, **kw: (reads.append(k), _real(c, k, *a, **kw))[1])
    assert client.get(_url(version)).status_code == 200 and client.get(_url(version, split="val")).status_code == 200
    mine = [k for k in reads if k.endswith("images.json")]
    assert len(mine) == 2 and not any("/labels/" in k for k in reads)  # one index blob per request, no label file


def test_a_build_that_ends_after_the_version_was_deleted_leaves_no_blob(env, monkeypatch):
    client, container = env
    version = _ready(client, container)
    service = container.services["version_images"]

    async def gone(job_id, version_id):
        return None

    monkeypatch.setattr(container.services["versions"], "get", gone)
    with pytest.raises(vis.VersionGone):
        asyncio.run(service.index(JOB, version["versionId"]))
    assert not container.blob_client.exists(_bucket(container), _index_key(version))


def test_deleting_the_version_removes_its_index(env):
    client, container = env
    version = _ready(client, container)
    assert client.get(_url(version)).status_code == 200
    assert container.blob_client.exists(_bucket(container), _index_key(version))
    assert client.delete(f"/api/v1/datasets/{version['datasetId']}/versions/{version['versionId']}").status_code == 204
    assert not container.blob_client.exists(_bucket(container), _index_key(version))
    assert client.get(_url(version)).status_code == 404


def test_timing_of_the_first_and_the_next_reads_of_5000_frames(env, capsys):
    client, container = env
    version = _ready(client, container)
    vid, blob, bucket = version["versionId"], container.blob_client, _bucket(container)
    frames = list(range(5000))
    for frame in frames:
        _set_label(container, version, frame, "0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n")
    blob.upload_bytes(
        json.dumps({"seed": 1, "valShare": 0.2, "train": frames[: 4000], "val": frames[4000:]}).encode(),
        bucket, keys.version_key(JOB, vid, "split.json"))
    blob.delete_prefix(bucket, keys.version_analysis_prefix(JOB, vid))

    started = time.perf_counter()
    first = client.get(_url(version, limit=200))
    first_s = time.perf_counter() - started
    assert first.status_code == 200 and first.json()["total"] == 5000
    started = time.perf_counter()
    for _ in range(3):
        assert client.get(_url(version, limit=200, cursor=200)).status_code == 200
    next_s = (time.perf_counter() - started) / 3
    size = blob.get_size(bucket, _index_key(version))
    with capsys.disabled():
        print(f"\n[#830] 5000 frames (in-memory blob store): first read {first_s:.2f}s, next reads {next_s:.3f}s each, index {size} bytes")
    assert first_s < 60 and next_s < 5 and size < vis.MAX_INDEX_BYTES


# -- concurrent first reads (#830 follow-up) ------------------------------------------------------------------------------------


def _slow_build(service, monkeypatch, delay: float = 0.3):
    """Wrap the blocking build so the tests can see how many run at once and for which version."""
    import threading

    state = {"running": 0, "peak": 0, "calls": []}
    guard = threading.Lock()
    real = service._build_sync

    def slow(job_id, version_id):
        with guard:
            state["running"] += 1
            state["peak"] = max(state["peak"], state["running"])
            state["calls"].append(version_id)
        try:
            time.sleep(delay)
            return real(job_id, version_id)
        finally:
            with guard:
                state["running"] -= 1

    monkeypatch.setattr(service, "_build_sync", slow)
    return state


def test_requests_for_the_same_version_share_one_build_and_leave_no_lock(env, monkeypatch):
    client, container = env
    version = _ready(client, container)
    service = container.services["version_images"]
    container.blob_client.delete_prefix(_bucket(container), vis.keys.version_analysis_prefix(JOB, version["versionId"]))
    state = _slow_build(service, monkeypatch)

    async def go():
        return await asyncio.gather(*(service.index(JOB, version["versionId"]) for _ in range(8)))

    docs = asyncio.run(go())
    assert len(state["calls"]) == 1 and state["peak"] == 1
    assert all(len(d["frames"]) == 3 for d in docs)
    assert not service._locks


def test_a_request_arriving_as_the_build_ends_does_not_start_a_second_one(env, monkeypatch):
    client, container = env
    version = _ready(client, container)
    service = container.services["version_images"]
    container.blob_client.delete_prefix(_bucket(container), vis.keys.version_analysis_prefix(JOB, version["versionId"]))
    state = _slow_build(service, monkeypatch, delay=0.1)
    real_load = service._load_sync
    loads = {"n": 0}

    def load(job_id, version_id):
        loads["n"] += 1
        return real_load(job_id, version_id)

    monkeypatch.setattr(service, "_load_sync", load)

    async def go():
        first = asyncio.create_task(service.index(JOB, version["versionId"]))
        second = asyncio.create_task(service.index(JOB, version["versionId"]))  # waits on the lock
        await first
        third = asyncio.create_task(service.index(JOB, version["versionId"]))  # runs while the second is still waking up
        await asyncio.gather(second, third)

    asyncio.run(go())
    assert len(state["calls"]) == 1


def test_builds_of_different_versions_are_capped_and_the_excess_gets_a_retryable_answer(env, monkeypatch):
    client, container = env
    version = _ready(client, container)
    service = container.services["version_images"]
    state = _slow_build(service, monkeypatch, delay=0.5)
    monkeypatch.setattr(vis, "BUILD_WAIT_SECONDS", 0.1)
    slow = service._build_sync
    ids = [f"dsv_{n:012x}" for n in range(1, 6)]
    # Five versions whose indexes are missing; each build reads the published version's files.
    monkeypatch.setattr(service, "_load_sync", lambda j, v: None)
    monkeypatch.setattr(service, "_build_sync", lambda j, v: slow(j, version["versionId"]))

    async def versions_get(job_id, version_id):
        return {"versionId": version_id}

    monkeypatch.setattr(container.services["versions"], "get", versions_get)

    async def go():
        return await asyncio.gather(*(service.index(JOB, v) for v in ids), return_exceptions=True)

    results = asyncio.run(go())
    busy = [r for r in results if isinstance(r, vis.BuildBusy)]
    built = [r for r in results if isinstance(r, dict)]
    assert len(built) == vis.MAX_CONCURRENT_BUILDS and len(busy) == len(ids) - vis.MAX_CONCURRENT_BUILDS, results
    assert state["peak"] == vis.MAX_CONCURRENT_BUILDS
    assert not service._locks


def test_a_busy_build_answers_503_with_retry_after_and_a_later_read_works(env, monkeypatch):
    client, container = env
    version = _ready(client, container)
    service = container.services["version_images"]
    container.blob_client.delete_prefix(_bucket(container), vis.keys.version_analysis_prefix(JOB, version["versionId"]))

    async def busy(job_id, version_id):
        raise vis.BuildBusy()

    real = service.index
    monkeypatch.setattr(service, "index", busy)
    res = client.get(_url(version))
    assert res.status_code == 503 and res.headers["retry-after"] == str(vis.BUILD_RETRY_AFTER_SECONDS)
    monkeypatch.setattr(service, "index", real)
    assert client.get(_url(version)).status_code == 200
