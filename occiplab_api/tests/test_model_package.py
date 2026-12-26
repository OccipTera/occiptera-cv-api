"""The model package routes: what is served is built by the API; the stored package gives only a recorded checksum."""

import asyncio
import hashlib
import json
import time

import pytest
from fastapi.testclient import TestClient

from cvf_core.blob import keys
from cvf_core.blob.client import BlobModifiedError
from cvf_core.domain.licences import effective_licence, licence_files, licence_json
from cvf_core.domain.model_package import FileEntry, build_manifest
from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from occiplab_api.services.model_package import WeightsHasher
from occiplab_api.storage import entities

JOB = "1001"
RUN = "run-1"
MODEL = "yolo26n"
WEIGHTS = b"not really a model" * 1000


def _seed_job(c, job_id=JOB, user_id=None):
    from occiplab_api.auth.service import USER_ID_BASE

    job = TrackingJob(
        job_id=job_id, video_file="v.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00",
        user_id=user_id if user_id is not None else USER_ID_BASE,
    )
    c.job_repo.upsert(entities.job_to_entity(job))


def _listing(c):
    listed = c.blob_client.list_blobs(c.settings.blob.training_container, f"{RUN}/")
    return sorted((b["name"], b["size"]) for b in listed)


@pytest.fixture()
def env(fake_container, monkeypatch):
    from occiplab_api.main import app
    from occiplab_api.services.version_service import VersionService

    async def class_names(self, job_id, version_id):
        return {"1": "person", "0": "forklift"}

    monkeypatch.setattr(VersionService, "class_names", class_names)
    c = fake_container
    _seed_job(c)
    container = c.settings.blob.training_container
    c.blob_client.ensure_containers([container])
    c.blob_client.upload_bytes(WEIGHTS, container, keys.training_key(RUN, "models/best.pt"))
    training = c.services["training"]
    training._ensure_loaded_sync()
    training._runs[RUN] = {
        "runId": RUN, "status": "COMPLETED", "annotationJobId": JOB, "versionId": "dsv_2", "modelId": MODEL,
        "modelPath": f"blob://{container}/{keys.training_key(RUN, 'models/best.pt')}",
        "settings": {"family": "ultralytics.detect", "task": "detect", "parameters": {"imageSize": 640}},
        "finalMetrics": {"map50": 0.87, "precision": 0.9},
        "startedAt": "2026-11-14T00:00:00+00:00", "finishedAt": "2026-11-14T01:00:00+00:00",
    }
    with TestClient(app) as client:
        yield client, c


def _write_package(c, weights_sha, **changes):
    """Store a model.json the way the worker would, with the weights checksum it recorded."""
    files = [FileEntry("weights/best.pt", "models/best.pt", len(WEIGHTS), weights_sha, "weights")]
    doc = build_manifest(
        run_id=RUN, base_model=MODEL, family="ultralytics.detect", task="detect", weights_file="best.pt",
        weights_format="ultralytics-pt", class_names=["forklift", "person"], input_size=640, metrics={},
        job_id=JOB, version_id="dsv_2", files=files, created_at="2026-11-14T01:00:00+00:00",
    )
    doc.update(changes)
    _store(c, json.dumps(doc).encode())


def _store(c, raw: bytes):
    c.blob_client.upload_bytes(raw, c.settings.blob.training_container, keys.package_key(RUN, "model.json"))


SHA = hashlib.sha256(WEIGHTS).hexdigest()


def test_an_old_run_is_synthesised_and_nothing_is_written(env):
    client, c = env
    before = _listing(c)
    res = client.get(f"/api/v1/training-runs/{RUN}/package")
    assert res.status_code == 200 and res.headers["cache-control"] == "no-store"
    body = res.json()
    assert body["source"] == "synthesised"
    assert body["weights"]["checksum"] == "computed" and body["weights"]["sha256"] == SHA
    assert body["weights"]["recordedSha256"] is None and body["weights"]["size"] == len(WEIGHTS)
    assert body["weights"]["file"] == "weights/best.pt" and body["tier"] == "free"
    assert body["licence"] == licence_json(effective_licence(MODEL))
    assert body["manifest"]["classNames"] == ["forklift", "person"]
    assert body["manifest"]["metrics"] == {"precision": 0.9, "map50": 0.87}
    assert body["manifest"]["files"][0]["sha256"] == SHA
    assert "model.json" in [f["name"] for f in body["files"]]
    assert _listing(c) == before


def test_a_valid_package_is_verified_and_a_rewritten_weights_file_is_a_mismatch(env):
    client, c = env
    _write_package(c, SHA)
    body = client.get(f"/api/v1/training-runs/{RUN}/package").json()
    assert body["source"] == "package" and body["weights"]["checksum"] == "verified"
    c.blob_client.upload_bytes(WEIGHTS + b"x", c.settings.blob.training_container, keys.training_key(RUN, "models/best.pt"))
    body = client.get(f"/api/v1/training-runs/{RUN}/package").json()
    assert body["weights"]["checksum"] == "mismatch" and body["weights"]["recordedSha256"] == SHA
    assert body["weights"]["sha256"] == hashlib.sha256(WEIGHTS + b"x").hexdigest()
    assert body["weights"]["size"] == len(WEIGHTS) + 1


def _hostile():
    def doc(**changes):
        base = {"files": [{"path": "weights/best.pt", "blob": "models/best.pt", "role": "weights", "size": 1, "sha256": SHA}]}
        return base | changes

    return {
        "not json": b"{nope",
        "oversized": b" " * 70000,
        "another run": ("run", "run-2"),
        "foreign blob": ("blob", "../train-other/models/best.pt"),
        "absolute blob": ("blob", "/models/best.pt"),
        "backslash path": ("path", "weights\\best.pt"),
        "two weights": ("two", None),
    }


@pytest.mark.parametrize("case", list(_hostile()))
def test_a_hostile_model_json_counts_as_no_package(env, case):
    client, c = env
    _write_package(c, SHA)
    stored = json.loads(c.blob_client.download_bytes(c.settings.blob.training_container, keys.package_key(RUN, "model.json")))
    how = _hostile()[case]
    if isinstance(how, bytes):
        _store(c, how)
    else:
        kind, value = how
        entry = stored["files"][0]
        if kind == "run":
            stored["runId"] = value
        elif kind == "two":
            stored["files"].append(dict(entry, path="weights/other.pt"))
        else:
            entry[kind] = value
        _store(c, json.dumps(stored).encode())
    body = client.get(f"/api/v1/training-runs/{RUN}/package").json()
    assert body["source"] == "synthesised" and body["weights"]["recordedSha256"] is None
    assert body["weights"]["checksum"] == "computed" and body["weights"]["sha256"] == SHA
    link = client.get(f"/api/v1/training-runs/{RUN}/artifacts/model", params={"redirect": "false"}).json()["url"]
    assert link.split("?")[0].endswith(f"/{RUN}/models/best.pt")  # the fake link may carry the header query


def test_a_model_json_that_grows_is_never_read_past_its_limit(env, monkeypatch):
    client, c = env
    _write_package(c, SHA)
    asked = []
    original = type(c.blob_client).download_range

    def spy(self, container, key, offset, length):
        asked.append(length)
        return original(self, container, key, offset, length)

    monkeypatch.setattr(type(c.blob_client), "download_range", spy)
    assert client.get(f"/api/v1/training-runs/{RUN}/package").status_code == 200
    assert asked == [64 * 1024 + 1]


def test_tampered_licence_blobs_are_never_served(env):
    client, c = env
    container = c.settings.blob.training_container
    for key in ("models/licence/licence.json", "models/package/licence/licence.json"):
        c.blob_client.upload_bytes(b'{"evil": true}', container, keys.training_key(RUN, key))
    expected = licence_files(MODEL, RUN)
    res = client.get(f"/api/v1/training-runs/{RUN}/package/files/licence/licence.json")
    assert res.status_code == 200 and res.content == expected["licence.json"]
    assert b"evil" not in res.content


def test_served_files_carry_their_headers(env):
    client, _ = env
    text = next(n for n in licence_files(MODEL, RUN) if n.endswith(".txt"))
    for name, kind in (("model.json", "application/json"), ("licence/licence.json", "application/json"),
                       (f"licence/{text}", "text/plain; charset=utf-8")):
        res = client.get(f"/api/v1/training-runs/{RUN}/package/files/{name}")
        assert res.status_code == 200, name
        assert res.headers["content-type"] == kind
        assert res.headers["content-disposition"] == f'attachment; filename="{name.rpartition("/")[2]}"'
        assert res.headers["content-length"] == str(len(res.content))
        assert res.headers["x-content-type-options"] == "nosniff" and res.headers["cache-control"] == "no-store"
    manifest = json.loads(client.get(f"/api/v1/training-runs/{RUN}/package/files/model.json").content)
    assert manifest["runId"] == RUN and manifest["files"][0]["sha256"] == SHA


@pytest.mark.parametrize("name", [
    "../x", "licence/../../best.pt", "licence//x", "licence\\x", "%2e%2e%2f", "licence%2F..%2F..%2Fbest.pt", "%2F",
    "model.json%00", "model.json/", "model.json%0A", "licence.json", "MODEL.JSON", "Model.json", "model.json/x",
    "licence/", "licence", "licence/unknown.txt", "licence/LICENCE.json", "models/best.pt", "weights/best.pt",
])
def test_the_file_route_refuses_anything_but_the_enumerated_names(env, name):
    client, _ = env
    assert client.get(f"/api/v1/training-runs/{RUN}/package/files/{name}").status_code == 404


def test_an_empty_name_is_a_404(env):
    client, _ = env
    assert client.get(f"/api/v1/training-runs/{RUN}/package/files/").status_code == 404


def test_hostile_final_metrics_give_a_clean_answer(env):
    client, c = env
    nested = cur = {}
    for _ in range(5000):
        cur["a"] = {}
        cur = cur["a"]
    c.services["training"]._runs[RUN]["finalMetrics"] = (
        {f"junk{i}": i for i in range(5000)}
        | {"map50": float("nan"), "map5095": "0.5", "precision": nested, "recall": True, "trainBoxLoss": 2**60,
           "valBoxLoss": float("inf"), "trainClsLoss": 0.25}
    )
    res = client.get(f"/api/v1/training-runs/{RUN}/package")
    assert res.status_code == 200
    assert res.json()["manifest"]["metrics"] == {"trainClsLoss": 0.25}


def test_a_run_row_that_is_garbage_still_answers(env):
    client, c = env
    run = c.services["training"]._runs[RUN]
    run["settings"] = "nope"
    run["modelId"] = "not-in-the-catalogue"
    run["versionId"] = None
    run["finishedAt"] = "yesterday"
    body = client.get(f"/api/v1/training-runs/{RUN}/package").json()
    assert body["licence"] is None and body["weights"]["checksum"] == "computed"
    assert client.get(f"/api/v1/training-runs/{RUN}/package/files/licence/licence.json").status_code == 404


def test_other_users_missing_and_unfinished_runs_are_404(env):
    from occiplab_api.auth.service import USER_ID_BASE

    client, c = env
    _seed_job(c, "9999", USER_ID_BASE + 3)
    runs = c.services["training"]._runs
    runs["run-9"] = dict(runs[RUN], runId="run-9", annotationJobId="9999")
    for run_id in ("run-9", "missing"):
        assert client.get(f"/api/v1/training-runs/{run_id}/package").status_code == 404
        assert client.get(f"/api/v1/training-runs/{run_id}/package/files/model.json").status_code == 404
    runs[RUN]["status"] = "TRAINING"
    assert client.get(f"/api/v1/training-runs/{RUN}/package").status_code == 404
    runs[RUN]["status"] = "COMPLETED"
    runs[RUN]["modelPath"] = "blob://training/elsewhere/models/best.pt"
    assert client.get(f"/api/v1/training-runs/{RUN}/package").status_code == 404
    assert client.get(f"/api/v1/training-runs/{RUN}/package/files/model.json").status_code == 404


def test_the_weights_link_is_an_attachment_of_a_fixed_type(env):
    client, c = env
    res = client.get(f"/api/v1/training-runs/{RUN}/artifacts/model", params={"redirect": "false"})
    assert res.headers["cache-control"] == "no-store" and res.headers["x-content-type-options"] == "nosniff"
    key, disposition, content_type = c.blob_client.signed[-1]
    assert key == f"{RUN}/models/best.pt"
    assert disposition == f'attachment; filename="{MODEL}-{RUN}.pt"' and content_type == "application/octet-stream"


@pytest.mark.parametrize("model_id", ['bad"name', "a;b", "a\rb", "a\nb", ""])
def test_an_unsafe_catalogue_id_falls_back_to_a_plain_name(env, model_id):
    client, c = env
    c.services["training"]._runs[RUN]["modelId"] = model_id
    assert client.get(f"/api/v1/training-runs/{RUN}/artifacts/model", params={"redirect": "false"}).status_code == 200
    assert c.blob_client.signed[-1][1] == f'attachment; filename="model-{RUN}.pt"'


def test_a_storage_failure_while_hashing_is_unavailable_not_an_error(env, monkeypatch):
    client, c = env

    def boom(self, *a, **k):
        raise RuntimeError("storage said https://secret.example/x?sig=abc")

    monkeypatch.setattr(type(c.blob_client), "open_range_stream", boom)
    res = client.get(f"/api/v1/training-runs/{RUN}/package")
    assert res.status_code == 200 and res.json()["weights"]["checksum"] == "unavailable"
    assert res.json()["weights"]["sha256"] is None and res.json()["manifest"] is None
    assert "secret" not in res.text
    assert client.get(f"/api/v1/training-runs/{RUN}/package/files/model.json").status_code == 404


# -- the hasher's bounds, without the web layer ---------------------------------------------------------


class _Stub:
    """A blob client whose reads count and can be slow, over fixed bytes."""

    def __init__(self, data=b"x" * 10_000, delay=0.0, per_chunk=0.0):
        self.data, self.delay, self.per_chunk = data, delay, per_chunk
        self.opened = 0
        self.closed = 0
        self.chunks_read = 0
        self.etag = "e1"

    def open_range_stream(self, container, key, offset, length, *, chunk_size, etag=None):
        self.opened += 1
        if etag and etag != self.etag:
            raise BlobModifiedError("changed")
        time.sleep(self.delay)
        stub = self

        def pieces():
            try:
                for start in range(0, len(stub.data), chunk_size):
                    time.sleep(stub.per_chunk)
                    stub.chunks_read += 1
                    yield stub.data[start:start + chunk_size]
            finally:
                stub.closed += 1

        return _Stream(pieces())


class _Stream:
    def __init__(self, chunks):
        self.chunks = chunks

    def __iter__(self):
        return self.chunks


def _digest(h, stub, run="r1", key="r1/models/best.pt", user="u1", etag="e1", size=None):
    return h.digest(stub, "c", run, key, len(stub.data) if size is None else size, etag, user)


def test_ten_concurrent_requests_make_one_hash():
    async def go():
        h, stub = WeightsHasher(chunk_bytes=1000), _Stub(delay=0.2)
        results = await asyncio.gather(*[_digest(h, stub) for _ in range(10)])
        assert set(results) == {hashlib.sha256(stub.data).hexdigest()} and stub.opened == 1
        assert h._locks == {} and h._users == {}
        assert await _digest(h, stub) == results[0] and stub.opened == 1  # cached

    asyncio.run(go())


def test_two_slow_hashes_and_a_third_request_is_unavailable_in_time():
    async def go():
        h = WeightsHasher(slot_wait=0.3, deadline=5)
        slow = _Stub(delay=1.0)
        first = asyncio.ensure_future(_digest(h, slow, run="a", key="a/k", user="u1"))
        second = asyncio.ensure_future(_digest(h, slow, run="b", key="b/k", user="u2"))
        await asyncio.sleep(0.1)
        started = time.monotonic()
        assert await _digest(h, _Stub(), run="c", key="c/k", user="u3") is None
        assert time.monotonic() - started < 0.8
        assert await first and await second
        assert h._locks == {} and h._users == {}

    asyncio.run(go())


def test_a_second_user_is_not_starved_by_a_first_users_two_runs():
    async def go():
        h = WeightsHasher(slot_wait=0.3, deadline=5)
        slow = _Stub(delay=0.8)
        first = asyncio.ensure_future(_digest(h, slow, run="a", key="a/k", user="u1"))
        also = asyncio.ensure_future(_digest(h, slow, run="b", key="b/k", user="u1"))  # waits for u1's one place
        await asyncio.sleep(0.1)
        quick = await _digest(h, _Stub(), run="c", key="c/k", user="u2")
        assert quick is not None
        assert await also is None  # its wait for a place ran out
        assert await first

    asyncio.run(go())


def test_a_hash_past_its_deadline_stops_reading_frees_its_slot_and_is_cached_as_unavailable():
    async def go():
        h = WeightsHasher(deadline=0.2, slot_wait=0.5, chunk_bytes=100, slots=1)
        stub = _Stub(data=b"y" * 100_000, per_chunk=0.05)
        assert await _digest(h, stub) is None
        read = stub.chunks_read
        assert read < 1000 and stub.closed == 1
        await asyncio.sleep(0.2)
        assert stub.chunks_read == read  # nothing reads on after the answer
        assert await _digest(h, stub) is None and stub.opened == 1  # negatively cached
        assert await _digest(h, _Stub(), run="other", key="o/k", user="u2")  # the slot is free again

    asyncio.run(go())


def test_a_changed_blob_is_unavailable_and_not_cached_under_the_old_etag():
    async def go():
        h, stub = WeightsHasher(), _Stub()
        stub.etag = "e2"
        assert await _digest(h, stub, etag="e1") is None
        stub.etag = "e1"
        assert await _digest(h, stub, etag="e1") == hashlib.sha256(stub.data).hexdigest()
        assert stub.opened == 2

    asyncio.run(go())


def test_a_blob_over_the_cap_is_never_read():
    async def go():
        h, stub = WeightsHasher(max_bytes=100), _Stub()
        assert await _digest(h, stub, size=101) is None and stub.opened == 0
        assert await _digest(h, stub, size=101) is None

    asyncio.run(go())


def test_a_cancelled_request_keeps_its_slot_until_the_thread_returns():
    async def go():
        h = WeightsHasher(slots=1, slot_wait=0.1, chunk_bytes=100)
        stub = _Stub(data=b"z" * 1000, per_chunk=0.3)
        task = asyncio.ensure_future(_digest(h, stub, run="a", key="a/k", user="u1"))
        await asyncio.sleep(0.15)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await _digest(h, _Stub(), run="b", key="b/k", user="u2") is None  # slot still held by the thread
        await asyncio.sleep(0.6)
        assert stub.closed == 1 and stub.chunks_read <= 2  # the thread saw the cancel flag and stopped
        assert await _digest(h, _Stub(), run="b", key="b/k", user="u2")
        assert h._users == {}

    asyncio.run(go())


def test_a_segmentation_run_without_an_image_size_reports_the_catalogue_size(env):
    client, c = env
    run = c.services["training"]._runs[RUN]
    run["modelId"] = "rfdetr-seg-large"
    run["settings"] = {"family": "rfdetr.segment", "task": "segment", "parameters": {}}
    body = client.get(f"/api/v1/training-runs/{RUN}/package").json()
    assert body["manifest"]["inputSize"] == 504 and body["manifest"]["family"] == "rfdetr.segment"


def test_a_run_with_its_own_image_size_keeps_it(env):
    client, _c = env
    body = client.get(f"/api/v1/training-runs/{RUN}/package").json()
    assert body["manifest"]["inputSize"] == 640
