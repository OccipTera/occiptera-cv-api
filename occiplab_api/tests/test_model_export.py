"""Model exports: start, list and download, with placement from the training run, limits and strict results.

The worker's result is untrusted: every forged shape must read as a failed export with no download and no worker text.
"""

import asyncio
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from cvf_core.blob import keys
from cvf_core.domain.model_package import EXPORT_ID, export_name
from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from cvf_core.queue.messages import JobKind
from occiplab_api import model_exports as store
from occiplab_api.services.model_package import PackageService, WeightsHasher
from occiplab_api.storage import entities

JOB = "1001"
RUN = "run-1"
MODEL = "yolo26n"
WEIGHTS = b"not really a model" * 1000
ONNX = b"an onnx file" * 500
HOSTILE = "<script>alert(1)</script> /etc/passwd"
OTHER_USER_OFFSET = 3


def _seed_job(c, job_id=JOB, user_id=None):
    from occiplab_api.auth.service import USER_ID_BASE

    job = TrackingJob(
        job_id=job_id, video_file="v.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00",
        user_id=user_id if user_id is not None else USER_ID_BASE,
    )
    c.job_repo.upsert(entities.job_to_entity(job))


def _seed_run(c, run_id=RUN, job_id=JOB, family="ultralytics.detect", model=MODEL, weights=WEIGHTS):
    container = c.settings.blob.training_container
    c.blob_client.upload_bytes(weights, container, keys.training_key(run_id, "models/best.pt"))
    c.services["training"]._runs[run_id] = {
        "runId": run_id, "status": "COMPLETED", "annotationJobId": job_id, "versionId": "dsv_2", "modelId": model,
        "modelPath": f"blob://{container}/{keys.training_key(run_id, 'models/best.pt')}",
        "settings": {"family": family, "task": "detect", "parameters": {"imageSize": 640}},
        "startedAt": "2026-11-14T00:00:00+00:00", "finishedAt": "2026-11-14T01:00:00+00:00",
    }
    # Where it was trained: the dispatch row of a run trained in the cloud (a start fails closed without one).
    from cvf_core.domain.state_machine import RunState
    from occiplab_api.dispatch.runs import RunRecord

    c.run_repo.create(RunRecord(
        job_id=job_id, attempt_id=run_id, kind=JobKind.TRAINING_RUN, user_id=1000, state=RunState.COMPLETED,
    ).to_entity())


class _Line:
    """A waiting line that only remembers what was put in it."""

    def __init__(self):
        self.rows = []

    def allows_machine(self, kind):
        return True

    async def put(self, run):
        self.rows.append(run.attempt_id)

    async def ensure(self, run):
        return False

    async def remove(self, run):
        pass


@pytest.fixture()
def env(fake_container):
    from occiplab_api.main import app

    c = fake_container
    _seed_job(c)
    c.blob_client.ensure_containers([c.settings.blob.training_container])
    c.services["training"]._ensure_loaded_sync()
    _seed_run(c)
    c.services["runs"].add_observer(c.services["notifications"].on_run_ended)
    with TestClient(app) as client:
        yield client, c


def _post(client, run=RUN, body=None, headers=None):
    return client.post(f"/api/v1/training-runs/{run}/exports", json={"format": "onnx"} if body is None else body, headers=headers or {})


def _dispatch(c, export_id, job=JOB):
    return asyncio.run(c.services["runs"].get(job, export_id))


def _request(c, export_id):
    return asyncio.run(c.services["runs"].read_request(_dispatch(c, export_id)))


def _put_onnx(c, export_id, data=ONNX, run=RUN):
    key = keys.package_key(run, export_name(export_id, ".onnx"))
    c.blob_client.upload_bytes(data, c.settings.blob.training_container, key)
    return key


def _result(export_id, data=ONNX, **changes):
    doc = {
        "file": export_name(export_id, ".onnx"), "size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
        "format": "onnx", "opset": 17, "imageSize": 640,
        "parity": {"passed": True, "images": 8, "source": "stored", "maxAbsDiff": 0.0004, "rtol": 0.001, "atol": 0.001},
        "frameworkVersions": {"torch": "2.5.1", "onnxruntime": "1.20.1"},
    }
    return {**doc, **changes}


def _finish(c, export_id, result=None, error=None, job=JOB):
    runs = c.services["runs"]
    asyncio.run(runs.claim(job, export_id, "w1", 1))
    asyncio.run(runs.heartbeat(job, export_id, "w1", stage="converting", progress=40))
    if error is not None:
        asyncio.run(runs.fail(job, export_id, "w1", safe_message=error, retryable=False))
    else:
        asyncio.run(runs.complete(job, export_id, "w1", result))


def _start(client) -> str:
    res = _post(client)
    assert res.status_code == 202, res.text
    return res.json()["exportId"]


def _done(client, c, data=ONNX):
    export_id = _start(client)
    _put_onnx(c, export_id, data)
    _finish(c, export_id, _result(export_id, data))
    return export_id


def _list(client, run=RUN):
    return client.get(f"/api/v1/training-runs/{run}/exports")


def _listing(c):
    return sorted(b["name"] for b in c.blob_client.list_blobs(c.settings.blob.training_container, ""))


# -- start --------------------------------------------------------------------------------------------------------


def test_start_queues_a_cloud_export_with_a_request_the_api_derived(env):
    client, c = env
    res = _post(client)
    assert res.status_code == 202 and res.headers["location"] == f"/api/v1/training-runs/{RUN}/exports"
    body = res.json()
    export_id = body["exportId"]
    assert EXPORT_ID.fullmatch(export_id)
    assert body["state"] == "QUEUED" and body["format"] == "onnx" and body["placement"] == "cloud"
    assert body["error"] is None and body["downloadPath"] is None and body["file"] is None
    run = _dispatch(c, export_id)
    assert run.kind is JobKind.MODEL_EXPORT and run.placement_type == "cloud" and run.user_id
    assert _request(c, export_id) == {
        "training_run_id": RUN, "export_id": export_id, "family": "ultralytics.detect", "format": "onnx",
        "base_model": MODEL, "image_size": 640, "weights_key": f"{RUN}/models/best.pt",
        "weights_sha256": hashlib.sha256(WEIGHTS).hexdigest(),
        "export_key": f"{RUN}/models/package/exports/{export_id}.onnx", "weights_origin": "cloud",
        "artifact_container": c.settings.blob.training_container,
    }
    assert f"model-exports/{RUN}/{export_id}.json" in _listing(c)
    queued = c.job_queue.receive("jobs-training", 30)
    assert queued is not None and queued.message.kind is JobKind.MODEL_EXPORT


@pytest.mark.parametrize("body", [
    {"format": "onnx", "weights_key": "other/models/best.pt"},
    {"format": "onnx", "target": {"type": "cloud"}},
    {"format": "onnx", "trainingRunId": "run-2"},
    {"format": "tflite"},
    {"format": ""},
    {},
])
def test_only_the_format_comes_from_the_body(env, body):
    client, c = env
    assert _post(client, body=body).status_code == 422
    assert not [n for n in _listing(c) if n.startswith("model-exports/")]


def test_a_family_without_exports_is_a_409_and_lists_no_formats(env):
    client, c = env
    _seed_run(c, family="rfdetr.detect")
    res = _post(client)
    assert res.status_code == 409 and "cannot be exported" in res.json()["detail"]
    assert res.json()["code"] == "export.unsupported"
    listed = _list(client)
    assert listed.status_code == 200 and listed.json() == {"exports": [], "formats": []}


def test_formats_come_from_the_contract_and_say_machine_only_for_a_machine_run(env):
    client, c = env
    listed = _list(client).json()
    assert listed["exports"] == []
    assert listed["formats"] == [{
        "format": "onnx", "label": "ONNX", "extension": ".onnx", "machineOnly": False,
        "help": listed["formats"][0]["help"],
    }]
    assert "FP32" in listed["formats"][0]["help"]


def test_an_unfinished_or_modelless_run_cannot_be_exported(env):
    client, c = env
    c.services["training"]._runs[RUN]["status"] = "RUNNING"
    assert _post(client).status_code == 409
    assert _list(client).status_code == 404
    c.services["training"]._runs[RUN]["status"] = "COMPLETED"
    c.services["training"]._runs[RUN]["modelPath"] = "blob://elsewhere/x"
    assert _post(client).status_code == 409


def test_a_weights_blob_that_is_gone_is_a_409(env):
    client, c = env
    c.blob_client.delete(c.settings.blob.training_container, keys.training_key(RUN, "models/best.pt"))
    assert _post(client).status_code == 409


def test_weights_that_changed_since_training_are_a_409_and_unhashable_weights_a_503(env):
    from cvf_core.domain.model_package import FileEntry, build_manifest

    client, c = env
    doc = build_manifest(
        run_id=RUN, base_model=MODEL, family="ultralytics.detect", task="detect", weights_file="best.pt",
        weights_format="ultralytics-pt", class_names=["a"], input_size=640, metrics={}, job_id=JOB, version_id="dsv_2",
        files=[FileEntry("weights/best.pt", "models/best.pt", len(WEIGHTS), "0" * 64, "weights")],
        created_at="2026-11-14T01:00:00+00:00",
    )
    c.blob_client.upload_bytes(json.dumps(doc).encode(), c.settings.blob.training_container, keys.package_key(RUN, "model.json"))
    res = _post(client)
    assert res.status_code == 409 and "no longer match" in res.json()["detail"]
    assert not [n for n in _listing(c) if n.startswith("model-exports/")]
    c.blob_client.delete(c.settings.blob.training_container, keys.package_key(RUN, "model.json"))
    c.services["model_package"] = PackageService(c, WeightsHasher(max_bytes=10))
    c.services.pop("model_export", None)
    assert _post(client).status_code == 503


def test_a_retry_with_the_same_key_returns_the_same_export_and_a_changed_body_cannot_reuse_it(env):
    client, c = env
    first = _post(client, headers={"Idempotency-Key": "k-1"})
    second = _post(client, headers={"Idempotency-Key": "k-1"})
    assert first.status_code == 202 and second.status_code == 202
    assert first.json()["exportId"] == second.json()["exportId"]
    assert len([n for n in _listing(c) if n.startswith("model-exports/")]) == 1
    _seed_run(c, run_id="run-9")
    other = _post(client, run="run-9", headers={"Idempotency-Key": "k-1"})
    assert other.status_code == 422


# -- limits -------------------------------------------------------------------------------------------------------


def test_one_active_export_per_user_across_every_job(env):
    client, c = env
    from occiplab_api.auth.service import USER_ID_BASE

    _seed_job(c, "1002", USER_ID_BASE)
    _seed_run(c, run_id="run-2", job_id="1002")
    first = _start(client)
    again = _post(client)
    assert again.status_code == 409 and again.json()["code"] == "run.already_running"
    elsewhere = _post(client, run="run-2")
    assert elsewhere.status_code == 409 and elsewhere.json()["code"] == "run.already_running"
    assert _listing(c).count(f"model-exports/{RUN}/{first}.json") == 1
    assert not [n for n in _listing(c) if n.startswith("model-exports/run-2/")]
    # once it ends the user can start another
    _put_onnx(c, first)
    _finish(c, first, _result(first))
    assert _post(client, run="run-2").status_code == 202


def test_a_fourth_concurrent_cloud_run_of_a_limited_kind_is_a_429_and_leaves_no_record(env):
    client, c = env
    runs = c.services["runs"]
    from occiplab_api.auth.service import USER_ID_BASE

    for n in range(3):
        asyncio.run(runs.start_run(f"90{n}", JobKind.TRAINING_RUN, USER_ID_BASE, {}, attempt_id=f"busy-{n}"))
    res = _post(client)
    assert res.status_code == 429 and res.json()["code"] == "limit.reached"
    assert not [n for n in _listing(c) if n.startswith("model-exports/")]


def test_the_daily_cloud_cap_is_a_429_and_resets_the_next_utc_day(env, monkeypatch):
    client, c = env
    from cvf_core.settings import tunables

    monkeypatch.setenv("MODEL_EXPORT_DAILY_CLOUD_LIMIT", "2")
    tunables.reset_tunables_cache()
    try:
        for _ in range(2):
            export_id = _start(client)
            _put_onnx(c, export_id)
            _finish(c, export_id, error="The model could not be exported.")
        capped = _post(client)
        assert capped.status_code == 429 and "most exports allowed for today" in capped.json()["detail"]
        monkeypatch.setattr(store, "utc_day", lambda moment=None: "2999-01-01")
        assert _post(client).status_code == 202
        # the earlier day's markers are cleaned up on the next write
        assert not [n for n in _listing(c) if n.startswith("model-export-days/") and "/2999-01-01/" not in n]
    finally:
        tunables.reset_tunables_cache()


def test_a_daily_limit_of_zero_means_no_cloud_exports(env, monkeypatch):
    client, c = env
    from cvf_core.settings import tunables

    monkeypatch.setenv("MODEL_EXPORT_DAILY_CLOUD_LIMIT", "0")
    tunables.reset_tunables_cache()
    try:
        assert _post(client).status_code == 429
    finally:
        tunables.reset_tunables_cache()


# -- machine placement ----------------------------------------------------------------------------------------------


@pytest.fixture()
def machine_env(env):
    """The run was trained on a machine of the user's pool; the user has one Windows machine that may take exports."""
    from occiplab_api.dispatch.service import RunService

    client, c = env
    line = _Line()
    c.services["runs"] = RunService(c.run_repo, c.job_queue, c.blob_client, "job-requests", line=line)
    machine = SimpleNamespace(revoked=False, pool_id="pool-1", connector_id="m1", os="windows")
    state = SimpleNamespace(kinds=["model.export"], machines=[machine])

    async def list_machines(user_id):
        return state.machines

    c.services["compute"] = SimpleNamespace(list_machines=list_machines, allowed_kinds_for=lambda m: list(state.kinds))
    assert c.run_repo.update_if_match(
        {"PartitionKey": JOB, "RowKey": RUN, "placementType": "machine", "poolId": "pool-1"}, None,
    )
    yield client, c, line, state


def test_a_machine_trained_run_is_exported_on_its_machine_never_in_the_cloud(machine_env):
    client, c, line, _ = machine_env
    res = _post(client)
    assert res.status_code == 202 and res.json()["placement"] == "machine"
    export_id = res.json()["exportId"]
    run = _dispatch(c, export_id)
    assert run.placement_type == "machine" and run.pool_id == "pool-1" and run.requested_machine_id == ""
    assert export_id in line.rows
    assert c.job_queue.receive("jobs-training", 30) is None
    assert _request(c, export_id)["weights_origin"] == "machine"
    assert _list(client).json()["formats"][0]["machineOnly"] is True


def test_a_machine_export_does_not_count_toward_the_cloud_limits(machine_env, monkeypatch):
    client, c, _, _ = machine_env
    from cvf_core.settings import tunables
    from occiplab_api.auth.service import USER_ID_BASE

    monkeypatch.setenv("MODEL_EXPORT_DAILY_CLOUD_LIMIT", "0")
    tunables.reset_tunables_cache()
    try:
        for n in range(3):
            asyncio.run(c.services["runs"].start_run(f"90{n}", JobKind.TRAINING_RUN, USER_ID_BASE, {}, attempt_id=f"busy-{n}"))
        res = _post(client)
        assert res.status_code == 202
        assert not [n for n in _listing(c) if n.startswith("model-export-days/")]
    finally:
        tunables.reset_tunables_cache()


def test_a_machine_export_cannot_be_moved_to_the_cloud(machine_env):
    client, c, _, _ = machine_env
    export_id = _start(client)
    res = client.post(f"/api/v1/jobs/{JOB}/runs/{export_id}/retarget", json={"target": {"type": "cloud"}})
    assert res.status_code == 409
    run = _dispatch(c, export_id)
    assert run.placement_type == "machine" and run.state.value == "QUEUED"
    assert c.job_queue.receive("jobs-training", 30) is None


def test_no_machine_that_can_take_the_kind_is_a_409_and_nothing_is_recorded(machine_env):
    client, c, _, state = machine_env
    state.kinds = []
    res = _post(client)
    assert res.status_code == 409 and "Windows machine" in res.json()["detail"]
    state.kinds, state.machines = ["model.export"], []
    assert _post(client).status_code == 409
    state.machines = [SimpleNamespace(revoked=False, pool_id="pool-other", connector_id="m2", os="windows")]
    assert _post(client).status_code == 409
    c.services.pop("compute")
    assert _post(client).status_code == 409
    assert not [n for n in _listing(c) if n.startswith("model-exports/")]


def _connector(os_name):
    from occiplab_api.compute.models import ConnectorRecord

    return ConnectorRecord(connector_id="c1", pool_id="p1", user_id=1, os=os_name)


def _publish_training_bundle(monkeypatch, tmp_path, version):
    from occiplab_api.compute import workloads

    path = tmp_path / "bundles.yaml"
    path.write_text(
        f'bundles:\n  training:\n    version: "{version}"\n    manifestSha256: "ab"\n    platforms: ["win-x64"]\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(workloads, "BUNDLES_PATH", path)
    workloads._release_data.cache_clear()


def _service():
    from occiplab_api.compute.service import ComputeService

    return ComputeService.__new__(ComputeService)


def test_only_windows_machines_with_a_new_enough_bundle_are_offered_the_kind(monkeypatch, tmp_path):
    from occiplab_api.compute.workloads import KIND_MIN_BUNDLE, MODEL_EXPORT_MIN_TRAINING_BUNDLE

    first_good = MODEL_EXPORT_MIN_TRAINING_BUNDLE
    assert KIND_MIN_BUNDLE[JobKind.MODEL_EXPORT] == ("training", first_good)
    service = _service()
    explicit = _connector("windows")
    explicit.allowed_kinds = ["training.run", "model.export"]
    # no bundle published (a development checkout): fail closed
    assert "model.export" not in service.allowed_kinds_for(explicit)
    _publish_training_bundle(monkeypatch, tmp_path, "0.0.1")
    assert "model.export" not in service.allowed_kinds_for(explicit)
    # 0.7.0 has the handler but its runner cannot import its libraries on a connector (#571)
    _publish_training_bundle(monkeypatch, tmp_path, "0.7.0")
    assert "model.export" not in service.allowed_kinds_for(explicit)
    _publish_training_bundle(monkeypatch, tmp_path, first_good)
    assert service.allowed_kinds_for(explicit) == ["training.run", "model.export"]
    linux = _connector("linux")
    linux.allowed_kinds = ["training.run", "model.export"]
    assert service.allowed_kinds_for(linux) == ["training.run"]
    # the descriptor's default also applies, with the same limits
    assert "model.export" in service.allowed_kinds_for(_connector("windows"))
    assert "model.export" not in service.allowed_kinds_for(_connector("linux"))
    assert "model.export" not in service.allowed_kinds_for(_connector(""))


# -- listing and strict results -------------------------------------------------------------------------------------


def test_a_completed_export_is_listed_with_the_apis_own_size_and_hash_and_can_be_downloaded(env):
    client, c = env
    export_id = _done(client, c)
    listed = _list(client)
    assert listed.status_code == 200 and listed.headers["cache-control"] == "no-store"
    (item,) = listed.json()["exports"]
    assert item["state"] == "COMPLETED" and item["percent"] == 100.0 and item["checksum"] == "verified"
    assert item["file"] == {"name": f"{MODEL}-{RUN}.onnx", "size": len(ONNX), "sha256": hashlib.sha256(ONNX).hexdigest()}
    assert item["parity"] == {"images": 8, "source": "stored", "maxAbsDiff": 0.0004, "rtol": 0.001, "atol": 0.001}
    assert item["opset"] == 17 and item["imageSize"] == 640 and item["error"] is None
    assert item["downloadPath"] == f"/api/v1/training-runs/{RUN}/exports/{export_id}/download"

    res = client.get(f"/api/v1/training-runs/{RUN}/exports/{export_id}/download?redirect=false")
    assert res.status_code == 200 and res.headers["cache-control"] == "no-store"
    assert res.headers["x-content-type-options"] == "nosniff" and res.json()["url"]
    assert c.blob_client.signed[-1] == (
        f"{RUN}/models/package/exports/{export_id}.onnx", f'attachment; filename="{MODEL}-{RUN}.onnx"',
        "application/octet-stream",
    )
    redirected = client.get(f"/api/v1/training-runs/{RUN}/exports/{export_id}/download", follow_redirects=False)
    assert redirected.status_code == 302 and redirected.headers["x-content-type-options"] == "nosniff"


def test_a_hostile_base_model_falls_back_to_the_fixed_file_name(env):
    client, c = env
    c.services["training"]._runs[RUN]["modelId"] = 'a"; filename="evil.exe'
    export_id = _done(client, c)
    client.get(f"/api/v1/training-runs/{RUN}/exports/{export_id}/download?redirect=false")
    assert c.blob_client.signed[-1][1] == f'attachment; filename="model-{RUN}.onnx"'


def test_starting_again_with_the_same_weights_returns_the_existing_export(env):
    client, c = env
    export_id = _done(client, c)
    runs_before = len(asyncio.run(c.services["runs"].list_for_job(JOB)))
    again = _post(client)
    assert again.status_code == 200 and again.json()["exportId"] == export_id
    assert len(asyncio.run(c.services["runs"].list_for_job(JOB))) == runs_before
    assert len([n for n in _listing(c) if n.startswith("model-exports/")]) == 1
    # a different weights file is a new export
    c.blob_client.upload_bytes(
        WEIGHTS + b"x", c.settings.blob.training_container, keys.training_key(RUN, "models/best.pt"),
    )
    fresh = _post(client)
    assert fresh.status_code == 202 and fresh.json()["exportId"] != export_id


FORGED = {
    "another file name": lambda e, d: _result(e, d, file="exports/mx_ffffffffffffffff.onnx"),
    "a path as the name": lambda e, d: _result(e, d, file="../" + export_name(e, ".onnx")),
    "nan parity": lambda e, d: {**_result(e, d), "parity": {**_result(e, d)["parity"], "maxAbsDiff": float("nan")}},
    "infinite parity": lambda e, d: {**_result(e, d), "parity": {**_result(e, d)["parity"], "maxAbsDiff": float("inf")}},
    "a bool as an int": lambda e, d: {**_result(e, d), "parity": {**_result(e, d)["parity"], "images": True}},
    "a bool opset": lambda e, d: _result(e, d, opset=True),
    "passed false": lambda e, d: {**_result(e, d), "parity": {**_result(e, d)["parity"], "passed": False}},
    "passed as a string": lambda e, d: {**_result(e, d), "parity": {**_result(e, d)["parity"], "passed": "true"}},
    "too many images": lambda e, d: {**_result(e, d), "parity": {**_result(e, d)["parity"], "images": 9}},
    "no images": lambda e, d: {**_result(e, d), "parity": {**_result(e, d)["parity"], "images": 0}},
    "a loose tolerance": lambda e, d: {**_result(e, d), "parity": {**_result(e, d)["parity"], "atol": 0.5}},
    "an unknown source": lambda e, d: {**_result(e, d), "parity": {**_result(e, d)["parity"], "source": HOSTILE}},
    "a 3 GiB size": lambda e, d: _result(e, d, size=3 * 1024**3),
    "a zero size": lambda e, d: _result(e, d, size=0),
    "a bad sha256": lambda e, d: _result(e, d, sha256="Z" * 64),
    "an upper case sha256": lambda e, d: _result(e, d, sha256=hashlib.sha256(d).hexdigest().upper()),
    "extra keys": lambda e, d: {**_result(e, d), "note": HOSTILE},
    "extra parity keys": lambda e, d: {**_result(e, d), "parity": {**_result(e, d)["parity"], "log": HOSTILE}},
    "another format": lambda e, d: _result(e, d, format="tflite"),
    "an html version": lambda e, d: _result(e, d, frameworkVersions={"torch": HOSTILE}),
    "too many versions": lambda e, d: _result(e, d, frameworkVersions={f"p{n}": "1" for n in range(9)}),
    "a huge opset": lambda e, d: _result(e, d, opset=10**6),
    "a huge difference": lambda e, d: {**_result(e, d), "parity": {**_result(e, d)["parity"], "maxAbsDiff": 1e30}},
    "a difference past the workers bound": lambda e, d: {**_result(e, d), "parity": {**_result(e, d)["parity"], "maxAbsDiff": 1.3}},
    "an html result": lambda e, d: {"error": HOSTILE},
    "an empty result": lambda e, d: {},
}


@pytest.mark.parametrize("name", sorted(FORGED))
def test_a_forged_result_reads_as_failed_with_no_download_and_no_worker_text(env, name):
    client, c = env
    export_id = _start(client)
    _put_onnx(c, export_id)
    _finish(c, export_id, FORGED[name](export_id, ONNX))
    res = _list(client)
    (item,) = res.json()["exports"]
    assert item["state"] == "FAILED" and item["error"] == "The export result could not be read."
    assert item["downloadPath"] is None and item["file"] is None and item["checksum"] is None
    assert "script" not in res.text and "passwd" not in res.text
    download = client.get(f"/api/v1/training-runs/{RUN}/exports/{export_id}/download?redirect=false")
    assert download.status_code == 404 and "script" not in download.text
    assert not c.blob_client.signed or c.blob_client.signed[-1][0] != f"{RUN}/models/package/exports/{export_id}.onnx"
    # the activity views agree
    runs = client.get(f"/api/v1/jobs/{JOB}/runs?kind=model-export").json()["items"]
    assert runs[0]["state"] == "FAILED" and runs[0]["error"] == "The export result could not be read."
    assert HOSTILE not in json.dumps(runs)


def test_a_file_that_differs_from_what_the_worker_reported_is_a_mismatch_and_hidden(env):
    client, c = env
    export_id = _start(client)
    _put_onnx(c, export_id, ONNX + b"tampered")
    _finish(c, export_id, _result(export_id, ONNX))
    (item,) = _list(client).json()["exports"]
    assert item["state"] == "COMPLETED" and item["checksum"] == "mismatch" and item["downloadPath"] is None
    assert item["file"]["sha256"] == hashlib.sha256(ONNX + b"tampered").hexdigest()
    res = client.get(f"/api/v1/training-runs/{RUN}/exports/{export_id}/download?redirect=false")
    assert res.status_code == 409
    # the same hash with another size is a mismatch too
    other = _start_after(client, c)
    _put_onnx(c, other, ONNX)
    _finish(c, other, _result(other, ONNX, size=len(ONNX) + 1))
    assert _list(client).json()["exports"][0]["checksum"] == "mismatch"


def _start_after(client, c):
    c.blob_client.upload_bytes(
        WEIGHTS + b"y", c.settings.blob.training_container, keys.training_key(RUN, "models/best.pt"),
    )
    return _start(client)


def test_a_completed_export_whose_file_is_gone_is_failed_not_downloadable(env):
    client, c = env
    export_id = _start(client)
    _finish(c, export_id, _result(export_id))
    (item,) = _list(client).json()["exports"]
    assert item["state"] == "FAILED" and item["error"] == "The model could not be exported."
    assert client.get(f"/api/v1/training-runs/{RUN}/exports/{export_id}/download").status_code == 404


def test_an_unhashable_export_is_unavailable_and_asks_to_try_again(env):
    client, c = env
    export_id = _start(client)
    _put_onnx(c, export_id)
    _finish(c, export_id, _result(export_id))
    c.services["model_package"] = PackageService(c, WeightsHasher(max_bytes=10))
    c.services.pop("model_export", None)
    (item,) = _list(client).json()["exports"]
    assert item["checksum"] == "unavailable" and item["downloadPath"] is None
    assert client.get(f"/api/v1/training-runs/{RUN}/exports/{export_id}/download").status_code == 503


def test_failure_texts_are_mapped_to_a_closed_set(env):
    client, c = env
    known = "The ONNX model did not reproduce the trained model's predictions, so it is not offered."
    export_id = _start(client)
    _finish(c, export_id, error=known)
    assert _list(client).json()["exports"][0]["error"] == known
    # a later try (the weights changed) with a hostile text
    other = _start_after(client, c)
    _finish(c, other, error=HOSTILE)
    (item,) = _list(client).json()["exports"]
    assert item["exportId"] == other and item["state"] == "FAILED" and item["error"] == "The model could not be exported."
    assert HOSTILE not in json.dumps(client.get(f"/api/v1/jobs/{JOB}/runs").json())
    assert HOSTILE not in json.dumps(client.get("/api/v1/me/activity").json())


def test_a_stage_the_worker_invents_is_not_shown(env):
    client, c = env
    export_id = _start(client)
    runs = c.services["runs"]
    asyncio.run(runs.claim(JOB, export_id, "w1", 1))
    asyncio.run(runs.heartbeat(JOB, export_id, "w1", stage=HOSTILE, progress=10))
    (item,) = _list(client).json()["exports"]
    assert item["state"] == "RUNNING" and item["stage"] is None
    shown = client.get(f"/api/v1/jobs/{JOB}/runs?kind=model-export").json()["items"][0]
    assert shown["stage"] is None and HOSTILE not in json.dumps(shown)
    asyncio.run(runs.heartbeat(JOB, export_id, "w1", stage="verifying", progress=60))
    (item,) = _list(client).json()["exports"]
    assert item["stage"] == "verifying" and item["percent"] == 60.0


def test_a_record_without_a_run_is_failed_after_a_grace_period(env, monkeypatch):
    client, c = env
    record = {
        "exportId": "mx_0123456789abcdef", "runId": RUN, "jobId": JOB, "userId": 1, "format": "onnx",
        "placement": "cloud", "weightsSha256": "a" * 64, "createdAt": "2026-11-14T00:00:00+00:00",
    }
    store.write_record(c.blob_client, c.settings.blob.training_container, record)
    (item,) = _list(client).json()["exports"]
    assert item["state"] == "FAILED" and item["error"] == "The model could not be exported."
    store.write_record(c.blob_client, c.settings.blob.training_container, {**record, "createdAt": store.now_iso()})
    assert _list(client).json()["exports"][0]["state"] == "QUEUED"


def test_hostile_records_are_ignored(env):
    client, c = env
    container = c.settings.blob.training_container
    prefix = f"model-exports/{RUN}/"
    c.blob_client.upload_bytes(b"not json", container, prefix + "mx_0123456789abcdef.json")
    c.blob_client.upload_bytes(b"{" + b" " * 5000 + b"}", container, prefix + "mx_1111111111111111.json")
    c.blob_client.upload_bytes(b"{}", container, prefix + "mx_2222222222222222.json")
    c.blob_client.upload_bytes(b"{}", container, prefix + "../x.json")
    c.blob_client.upload_bytes(b"{}", container, prefix + "notanid.json")
    other = {
        "exportId": "mx_3333333333333333", "runId": "run-2", "jobId": JOB, "userId": 1, "format": "onnx",
        "placement": "cloud", "weightsSha256": "a" * 64, "createdAt": store.now_iso(),
    }
    c.blob_client.upload_bytes(json.dumps(other).encode(), container, prefix + "mx_3333333333333333.json")
    assert _list(client).json()["exports"] == []


def test_at_most_fifty_records_are_read(env):
    client, c = env
    for n in range(60):
        export_id = f"mx_{n:016x}"
        store.write_record(c.blob_client, c.settings.blob.training_container, {
            "exportId": export_id, "runId": RUN, "jobId": JOB, "userId": 1, "format": "onnx", "placement": "cloud",
            "weightsSha256": "a" * 64, "createdAt": "2026-11-14T00:00:00+00:00",
        })
    assert len(store.read_records(c.blob_client, c.settings.blob.training_container, RUN)) == 50


def test_sixteen_exports_and_ten_concurrent_lists_make_at_most_two_hashes(env, monkeypatch):
    client, c = env
    container = c.settings.blob.training_container
    from occiplab_api.auth.service import USER_ID_BASE

    for n in range(16):
        export_id = f"mx_{n:016x}"
        store.write_record(c.blob_client, container, {
            "exportId": export_id, "runId": RUN, "jobId": JOB, "userId": USER_ID_BASE, "format": "onnx",
            "placement": "cloud", "weightsSha256": "a" * 64, "createdAt": f"2026-11-14T00:00:{n:02d}+00:00",
        })
        _put_onnx(c, export_id)
    newest = f"mx_{15:016x}"
    asyncio.run(c.services["runs"].start_run(JOB, JobKind.MODEL_EXPORT, USER_ID_BASE, {}, attempt_id=newest))
    _finish(c, newest, _result(newest))
    calls = []
    original = WeightsHasher._hash_blocking

    def counting(self, blob, container_, key, etag, size, cancel):
        calls.append(key)
        return original(self, blob, container_, key, etag, size, cancel)

    monkeypatch.setattr(WeightsHasher, "_hash_blocking", counting)
    with ThreadPoolExecutor(10) as pool:
        results = list(pool.map(lambda _: _list(client), range(10)))
    assert all(r.status_code == 200 and r.json()["exports"][0]["exportId"] == newest for r in results)
    assert len(calls) <= 2, calls


# -- ownership ----------------------------------------------------------------------------------------------------------


def test_another_users_run_and_export_are_404_on_every_route(env):
    from occiplab_api.auth.service import USER_ID_BASE

    client, c = env
    _seed_job(c, "9999", USER_ID_BASE + OTHER_USER_OFFSET)
    _seed_run(c, run_id="run-x", job_id="9999")
    other_export = "mx_aaaaaaaaaaaaaaaa"
    store.write_record(c.blob_client, c.settings.blob.training_container, {
        "exportId": other_export, "runId": "run-x", "jobId": "9999", "userId": USER_ID_BASE + OTHER_USER_OFFSET,
        "format": "onnx", "placement": "cloud", "weightsSha256": "a" * 64, "createdAt": store.now_iso(),
    })
    assert _post(client, run="run-x").status_code == 404
    assert _list(client, run="run-x").status_code == 404
    assert client.get(f"/api/v1/training-runs/run-x/exports/{other_export}/download").status_code == 404
    assert client.get("/api/v1/training-runs/run-x/artifacts/model?redirect=false").status_code == 404
    assert client.get("/api/v1/training-runs/missing/exports").status_code == 404
    assert not [n for n in _listing(c) if n.startswith("model-exports/run-x/mx_") and n != f"model-exports/run-x/{other_export}.json"]


def test_an_unknown_malformed_or_other_runs_export_id_is_404(env):
    client, c = env
    mine = _done(client, c)
    _seed_run(c, run_id="run-3")
    for bad in ("mx_0000000000000000", "mx_ABCDEF0123456789", "mx_12345", "..%2F..%2Frun-1", "mx_0123456789abcdef%0A", "x" * 300):
        res = client.get(f"/api/v1/training-runs/{RUN}/exports/{bad}/download")
        assert res.status_code == 404, bad
    # an export of this run, asked for through another run of the same user
    assert client.get(f"/api/v1/training-runs/run-3/exports/{mine}/download").status_code == 404
    assert client.get(f"/api/v1/training-runs/{RUN}/exports/{mine}/download", follow_redirects=False).status_code == 302


def test_the_export_routes_are_all_behind_require_run_access():
    from occiplab_api.auth.access import require_run_access
    from occiplab_api.tests.test_route_authorisation import _calls, _v1_routes

    wanted = {
        ("POST", "/api/v1/training-runs/{run_id}/exports"),
        ("GET", "/api/v1/training-runs/{run_id}/exports"),
        ("GET", "/api/v1/training-runs/{run_id}/exports/{export_id}/download"),
    }
    found = {
        (m, r.path) for r in _v1_routes() for m in (r.methods or ()) if require_run_access in _calls(r.dependant)
    }
    assert wanted <= found


# -- the served model.json ----------------------------------------------------------------------------------------------


def test_the_served_manifest_lists_a_completed_export_with_the_apis_own_hash_and_old_runs_are_unchanged(env):
    client, c = env
    before = client.get(f"/api/v1/training-runs/{RUN}/package").json()
    assert before["manifest"]["exports"] == []
    export_id = _done(client, c)
    package = client.get(f"/api/v1/training-runs/{RUN}/package").json()
    path = f"exports/{export_id}.onnx"
    assert package["manifest"]["exports"] == [{
        "format": "onnx", "path": path, "blob": f"models/package/{path}", "size": len(ONNX),
        "sha256": hashlib.sha256(ONNX).hexdigest(),
    }]
    assert [f["path"] for f in package["manifest"]["files"]] == [f["path"] for f in before["manifest"]["files"]]
    served = client.get(f"/api/v1/training-runs/{RUN}/package/files/model.json")
    assert json.loads(served.content)["exports"][0]["sha256"] == hashlib.sha256(ONNX).hexdigest()


def test_a_mismatching_or_failed_export_is_not_in_the_manifest(env):
    client, c = env
    export_id = _start(client)
    _put_onnx(c, export_id, ONNX + b"tampered")
    _finish(c, export_id, _result(export_id, ONNX))
    assert client.get(f"/api/v1/training-runs/{RUN}/package").json()["manifest"]["exports"] == []


# -- notifications, audit and run deletion --------------------------------------------------------------------------------


def _notes(c):
    from occiplab_api.auth.service import USER_ID_BASE

    return asyncio.run(c.services["notifications"].list(USER_ID_BASE))["items"]


def test_a_finished_export_notifies_with_fixed_words_and_a_link_to_the_model(env, caplog):
    import logging

    client, c = env
    caplog.set_level(logging.INFO, logger="occiplab.audit")
    export_id = _done(client, c)
    (note,) = [n for n in _notes(c) if n["type"].startswith("model-export")]
    assert note["type"] == "model-export.completed" and note["title"] == "ONNX export ready" and note["body"] == ""
    assert note["source"] == {"jobId": JOB, "runId": RUN}
    events = [r.audit_event for r in caplog.records if r.name == "occiplab.audit" and r.audit_event.startswith("model_export")]
    assert events == ["model_export.started", "model_export.completed"]
    started = next(r for r in caplog.records if getattr(r, "audit_event", "") == "model_export.started")
    assert started.audit_fields["export"] == export_id and started.audit_fields["placement"] == "cloud"
    assert started.audit_fields["format"] == "onnx" and started.audit_fields["run"] == RUN and started.audit_fields["user"]

    client.get(f"/api/v1/training-runs/{RUN}/exports/{export_id}/download?redirect=false")
    assert "model_export.downloaded" in [r.audit_event for r in caplog.records if hasattr(r, "audit_event")]


def test_a_failed_export_notifies_with_a_fixed_reason_never_the_workers_text(env):
    client, c = env
    export_id = _start(client)
    _finish(c, export_id, error=HOSTILE)
    (note,) = [n for n in _notes(c) if n["type"].startswith("model-export")]
    assert note["type"] == "model-export.failed" and note["title"] == "ONNX export failed"
    assert note["body"] == "The model could not be exported." and HOSTILE not in json.dumps(note)
    # a completed run with a forged result is a failure too
    other = _start_after(client, c)
    _finish(c, other, {"file": "x"})
    kinds = sorted(n["type"] for n in _notes(c) if n["type"].startswith("model-export"))
    assert kinds == ["model-export.failed", "model-export.failed"]


def test_deleting_a_run_cancels_its_active_export_and_leaves_no_blob_under_either_prefix(env):
    client, c = env
    _done(client, c)  # a finished export; one active export per user, so the second is started after it
    c.blob_client.upload_bytes(b"x", c.settings.blob.training_container, f"{RUN}/results/metrics.json")
    c.blob_client.upload_bytes(b"x", c.settings.blob.training_container, f"{RUN}/other.txt")
    second = _start_after(client, c)
    orphaned = asyncio.run(c.services["training"].delete_runs_for_job(JOB))
    assert orphaned == []
    assert _dispatch(c, second).state.value == "CANCELLED"
    left = [n for n in _listing(c) if n.startswith(f"{RUN}/") or n.startswith(f"model-exports/{RUN}/")]
    assert left == []


# -- the worker's own shapes and the per-field derivation ---------------------------------------------------------------


def _worker_result(export_id, data=ONNX, largest=0.4):
    """Built the way training_worker/handlers/export.py returns it (all four framework versions, a source of stored or generated)."""
    return {
        "file": export_name(export_id, ".onnx"), "size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
        "format": "onnx", "opset": 17, "imageSize": 640,
        "parity": {"passed": True, "images": 3, "source": "generated", "maxAbsDiff": largest, "rtol": 0.001, "atol": 0.001},
        "frameworkVersions": {"ultralytics": "8.3.2", "torch": "2.13.0+cpu", "onnx": "1.17.0", "onnxruntime": "1.20.1"},
    }


@pytest.mark.parametrize("largest", [0.0, 0, 0.0004, 0.4, 1.28])
def test_a_result_built_like_the_workers_is_accepted(env, largest):
    client, c = env
    export_id = _start(client)
    _put_onnx(c, export_id)
    _finish(c, export_id, _worker_result(export_id, largest=largest))
    (item,) = _list(client).json()["exports"]
    assert item["state"] == "COMPLETED" and item["checksum"] == "verified"
    assert item["parity"]["source"] == "generated" and item["parity"]["maxAbsDiff"] == float(largest)
    assert set(item["frameworkVersions"]) == {"ultralytics", "torch", "onnx", "onnxruntime"}


@pytest.mark.parametrize("run_id", [RUN, "run-9"])
def test_every_request_field_is_derived_from_the_users_own_run(env, run_id):
    client, c = env
    _seed_run(c, run_id=run_id, weights=WEIGHTS + run_id.encode())
    export_id = _post(client, run=run_id, body={"format": "onnx"}).json()["exportId"]
    request = _request(c, export_id)
    assert request["training_run_id"] == run_id
    assert request["weights_key"] == f"{run_id}/models/best.pt"
    assert request["export_key"] == f"{run_id}/models/package/exports/{export_id}.onnx"
    assert request["weights_sha256"] == hashlib.sha256(WEIGHTS + run_id.encode()).hexdigest()
    assert request["weights_origin"] == "cloud" and request["export_id"] == export_id
    assert set(request) == {
        "training_run_id", "export_id", "family", "format", "base_model", "image_size", "weights_key", "weights_sha256",
        "export_key", "weights_origin", "artifact_container",
    }


def test_the_served_manifest_ignores_exports_in_the_stored_model_json(env):
    from cvf_core.domain.model_package import ExportEntry, FileEntry, build_manifest

    client, c = env
    forged = ExportEntry("onnx", "exports/mx_ffffffffffffffff.onnx", "models/package/exports/mx_ffffffffffffffff.onnx", 5, "f" * 64)
    doc = build_manifest(
        run_id=RUN, base_model=MODEL, family="ultralytics.detect", task="detect", weights_file="best.pt",
        weights_format="ultralytics-pt", class_names=["a"], input_size=640, metrics={}, job_id=JOB, version_id="dsv_2",
        files=[FileEntry("weights/best.pt", "models/best.pt", len(WEIGHTS), hashlib.sha256(WEIGHTS).hexdigest(), "weights")],
        created_at="2026-11-14T01:00:00+00:00", exports=[forged],
    )
    c.blob_client.upload_bytes(json.dumps(doc).encode(), c.settings.blob.training_container, keys.package_key(RUN, "model.json"))
    package = client.get(f"/api/v1/training-runs/{RUN}/package").json()
    assert package["source"] == "package" and package["manifest"]["exports"] == []


# -- fail-closed placement, expiry, record cap and the daily marker ---------------------------------------------------------


def _count(c, prefix):
    return len([n for n in _listing(c) if n.startswith(prefix)])


def test_placement_fails_closed_when_the_training_run_s_row_cannot_be_read(env, monkeypatch):
    client, c = env
    runs = c.services["runs"]
    c.run_repo._rows.pop((JOB, RUN))
    assert _post(client).status_code == 409  # no row: not a guess of "cloud"
    _seed_run(c)
    c.services["training"]._runs[RUN]["annotationJobId"] = ""
    assert _post(client).status_code == 404  # no job: not even the ownership check passes
    c.services["training"]._runs[RUN]["annotationJobId"] = JOB

    async def broken(*args, **kwargs):
        raise RuntimeError("table down")

    monkeypatch.setattr(runs, "get", broken)
    assert _post(client).status_code == 503
    monkeypatch.undo()
    saved = c.services.pop("runs")
    assert _post(client).status_code == 503
    c.services["runs"] = saved
    assert _count(c, "model-exports/") == 0 and _count(c, "model-export-days/") == 0
    assert _post(client).status_code == 202


def _backdate(c, export_id, minutes):
    from datetime import datetime, timedelta, timezone

    when = (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat()
    assert c.run_repo.update_if_match({"PartitionKey": JOB, "RowKey": export_id, "queuedAt": when}, None)


def test_an_export_stuck_in_the_line_expires_and_frees_the_slot(env):
    client, c = env
    first = _start(client)
    _backdate(c, first, 10)
    assert _post(client).status_code == 409  # still within 30 minutes
    _backdate(c, first, 31)
    second = _post(client)
    assert second.status_code == 202 and second.json()["exportId"] != first
    assert _dispatch(c, first).state.value == "CANCELLED"
    (latest,) = _list(client).json()["exports"]
    assert latest["exportId"] == second.json()["exportId"]


def test_listing_stops_an_expired_export_and_says_why(env):
    client, c = env
    export_id = _start(client)
    _backdate(c, export_id, 45)
    (item,) = _list(client).json()["exports"]
    assert item["state"] == "CANCELLED" and item["error"] == "The export did not start in time. Try again."
    assert _dispatch(c, export_id).state.value == "CANCELLED"


def test_a_running_export_does_not_expire(env):
    client, c = env
    export_id = _start(client)
    asyncio.run(c.services["runs"].claim(JOB, export_id, "w1", 1))
    _backdate(c, export_id, 120)
    assert _list(client).json()["exports"][0]["state"] == "RUNNING"


def test_the_newest_records_are_read_by_last_modified_and_a_run_has_a_cap(env, monkeypatch):
    from datetime import datetime, timedelta, timezone

    client, c = env
    container = c.settings.blob.training_container
    base = datetime(2026, 12, 1, tzinfo=timezone.utc)
    for n in range(60):
        store.write_record(c.blob_client, container, {
            "exportId": f"mx_{n:016x}", "runId": RUN, "jobId": JOB, "userId": 1, "format": "onnx", "placement": "cloud",
            "weightsSha256": "a" * 64, "createdAt": (base + timedelta(minutes=n)).isoformat(),
        })
    original = c.blob_client.list_blobs

    def listed(container_, prefix=""):
        out = original(container_, prefix)
        for item in out:  # the lexicographically smallest id is the newest blob
            n = int(item["name"].rsplit("/", 1)[-1][3:-5], 16) if prefix.startswith("model-exports/") else 0
            item["last_modified"] = base + timedelta(minutes=60 - n)
        return out

    monkeypatch.setattr(c.blob_client, "list_blobs", listed)
    records = store.read_records(c.blob_client, container, RUN)
    assert len(records) == 50
    assert "mx_0000000000000000" in {r["exportId"] for r in records} and "mx_000000000000003b" not in {r["exportId"] for r in records}
    monkeypatch.undo()
    for n in range(60, 200):
        store.write_record(c.blob_client, container, {
            "exportId": f"mx_{n:016x}", "runId": RUN, "jobId": JOB, "userId": 1, "format": "onnx", "placement": "cloud",
            "weightsSha256": "a" * 64, "createdAt": (base + timedelta(minutes=n)).isoformat(),
        })
    res = _post(client)
    assert res.status_code == 409 and "too many exports" in res.json()["detail"]


def test_a_refused_start_gives_back_its_daily_count(env):
    client, c = env
    from occiplab_api.auth.service import USER_ID_BASE

    for n in range(3):
        asyncio.run(c.services["runs"].start_run(f"90{n}", JobKind.TRAINING_RUN, USER_ID_BASE, {}, attempt_id=f"busy-{n}"))
    assert _post(client).status_code == 429
    assert _count(c, "model-export-days/") == 0 and _count(c, "model-exports/") == 0


def test_a_start_that_dies_after_the_run_row_exists_stops_the_run_and_cleans_up(env, monkeypatch):
    client, c = env
    from occiplab_api.auth.service import USER_ID_BASE
    from occiplab_api.services.model_export_service import service_for

    class Boom(BaseException):
        pass

    runs = c.services["runs"]
    original = runs.start_run

    async def dies_after(*args, **kwargs):
        await original(*args, **kwargs)
        raise Boom

    monkeypatch.setattr(runs, "start_run", dies_after)
    with pytest.raises(Boom):
        asyncio.run(service_for(c).start(RUN, SimpleNamespace(user_id=USER_ID_BASE), "onnx"))
    (row,) = [r for r in asyncio.run(runs.list_for_job(JOB)) if r.kind is JobKind.MODEL_EXPORT]
    assert row.state.value == "CANCELLED"
    assert _count(c, "model-exports/") == 0 and _count(c, "model-export-days/") == 0


def test_a_run_claimed_between_the_snapshot_and_the_cancel_is_stopped_cooperatively(env, monkeypatch):
    from occiplab_api.services.model_export_service import service_for

    client, c = env
    export_id = _start(client)
    _backdate(c, export_id, 45)
    runs = c.services["runs"]
    snapshot = _dispatch(c, export_id)  # still QUEUED and old
    asyncio.run(runs.claim(JOB, export_id, "w1", 1))  # then a worker takes it
    assert asyncio.run(service_for(c)._expire(snapshot)) is False
    assert _dispatch(c, export_id).state.value == "CANCELLING"
    # it still counts as active until the worker acknowledges
    assert _post(client).status_code == 409
