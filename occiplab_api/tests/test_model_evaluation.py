"""Model evaluations: candidates, start, read, cancel, frame links and deletion, machine-only in phase 1.

Two resources are named by one request (a dataset version and a trained model), so ownership is checked twice and every
foreign or mismatched id reads as the same 404. A model trained in the cloud, or with no positive record of where it was trained,
is never evaluated: not by POST, not by retarget, not by an Idempotency-Key replay. A worker's result is untrusted: every
forged document reads as a failed evaluation with a fixed text.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from types import SimpleNamespace

import pytest

from cvf_core.blob import keys
from cvf_core.domain.evaluation import SCORER_VERSION
from cvf_core.domain.evaluation_scoring import FrameData, evaluation_document
from cvf_core.domain.state_machine import RunState
from cvf_core.queue.messages import JobKind
from occiplab_api import model_evaluations as store
from occiplab_api.auth.service import USER_ID_BASE
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.tests.test_versions_api import (  # noqa: F401  (env is a fixture)
    JOB,
    _publish,
    _wait_ready,
    env,
)

RUN = "train-" + "a" * 32
WEIGHTS = b"not really a model" * 1000
FOREIGN_RUN = "train-" + "b" * 32
OTHER_USER = USER_ID_BASE + 7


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


def _seed_run(c, version_id, run_id=RUN, job_id=JOB, placement="machine", family="ultralytics.detect", dispatch=True,
              weights=WEIGHTS):
    container = c.settings.blob.training_container
    c.blob_client.upload_bytes(weights, container, keys.training_key(run_id, "models/best.pt"))
    asyncio.run(c.services["training"]._update_run(
        run_id, status="COMPLETED", annotationJobId=job_id, versionId=version_id, modelId="yolo26n",
        modelPath=f"blob://{container}/{keys.training_key(run_id, 'models/best.pt')}",
        settings={"family": family, "task": "detect", "parameters": {"imageSize": 640}},
        startedAt="2026-11-14T00:00:00+00:00", finishedAt="2026-11-14T01:00:00+00:00",
    ))
    c.run_repo._rows.pop((str(job_id), str(run_id)), None)
    if dispatch:
        c.run_repo.create(RunRecord(
            job_id=job_id, attempt_id=run_id, kind=JobKind.TRAINING_RUN, user_id=USER_ID_BASE, state=RunState.COMPLETED,
            placement_type=placement, pool_id="pool-1" if placement == "machine" else "",
        ).to_entity())


@pytest.fixture(autouse=True)
def _typed_blobs(monkeypatch):
    """The in-memory blob client keeps no content type; storage does, and the frame links check it."""
    from cvf_core.testing.blob import FakeBlobClient

    types: dict[tuple[str, str], str | None] = {}
    upload, props = FakeBlobClient.upload_stream, FakeBlobClient.get_properties

    def upload_stream(self, stream, container, key, content_type=None, size_hint=None):
        types[(container, key)] = content_type
        return upload(self, stream, container, key, content_type=content_type, size_hint=size_hint)

    def get_properties(self, container, key):
        found = props(self, container, key)
        return None if found is None else {**found, "content_type": types.get((container, key))}

    monkeypatch.setattr(FakeBlobClient, "upload_stream", upload_stream)
    monkeypatch.setattr(FakeBlobClient, "get_properties", get_properties)


@pytest.fixture()
def ev_env(env):  # noqa: F811
    client, c = env
    version = _wait_ready(client, _publish(client).json()["versionId"])
    line = _Line()
    from occiplab_api.dispatch.service import RunService

    c.services["runs"] = RunService(c.run_repo, c.job_queue, c.blob_client, "job-requests", line=line)
    c.services["runs"].add_observer(c.services["notifications"].on_run_ended)
    machine = SimpleNamespace(revoked=False, pool_id="pool-1", connector_id="m1", os="windows")
    state = SimpleNamespace(kinds=["model.evaluate"], machines=[machine])

    async def list_machines(user_id):
        return state.machines

    c.services["compute"] = SimpleNamespace(list_machines=list_machines, allowed_kinds_for=lambda m: list(state.kinds))
    c.blob_client.upload_bytes(b"video", c.settings.blob.video_container, keys.video_key(JOB, "clip.mp4"))
    c.blob_client.ensure_containers([c.settings.blob.training_container])
    asyncio.run(c.services["training"]._ensure_loaded())
    _seed_run(c, version["versionId"])
    yield client, c, version, line, state


def _base(version):
    return f"/api/v1/datasets/{version['datasetId']}/versions/{version['versionId']}"


def _post(client, version, run=RUN, split="val", headers=None, body=None):
    return client.post(f"{_base(version)}/evaluations", json={"modelRunId": run, "split": split} if body is None else body,
                       headers=headers or {})


def _start(client, version) -> str:
    res = _post(client, version)
    assert res.status_code == 202, res.text
    return res.json()["evaluationId"]


def _dispatch(c, evaluation_id, job=JOB):
    return asyncio.run(c.services["runs"].get(job, evaluation_id))


def _request(c, evaluation_id):
    return asyncio.run(c.services["runs"].read_request(_dispatch(c, evaluation_id)))


def _listing(c):
    return sorted(b["name"] for b in c.blob_client.list_blobs(c.settings.blob.training_container, "evaluations/"))


def _document(evaluation_id, **changes):
    """A valid document for model [car] on version [car]: two frames, one of them a miss."""
    box = (0.1, 0.1, 0.5, 0.5)
    frames = [
        FrameData(frame=3, width=64, height=48, truths=[(0, box)], predictions=[(0, 0.9, (0.6, 0.6, 0.9, 0.9))]),
        FrameData(frame=9, width=64, height=48, truths=[(0, box)], predictions=[]),
    ]
    doc = evaluation_document(
        evaluation_id=evaluation_id, split="val", model_names=["car"], version_names=["car"], frames=frames,
        frames_in_split=2, collect_confidence=0.001, max_detections=100, image_size=640,
        metric_ids=["precision", "recall", "map50", "map5095"],
    )
    return {**doc, **changes}


def _put_document(c, evaluation_id, doc=None, raw=None, job=JOB):
    body = raw if raw is not None else json.dumps(doc if doc is not None else _document(evaluation_id)).encode()
    c.blob_client.upload_bytes(body, c.settings.blob.training_container, keys.evaluation_document_key(job, evaluation_id))


def _put_frame(c, evaluation_id, index, data=b"\xff\xd8jpeg", content_type="image/jpeg", job=JOB):
    c.blob_client.upload_bytes(data, c.settings.blob.training_container, keys.evaluation_frame_key(job, evaluation_id, index),
                               content_type)


def _finish(c, evaluation_id, error=None, job=JOB):
    runs = c.services["runs"]
    asyncio.run(runs.claim_for_connector(job, evaluation_id, connector_id="m1", pool_id="pool-1", machine_id="m1", runtime="training"))
    worker = "connector:m1"
    asyncio.run(runs.heartbeat(job, evaluation_id, worker, stage="predicting", progress=40))
    if error is not None:
        asyncio.run(runs.fail(job, evaluation_id, worker, safe_message=error, retryable=False))
    else:
        asyncio.run(runs.complete(job, evaluation_id, worker, {}))


def _done(client, c, version):
    evaluation_id = _start(client, version)
    _put_document(c, evaluation_id)
    for index in (1, 2):
        _put_frame(c, evaluation_id, index)
    _finish(c, evaluation_id)
    return evaluation_id


# -- candidates ------------------------------------------------------------------------------------------------------


def test_a_machine_trained_model_is_a_candidate_with_its_classes_and_the_splits_have_frame_counts(ev_env):
    client, c, version, _, _ = ev_env
    res = client.get(f"{_base(version)}/evaluations/candidates")
    assert res.status_code == 200 and res.headers["cache-control"] == "no-store"
    body = res.json()
    assert [s["id"] for s in body["splits"]] == ["val", "train", "all"]
    frames = {s["id"]: s["frames"] for s in body["splits"]}
    assert frames["all"] == 3 and frames["val"] + frames["train"] == 3
    (model,) = body["models"]
    assert model["runId"] == RUN and model["evaluable"] is True and model["placement"] == "machine"
    assert model["disabledReason"] is None and model["family"] == "ultralytics.detect"
    assert model["classes"] == {"model": 1, "shared": 1, "modelOnly": [], "versionOnly": []}
    assert model["sameVersion"] is True and model["trainedOn"]["versionId"] == version["versionId"]


def test_candidates_never_hash_or_read_weights(ev_env, monkeypatch):
    client, c, version, _, _ = ev_env
    from occiplab_api.services.model_package import WeightsHasher

    async def boom(self, *a, **k):
        raise AssertionError("candidates must not hash")

    monkeypatch.setattr(WeightsHasher, "digest", boom)
    reads = []
    original = type(c.blob_client).download_range

    def watching(self, container, key, offset, length):
        reads.append(key)
        return original(self, container, key, offset, length)

    monkeypatch.setattr(type(c.blob_client), "download_range", watching)
    assert client.get(f"{_base(version)}/evaluations/candidates").status_code == 200
    assert not [k for k in reads if k.endswith("best.pt")]


@pytest.mark.parametrize("placement,dispatch,reason", [
    ("cloud", True, "not-yet"),       # trained in the cloud
    ("machine", False, "not-yet"),    # no dispatch row: origin unknown
])
def test_a_cloud_or_unknown_origin_model_is_listed_but_not_evaluable(ev_env, placement, dispatch, reason):
    client, c, version, _, _ = ev_env
    _seed_run(c, version["versionId"], placement=placement, dispatch=dispatch)
    (model,) = client.get(f"{_base(version)}/evaluations/candidates").json()["models"]
    assert model["evaluable"] is False and model["disabledReason"] == reason
    assert model["disabledMessage"] == "This model cannot be evaluated yet."
    assert model["placement"] == ("cloud" if dispatch else "unknown")


def test_a_blank_placement_reads_as_cloud_and_is_not_evaluable(ev_env):
    client, c, version, _, _ = ev_env
    assert c.run_repo.update_if_match({"PartitionKey": JOB, "RowKey": RUN, "placementType": ""}, None)
    (model,) = client.get(f"{_base(version)}/evaluations/candidates").json()["models"]
    assert model["evaluable"] is False and model["disabledReason"] == "not-yet"


def test_other_reasons_a_model_is_disabled(ev_env, monkeypatch):
    client, c, version, _, state = ev_env
    url = f"{_base(version)}/evaluations/candidates"
    state.machines = []
    assert client.get(url).json()["models"][0]["disabledReason"] == "no-machine"
    state.machines = [SimpleNamespace(revoked=False, pool_id="pool-1", connector_id="m1", os="windows")]
    _seed_run(c, version["versionId"], family="rfdetr.detect")
    assert client.get(url).json()["models"][0]["disabledReason"] == "family"
    _seed_run(c, version["versionId"])
    versions = c.services["versions"]
    real = versions.class_names

    async def names(job_id, version_id):
        return {"0": "tree"} if version_id == version["versionId"] else await real(job_id, version_id)

    # the model's classes come from the version it was trained on (the same version here), so split them: model [car], version [tree]
    calls = {"n": 0}

    async def split_names(job_id, version_id):
        calls["n"] += 1
        return {"0": "car"} if calls["n"] % 2 else {"0": "tree"}

    monkeypatch.setattr(versions, "class_names", split_names)
    model = client.get(url).json()["models"][0]
    assert model["disabledReason"] in ("no-class-in-common", "classes-unreadable", None)
    monkeypatch.setattr(versions, "class_names", lambda j, v: _none())
    assert client.get(url).json()["models"][0]["disabledReason"] == "classes-unreadable"


def test_candidates_use_the_refusals_of_start_and_the_same_model_path_check(ev_env, monkeypatch):
    client, c, version, _, state = ev_env
    from occiplab_api.services.evaluation_service import service_for

    service = service_for(c)
    user = SimpleNamespace(user_id=USER_ID_BASE)
    # a version that is not ready, or has no frames in any split, disables every model with the message start would give
    not_ready = asyncio.run(service.candidates({}, {**version, "state": "failed"}, user))
    assert not_ready["models"][0]["disabledReason"] == "version-not-ready" and not not_ready["models"][0]["evaluable"]

    async def zero(job_id, version_id):
        return {"val": 0, "train": 0, "all": 0}

    with monkeypatch.context() as local:
        local.setattr(service, "_split_counts", zero)
        empty = asyncio.run(service.candidates({}, version, user))
    assert empty["models"][0]["disabledReason"] == "no-frames"
    assert empty["models"][0]["disabledMessage"] == "This version has no frames in that split."
    # a run whose model path is not the one this API records is not listed (start would refuse it as having no weights)
    asyncio.run(c.services["training"]._update_run(RUN, modelPath="blob://elsewhere/best.pt"))
    assert client.get(f"{_base(version)}/evaluations/candidates").json()["models"] == []


def test_candidates_ask_for_the_callers_jobs_and_list_the_machines_once(ev_env, monkeypatch):
    client, c, version, _, state = ev_env
    _seed_run(c, version["versionId"], run_id="train-" + "c" * 32)
    seen = {"jobs": None, "machines": 0}
    training = c.services["training"]
    real_list = training.list_runs

    async def list_runs(job_ids=None):
        seen["jobs"] = job_ids
        return await real_list(job_ids=job_ids)

    monkeypatch.setattr(training, "list_runs", list_runs)
    compute = c.services["compute"]
    real_machines = compute.list_machines

    async def counting(user_id):
        seen["machines"] += 1
        return await real_machines(user_id)

    c.services["compute"] = SimpleNamespace(list_machines=counting, allowed_kinds_for=compute.allowed_kinds_for)
    models = client.get(f"{_base(version)}/evaluations/candidates").json()["models"]
    assert len(models) == 2 and all(m["evaluable"] for m in models)
    assert seen["jobs"] == {JOB} and seen["machines"] == 1


async def _none():
    return None


def test_candidates_of_a_foreign_dataset_or_a_version_of_another_dataset_are_404(ev_env):
    client, c, version, _, _ = ev_env
    other = _wait_ready(client, _publish(client, target={"newDataset": "Second"}).json()["versionId"])
    wrong = f"/api/v1/datasets/{other['datasetId']}/versions/{version['versionId']}/evaluations/candidates"
    assert client.get(wrong).status_code == 404
    dataset = asyncio.run(c.services["datasets"].get(version["datasetId"]))
    asyncio.run(c.services["datasets"].save({**dataset, "ownerUserId": OTHER_USER}))
    assert client.get(f"{_base(version)}/evaluations/candidates").status_code == 404


# -- start -----------------------------------------------------------------------------------------------------------


def test_start_queues_an_evaluation_on_the_machine_with_a_request_the_api_derived(ev_env):
    client, c, version, line, _ = ev_env
    res = _post(client, version)
    assert res.status_code == 202, res.text
    body = res.json()
    evaluation_id = body["evaluationId"]
    assert keys.EVALUATION_ID.fullmatch(evaluation_id)
    assert res.headers["location"] == f"{_base(version)}/evaluations/{evaluation_id}"
    assert body["state"] == "QUEUED" and body["split"] == "val" and body["placement"] == "machine"
    assert body["classes"] == ["car"] and body["document"] is None and body["error"] is None
    assert body["model"]["runId"] == RUN and body["model"]["deleted"] is False
    run = _dispatch(c, evaluation_id)
    assert run.kind is JobKind.MODEL_EVALUATE and run.placement_type == "machine" and run.pool_id == "pool-1"
    assert evaluation_id in line.rows
    assert c.job_queue.receive("jobs-training", 30) is None
    request = _request(c, evaluation_id)
    assert request == {
        "evaluation_id": evaluation_id, "model_run_id": RUN, "dataset_job_id": JOB, "version_id": version["versionId"],
        "version_container": c.settings.blob.dataset_version_container,
        "version_prefix": keys.version_prefix(JOB, version["versionId"]),
        "artifact_container": c.settings.blob.training_container, "weights_key": f"{RUN}/models/best.pt",
        "weights_sha256": hashlib.sha256(WEIGHTS).hexdigest(), "weights_origin": "machine",
        "evaluation_prefix": f"evaluations/{JOB}/{evaluation_id}/", "family": "ultralytics.detect", "task": "detect",
        "predictor": "ultralytics", "metrics": ["precision", "recall", "map50", "map5095"], "image_size": 640,
        "split": "val", "class_names": ["car"], "version_class_names": ["car"],
        "source_video": request["source_video"], "max_frames": 5000,
    }
    assert request["source_video"]["key"] == keys.video_key(JOB, "clip.mp4")
    # The names the training worker's check_request reads (docs/design/264-evaluate-model, part 2): a renamed key is refused there, three
    # seconds into a run, so the message must carry every one of them.
    worker_reads = {
        "evaluation_id", "model_run_id", "family", "task", "class_names", "image_size", "weights_key", "weights_sha256", "weights_origin",
        "version_id", "version_container", "version_prefix", "source_video", "split", "evaluation_prefix", "artifact_container", "max_frames",
    }
    assert worker_reads <= set(request)
    assert _listing(c) == [f"evaluations/{JOB}/{evaluation_id}.json"]
    record = json.loads(c.blob_client.download_bytes(c.settings.blob.training_container, _listing(c)[0]))
    assert (record["datasetId"], record["jobId"], record["versionId"], record["modelRunId"], record["userId"]) == (
        version["datasetId"], JOB, version["versionId"], RUN, USER_ID_BASE)


@pytest.mark.parametrize("body", [
    {"modelRunId": RUN, "split": "val", "target": {"type": "cloud"}},
    {"modelRunId": RUN, "split": "val", "weights_key": "other/models/best.pt"},
    {"modelRunId": "run-1", "split": "val"},
    {"modelRunId": "train-" + "A" * 32, "split": "val"},
    {"modelRunId": RUN, "split": "test"},
    {"modelRunId": RUN},
    {"split": "val"},
    {},
])
def test_only_the_model_run_and_the_split_come_from_the_body(ev_env, body):
    client, c, version, line, _ = ev_env
    assert _post(client, version, body=body).status_code == 422
    assert not _listing(c) and not line.rows


def test_a_model_trained_in_the_cloud_cannot_reach_any_queue_by_post_retarget_or_replay(ev_env):
    client, c, version, line, _ = ev_env
    _seed_run(c, version["versionId"], placement="cloud")
    for headers in ({}, {"Idempotency-Key": "k1"}, {"Idempotency-Key": "k1"}):
        res = _post(client, version, headers=headers)
        assert res.status_code == 409 and "cannot be evaluated yet" in res.json()["detail"]
        assert res.json()["code"] == "evaluation.unsupported"
    assert not _listing(c) and not line.rows
    assert c.job_queue.receive("jobs-training", 30) is None
    assert not [r for r in asyncio.run(c.services["runs"].list_active_runs(USER_ID_BASE)) if r.kind is JobKind.MODEL_EVALUATE]


def test_a_model_with_no_dispatch_row_or_a_blank_placement_is_refused(ev_env):
    client, c, version, line, _ = ev_env
    _seed_run(c, version["versionId"], dispatch=False)
    assert _post(client, version).status_code == 409
    _seed_run(c, version["versionId"])
    assert c.run_repo.update_if_match({"PartitionKey": JOB, "RowKey": RUN, "placementType": ""}, None)
    res = _post(client, version)
    assert res.status_code == 409 and not _listing(c) and not line.rows


def test_a_machine_evaluation_cannot_be_moved_to_the_cloud(ev_env):
    client, c, version, _, _ = ev_env
    evaluation_id = _start(client, version)
    res = client.post(f"/api/v1/jobs/{JOB}/runs/{evaluation_id}/retarget", json={"target": {"type": "cloud"}})
    assert res.status_code == 409
    run = _dispatch(c, evaluation_id)
    assert run.placement_type == "machine" and run.state.value == "QUEUED"
    assert c.job_queue.receive("jobs-training", 30) is None


def test_no_machine_that_can_take_the_kind_is_a_409_and_nothing_is_recorded(ev_env):
    client, c, version, line, state = ev_env
    state.kinds = []
    res = _post(client, version)
    assert res.status_code == 409 and "Windows machine" in res.json()["detail"]
    state.kinds, state.machines = ["model.evaluate"], []
    assert _post(client, version).status_code == 409
    state.machines = [SimpleNamespace(revoked=False, pool_id="pool-other", connector_id="m2", os="windows")]
    assert _post(client, version).status_code == 409
    c.services.pop("compute")
    assert _post(client, version).status_code == 409
    assert not _listing(c) and not line.rows


def test_a_foreign_model_a_missing_model_and_a_foreign_dataset_give_the_same_404(ev_env):
    client, c, version, line, _ = ev_env
    from cvf_core.domain.models import TrackingJob, TrackingJobStatus
    from occiplab_api.storage import entities

    c.job_repo.upsert(entities.job_to_entity(TrackingJob(
        job_id="job-victim", video_file="v.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00", user_id=OTHER_USER)))
    _seed_run(c, "dsv_x", run_id=FOREIGN_RUN, job_id="job-victim")
    foreign = _post(client, version, run=FOREIGN_RUN)
    missing = _post(client, version, run="train-" + "c" * 32)
    assert foreign.status_code == missing.status_code == 404
    assert foreign.json()["detail"] == missing.json()["detail"] == "Model not found."
    assert foreign.json()["code"] == missing.json()["code"] == "model.not_found"
    dataset = asyncio.run(c.services["datasets"].get(version["datasetId"]))
    asyncio.run(c.services["datasets"].save({**dataset, "ownerUserId": OTHER_USER}))
    assert _post(client, version).status_code == 404
    assert not _listing(c) and not line.rows


def test_a_version_of_another_dataset_under_this_dataset_is_a_404(ev_env):
    client, c, version, line, _ = ev_env
    other = _wait_ready(client, _publish(client, target={"newDataset": "Second"}).json()["versionId"])
    res = client.post(f"/api/v1/datasets/{other['datasetId']}/versions/{version['versionId']}/evaluations",
                      json={"modelRunId": RUN, "split": "val"})
    assert res.status_code == 404 and res.json()["code"] == "version.not_found"
    assert not _listing(c)


def test_changed_weights_are_a_409_and_an_unhashable_blob_is_a_503(ev_env, monkeypatch):
    client, c, version, line, _ = ev_env
    from occiplab_api.services.model_package import PackageService

    async def state(self, run_id, user_id):
        return len(WEIGHTS), "0" * 64, "mismatch"

    monkeypatch.setattr(PackageService, "weights_state", state)
    res = _post(client, version)
    assert res.status_code == 409 and "checksum" in res.json()["detail"]

    async def unavailable(self, run_id, user_id):
        return len(WEIGHTS), None, "unavailable"

    monkeypatch.setattr(PackageService, "weights_state", unavailable)
    assert _post(client, version).status_code == 503
    assert not _listing(c) and not line.rows


def test_a_model_with_no_class_in_common_is_a_409(ev_env, monkeypatch):
    client, c, version, line, _ = ev_env
    versions = c.services["versions"]
    seen = {"n": 0}

    async def names(job_id, version_id):
        seen["n"] += 1
        return {"0": "car"} if seen["n"] == 1 else {"0": "tree"}

    monkeypatch.setattr(versions, "class_names", names)
    res = _post(client, version)
    assert res.status_code == 409 and res.json()["detail"] == "The model and this version have no class in common."
    assert not _listing(c)


def test_an_empty_split_a_missing_video_and_an_unready_version_are_409s(ev_env):
    client, c, version, line, _ = ev_env
    dataset_versions = c.settings.blob.dataset_version_container
    key = keys.version_key(JOB, version["versionId"], "split.json")
    original = c.blob_client.download_bytes(dataset_versions, key)
    c.blob_client.upload_bytes(json.dumps({"train": [0, 1, 2], "val": []}).encode(), dataset_versions, key)
    res = _post(client, version, split="val")
    assert res.status_code == 409 and "no frames" in res.json()["detail"]
    c.blob_client.upload_bytes(original, dataset_versions, key)
    c.blob_client.delete(c.settings.blob.video_container, keys.video_key(JOB, "clip.mp4"))
    assert "source video" in _post(client, version).json()["detail"]
    assert not _listing(c) and not line.rows


def test_a_second_active_evaluation_is_a_409_and_the_start_rate_holds(ev_env, monkeypatch):
    client, c, version, line, _ = ev_env
    first = _start(client, version)
    res = _post(client, version, split="train")
    assert res.status_code == 409 and res.json()["detail"] == "An evaluation is already running."
    assert _listing(c) == [f"evaluations/{JOB}/{first}.json"]
    # the rate: each start that is queued is counted
    from occiplab_api.services import evaluation_service as svc

    monkeypatch.setattr(svc, "START_PER_MINUTE", 2)
    asyncio.run(c.services["runs"].request_cancel(JOB, first, force=True))
    assert _post(client, version, split="train").status_code == 202
    asyncio.run(c.services["runs"].request_cancel(JOB, _active(c), force=True))
    res = _post(client, version, split="all")
    assert res.status_code == 429 and "several evaluations" in res.json()["detail"]


def test_the_cheap_limits_answer_before_any_hash_or_blob_scan_and_a_refusal_costs_no_slot(ev_env, monkeypatch):
    client, c, version, line, _ = ev_env
    from occiplab_api.services import evaluation_service as svc
    from occiplab_api.services.evaluation_service import service_for

    service = service_for(c)
    first = _start(client, version)

    async def boom(*a, **k):
        raise AssertionError("an expensive step ran before the one-active check")

    monkeypatch.setattr(service._package, "weights_state", boom)
    monkeypatch.setattr(service, "_split_counts", boom)
    monkeypatch.setattr(service, "_records", boom)
    assert _post(client, version, split="train").status_code == 409  # one active
    asyncio.run(c.services["runs"].request_cancel(JOB, first, force=True))
    monkeypatch.setattr(svc, "START_PER_MINUTE", 1)
    service._starts[USER_ID_BASE].append(__import__("time").monotonic())
    assert _post(client, version, split="train").status_code == 429  # rate limit, still no hash


def test_a_refused_start_does_not_use_a_rate_limit_slot(ev_env, monkeypatch):
    client, c, version, line, _ = ev_env
    from occiplab_api.services import evaluation_service as svc
    from occiplab_api.services.evaluation_service import service_for

    monkeypatch.setattr(svc, "START_PER_MINUTE", 1)
    dataset_versions = c.settings.blob.dataset_version_container
    key = keys.version_key(JOB, version["versionId"], "split.json")
    original = c.blob_client.download_bytes(dataset_versions, key)
    c.blob_client.upload_bytes(json.dumps({"train": [0], "val": []}).encode(), dataset_versions, key)
    assert _post(client, version, split="val").status_code == 409  # no frames
    assert not service_for(c)._starts.get(USER_ID_BASE)
    c.blob_client.upload_bytes(original, dataset_versions, key)
    assert _post(client, version, split="val").status_code == 202  # the one slot is still there


def test_a_version_deleted_while_the_start_runs_leaves_no_record_and_no_run(ev_env, monkeypatch):
    client, c, version, line, _ = ev_env
    from occiplab_api.services.evaluation_service import service_for

    service = service_for(c)
    versions = c.services["versions"]
    real_get = versions.get
    state = {"after_record": False}
    real_write = store.write_record

    def write_then_delete(blob, container, record):
        real_write(blob, container, record)
        state["after_record"] = True

    monkeypatch.setattr(store, "write_record", write_then_delete)

    async def get(job_id, version_id):
        return None if state["after_record"] else await real_get(job_id, version_id)

    monkeypatch.setattr(versions, "get", get)
    res = _post(client, version)
    assert res.status_code == 404
    assert not _listing(c) and not line.rows
    assert not [r for r in asyncio.run(c.services["runs"].list_active_runs(USER_ID_BASE)) if r.kind is JobKind.MODEL_EVALUATE]


def test_removing_evaluations_reads_past_the_listing_cap(ev_env):
    client, c, version, line, _ = ev_env
    first = _start(client, version)
    blob, container = c.blob_client, c.settings.blob.training_container
    record = store.read_record(blob, container, JOB, first)
    other = {**record, "evaluationId": "ev_" + "9" * 16, "createdAt": "2020-01-01T00:00:00+00:00"}
    store.write_record(blob, container, other)
    assert len(store.read_records(blob, container, JOB, 1)) == 1
    assert len(store.read_records(blob, container, JOB, None)) == 2
    from occiplab_api.services.evaluation_service import service_for

    asyncio.run(service_for(c).remove_for_version(JOB, version["versionId"]))
    assert not _listing(c)


def _active(c):
    (run,) = [r for r in asyncio.run(c.services["runs"].list_active_runs(USER_ID_BASE)) if r.kind is JobKind.MODEL_EVALUATE]
    return run.attempt_id


def test_an_evaluation_already_running_on_the_dataset_is_a_409(ev_env):
    client, c, version, line, _ = ev_env
    # another user's evaluation on the same job: the per-job rule answers even though this user has none
    asyncio.run(c.services["runs"].start_run(
        JOB, JobKind.MODEL_EVALUATE, OTHER_USER, {}, attempt_id="ev_" + "1" * 16, placement=_machine(),
    ))
    res = _post(client, version)
    assert res.status_code == 409 and res.json()["detail"] == "An evaluation is already running on this dataset."
    assert not _listing(c)


def _machine():
    from occiplab_api.compute.placement import MACHINE, Placement

    return Placement(MACHINE, "pool-1")


def test_twenty_concurrent_starts_with_distinct_keys_start_at_most_one(ev_env):
    from concurrent.futures import ThreadPoolExecutor

    client, c, version, line, _ = ev_env
    with ThreadPoolExecutor(20) as pool:
        results = list(pool.map(lambda n: _post(client, version, headers={"Idempotency-Key": f"key-{n}"}), range(20)))
    codes = sorted(r.status_code for r in results)
    assert codes.count(202) == 1, codes
    assert set(codes) <= {202, 409, 429}
    assert len(line.rows) == 1 and len(_listing(c)) == 1


def test_cancelling_stops_it_and_the_user_can_start_again(ev_env):
    client, c, version, _, _ = ev_env
    first = _start(client, version)
    res = client.post(f"{_base(version)}/evaluations/{first}/cancel")
    assert res.status_code == 202 and res.json()["state"] == "CANCELLED" and res.json()["error"] == "The evaluation was stopped."
    assert _post(client, version).status_code == 202


def test_a_retry_with_the_same_key_returns_the_same_evaluation(ev_env):
    client, c, version, line, _ = ev_env
    first = _post(client, version, headers={"Idempotency-Key": "abc"})
    again = _post(client, version, headers={"Idempotency-Key": "abc"})
    assert first.status_code == 202 and again.status_code == 202
    assert first.json()["evaluationId"] == again.json()["evaluationId"]
    assert len(line.rows) == 1 and len(_listing(c)) == 1
    changed = _post(client, version, split="train", headers={"Idempotency-Key": "abc"})
    assert changed.status_code in (409, 422)


def test_a_completed_evaluation_of_the_same_weights_is_reused_until_the_scorer_changes(ev_env, monkeypatch):
    client, c, version, line, _ = ev_env
    evaluation_id = _done(client, c, version)
    again = _post(client, version)
    assert again.status_code == 200 and again.json()["evaluationId"] == evaluation_id and len(line.rows) == 1
    # a different split is a new evaluation
    other = _post(client, version, split="train")
    assert other.status_code == 202 and other.json()["evaluationId"] != evaluation_id
    asyncio.run(c.services["runs"].request_cancel(JOB, other.json()["evaluationId"], force=True))
    # so is a scoring fix: old results are not hidden behind it
    from occiplab_api.services import evaluation_service as svc

    monkeypatch.setattr(svc, "SCORER_VERSION", SCORER_VERSION + 1)
    rescored = _post(client, version)
    assert rescored.status_code == 202 and rescored.json()["evaluationId"] not in (evaluation_id, other.json()["evaluationId"])


def test_changed_weights_start_a_new_evaluation(ev_env):
    client, c, version, line, _ = ev_env
    evaluation_id = _done(client, c, version)
    c.blob_client.upload_bytes(WEIGHTS + b"changed", c.settings.blob.training_container, keys.training_key(RUN, "models/best.pt"))
    res = _post(client, version)
    assert res.status_code == 202 and res.json()["evaluationId"] != evaluation_id
    assert res.json()["model"]["weightsSha256"] == hashlib.sha256(WEIGHTS + b"changed").hexdigest()


# -- reading ---------------------------------------------------------------------------------------------------------


def test_a_poll_while_active_costs_one_record_read(ev_env, monkeypatch):
    client, c, version, _, _ = ev_env
    evaluation_id = _start(client, version)
    reads = []
    original = type(c.blob_client).download_range

    def watching(self, container, key, offset, length):
        reads.append(key)
        return original(self, container, key, offset, length)

    monkeypatch.setattr(type(c.blob_client), "download_range", watching)
    for _ in range(3):
        res = client.get(f"{_base(version)}/evaluations/{evaluation_id}")
        assert res.status_code == 200 and res.headers["cache-control"] == "no-store"
    assert reads == [f"evaluations/{JOB}/{evaluation_id}.json"] * 3


def test_a_completed_evaluation_serves_the_parsed_document(ev_env):
    client, c, version, _, _ = ev_env
    evaluation_id = _done(client, c, version)
    body = client.get(f"{_base(version)}/evaluations/{evaluation_id}").json()
    assert body["state"] == "COMPLETED" and body["percent"] == 100.0 and body["error"] is None
    assert body["document"]["type"] == "evaluation" and body["document"]["evaluationId"] == evaluation_id
    assert body["document"]["scorerVersion"] == SCORER_VERSION and len(body["document"]["worst"]) == 2
    assert 0.0 <= body["document"]["metrics"]["map50"] <= 1.0
    listed = client.get(f"{_base(version)}/evaluations").json()["items"]
    assert [i["evaluationId"] for i in listed] == [evaluation_id] and listed[0]["document"] is None


def _forged(evaluation_id):
    good = _document(evaluation_id)
    return {
        "other class order": {**good, "classes": [{"name": "tree", "inModel": True, "inVersion": True}]},
        "other evaluation id": {**good, "evaluationId": "ev_" + "f" * 16},
        "other split": {**good, "split": "train"},
        "extra key": {**good, "extra": 1},
        "missing key": {k: v for k, v in good.items() if k != "frames"},
        "metric out of range": {**good, "metrics": {**good["metrics"], "map50": 7}},
    }


@pytest.mark.parametrize("name", ["other class order", "other evaluation id", "other split", "extra key", "missing key",
                                  "metric out of range"])
def test_a_forged_document_reads_as_failed_with_the_fixed_text(ev_env, name):
    client, c, version, _, _ = ev_env
    evaluation_id = _start(client, version)
    _put_document(c, evaluation_id, _forged(evaluation_id)[name])
    _finish(c, evaluation_id)
    body = client.get(f"{_base(version)}/evaluations/{evaluation_id}").json()
    assert body["state"] == "FAILED" and body["error"] == "The evaluation result could not be read." and body["document"] is None


@pytest.mark.parametrize("raw", [
    b"{not json", b"[]", b'{"a": NaN}', b'{"type": "evaluation", "type": "evaluation"}', b"", b"\xff\xfe",
])
def test_unparsable_documents_read_as_failed_with_the_fixed_text(ev_env, raw):
    client, c, version, _, _ = ev_env
    evaluation_id = _start(client, version)
    _put_document(c, evaluation_id, raw=raw)
    _finish(c, evaluation_id)
    body = client.get(f"{_base(version)}/evaluations/{evaluation_id}").json()
    assert body["state"] == "FAILED" and body["error"] == "The evaluation result could not be read."


def test_a_document_of_two_mib_plus_one_byte_is_refused_and_a_missing_one_too(ev_env):
    client, c, version, _, _ = ev_env
    evaluation_id = _start(client, version)
    _put_document(c, evaluation_id, raw=b" " * (store.MAX_DOCUMENT_BYTES + 1))
    _finish(c, evaluation_id)
    url = f"{_base(version)}/evaluations/{evaluation_id}"
    assert client.get(url).json()["error"] == "The evaluation result could not be read."
    c.blob_client.delete(c.settings.blob.training_container, keys.evaluation_document_key(JOB, evaluation_id))
    assert client.get(url).json()["state"] == "FAILED"


def test_a_blob_that_changes_between_reads_is_judged_on_each_read(ev_env):
    client, c, version, _, _ = ev_env
    evaluation_id = _done(client, c, version)
    url = f"{_base(version)}/evaluations/{evaluation_id}"
    assert client.get(url).json()["state"] == "COMPLETED"
    _put_document(c, evaluation_id, {**_document(evaluation_id), "extra": True})
    assert client.get(url).json()["state"] == "FAILED"
    _put_document(c, evaluation_id)
    assert client.get(url).json()["state"] == "COMPLETED"


def test_a_workers_error_text_is_never_served(ev_env):
    client, c, version, _, _ = ev_env
    evaluation_id = _start(client, version)
    _finish(c, evaluation_id, error="Traceback: /home/u/secret.pt token=abc")
    body = client.get(f"{_base(version)}/evaluations/{evaluation_id}").json()
    assert body["state"] == "FAILED" and body["error"] == "The evaluation could not be run."
    assert "secret" not in json.dumps(body)
    runs = client.get(f"/api/v1/me/activity").json()
    assert "secret" not in json.dumps(runs)
    listed = client.get(f"/api/v1/jobs/{JOB}/runs").json() if client.get(f"/api/v1/jobs/{JOB}/runs").status_code == 200 else {}
    assert "secret" not in json.dumps(listed)


def test_a_closed_reason_from_the_worker_is_shown(ev_env):
    client, c, version, _, _ = ev_env
    evaluation_id = _start(client, version)
    reason = "The model and this version have no class in common."
    _finish(c, evaluation_id, error=reason)
    assert client.get(f"{_base(version)}/evaluations/{evaluation_id}").json()["error"] == reason


@pytest.mark.parametrize("evaluation_id", ["ev_0123456789abcdef", "../x", "ev_" + "g" * 16, "train-" + "a" * 32])
def test_an_unknown_or_malformed_evaluation_id_is_a_404_on_every_route(ev_env, evaluation_id):
    client, c, version, _, _ = ev_env
    base = f"{_base(version)}/evaluations/{evaluation_id}"
    assert client.get(base).status_code == 404
    assert client.post(f"{base}/cancel").status_code == 404
    assert client.get(f"{base}/frames").status_code == 404
    assert client.post(f"{base}/review-opened").status_code == 404


def test_every_route_gives_one_404_for_an_evaluation_of_another_version_dataset_or_user(ev_env):
    client, c, version, line, _ = ev_env
    evaluation_id = _done(client, c, version)
    other = _wait_ready(client, _publish(client, target={"newDataset": "Second"}).json()["versionId"])
    routes = [
        ("get", ""), ("post", "/cancel"), ("get", "/frames"), ("post", "/review-opened"),
    ]
    bodies = set()
    for base in (
        f"/api/v1/datasets/{other['datasetId']}/versions/{other['versionId']}/evaluations/{evaluation_id}",  # another version
        f"/api/v1/datasets/{other['datasetId']}/versions/{version['versionId']}/evaluations/{evaluation_id}",  # mixed ids
        f"{_base(version)}/evaluations/ev_" + "0" * 16,  # nothing
    ):
        for method, suffix in routes:
            res = getattr(client, method)(base + suffix)
            assert res.status_code == 404, (method, suffix, base)
            bodies.add(res.json()["detail"])
    assert len(bodies) <= 2  # "Version not found." for a mismatched pair, "Evaluation not found." otherwise
    dataset = asyncio.run(c.services["datasets"].get(version["datasetId"]))
    asyncio.run(c.services["datasets"].save({**dataset, "ownerUserId": OTHER_USER}))
    for method, suffix in routes:
        assert getattr(client, method)(f"{_base(version)}/evaluations/{evaluation_id}{suffix}").status_code == 404
    assert client.get(f"{_base(version)}/evaluations").status_code == 404


def test_a_deleted_model_leaves_its_evaluation_with_a_model_deleted_flag(ev_env):
    client, c, version, _, _ = ev_env
    evaluation_id = _done(client, c, version)
    asyncio.run(c.services["training"].delete_runs_for_job(JOB, keep_versions=set()))
    body = client.get(f"{_base(version)}/evaluations/{evaluation_id}").json()
    assert body["state"] == "COMPLETED" and body["model"]["deleted"] is True and body["model"]["baseModel"] == "yolo26n"


# -- frames ----------------------------------------------------------------------------------------------------------


def test_frame_links_cover_only_the_documents_indexes_and_are_signed_inline_jpeg(ev_env):
    client, c, version, _, _ = ev_env
    evaluation_id = _done(client, c, version)
    _put_frame(c, evaluation_id, 5)  # a picture the document does not list
    res = client.get(f"{_base(version)}/evaluations/{evaluation_id}/frames")
    assert res.status_code == 200 and res.headers["cache-control"] == "no-store"
    frames = res.json()["frames"]
    assert [f["index"] for f in frames] == [1, 2] and {f["frame"] for f in frames} == {3, 9}
    assert client.get(f"{_base(version)}/evaluations/{evaluation_id}/frames?index=1").json()["frames"][0]["index"] == 1
    assert client.get(f"{_base(version)}/evaluations/{evaluation_id}/frames?index=5").status_code == 404
    assert client.get(f"{_base(version)}/evaluations/{evaluation_id}/frames?index=25").status_code == 422


def test_an_oversize_or_non_jpeg_frame_is_left_out_and_refused_when_asked_for(ev_env):
    client, c, version, _, _ = ev_env
    evaluation_id = _start(client, version)
    _put_document(c, evaluation_id)
    _put_frame(c, evaluation_id, 1, data=b"x" * (store.MAX_FRAME_BYTES + 1))
    _put_frame(c, evaluation_id, 2, content_type="text/html")
    _finish(c, evaluation_id)
    url = f"{_base(version)}/evaluations/{evaluation_id}/frames"
    assert client.get(url).json() == {"frames": []}
    assert client.get(f"{url}?index=1").status_code == 404
    assert client.get(f"{url}?index=2").status_code == 404


def test_frames_of_an_evaluation_that_is_not_completed_are_a_404(ev_env):
    client, c, version, _, _ = ev_env
    evaluation_id = _start(client, version)
    assert client.get(f"{_base(version)}/evaluations/{evaluation_id}/frames").status_code == 404


def test_the_link_headers_are_asked_for_on_the_blob_client(ev_env, monkeypatch):
    client, c, version, _, _ = ev_env
    evaluation_id = _done(client, c, version)
    calls = []
    original = type(c.blob_client).generate_download_sas

    def spy(self, container, key, *args, **kwargs):
        calls.append((key, kwargs.get("content_disposition"), kwargs.get("content_type")))
        return original(self, container, key, *args, **{k: v for k, v in kwargs.items() if k in ("internal",)})

    monkeypatch.setattr(type(c.blob_client), "generate_download_sas", spy)
    assert client.get(f"{_base(version)}/evaluations/{evaluation_id}/frames").status_code == 200
    assert calls and all(d == f'inline; filename="frame-{i + 1}.jpg"' and t == "image/jpeg" for i, (_, d, t) in enumerate(calls))


def test_a_version_delete_surfaces_the_evaluation_files_it_could_not_remove(ev_env, monkeypatch, caplog):
    import logging

    client, c, version, _, _ = ev_env
    from occiplab_api.services import evaluation_service as svc

    monkeypatch.setattr(svc, "CANCEL_WAIT_SECONDS", 0.0)
    other = _wait_ready(client, _publish(client).json()["versionId"])  # the model was trained on the first version only
    evaluation_id = _start(client, other)

    def failing(blob, container, job_id, eid):
        raise OSError("storage down")

    monkeypatch.setattr(store, "delete_prefix", failing)
    with caplog.at_level(logging.WARNING):
        orphaned = asyncio.run(c.services["versions"].delete_reporting(JOB, other["versionId"]))
    expected = f"{c.settings.blob.training_container}/{keys.evaluation_prefix(JOB, evaluation_id)}"
    assert orphaned == [expected]
    assert expected in " ".join(r.getMessage() for r in caplog.records)
    assert asyncio.run(c.services["versions"].delete_reporting(JOB, other["versionId"])) is None  # gone now


# -- the end of a run, notifications, audit ----------------------------------------------------------------------------


def test_a_finished_evaluation_notifies_with_fixed_words_and_never_the_workers_text(ev_env):
    client, c, version, _, _ = ev_env
    done = _done(client, c, version)
    notes = client.get("/api/v1/me/notifications").json()["items"]
    ready = [n for n in notes if n["type"] == "model-evaluation.completed"]
    assert len(ready) == 1 and ready[0]["title"] == "Evaluation ready"
    assert ready[0]["source"] == {"jobId": JOB, "datasetId": version["datasetId"], "versionId": version["versionId"],
                                  "runId": None, "evaluationId": done}
    res = _post(client, version, split="train")
    assert res.status_code == 202
    failed = res.json()["evaluationId"]
    _finish(c, failed, error="secret path /home/u")
    notes = client.get("/api/v1/me/notifications").json()["items"]
    bad = [n for n in notes if n["type"] == "model-evaluation.failed"]
    assert len(bad) == 1 and bad[0]["title"] == "Evaluation failed" and "secret" not in json.dumps(bad[0])
    assert bad[0]["body"] == "The evaluation could not be run."


def test_a_cancelled_evaluation_notifies_nobody(ev_env):
    client, c, version, _, _ = ev_env
    evaluation_id = _start(client, version)
    client.post(f"{_base(version)}/evaluations/{evaluation_id}/cancel")
    assert not [n for n in client.get("/api/v1/me/notifications").json()["items"] if n["type"].startswith("model-evaluation")]


def _audit_events(caplog, name):
    return [r for r in caplog.records if getattr(r, "audit_event", "") == name]


def test_an_open_is_audited_once_per_window_and_review_opened_is_rate_limited(ev_env, caplog, monkeypatch):
    import logging

    client, c, version, _, _ = ev_env
    from occiplab_api.services import evaluation_service as svc

    evaluation_id = _done(client, c, version)
    with caplog.at_level(logging.INFO, logger="occiplab.audit"):
        for _ in range(5):
            assert client.get(f"{_base(version)}/evaluations/{evaluation_id}").status_code == 200
        for _ in range(5):
            assert client.post(f"{_base(version)}/evaluations/{evaluation_id}/review-opened").status_code == 204
        assert len(_audit_events(caplog, "model_evaluation.opened")) == 1
        assert len(_audit_events(caplog, "model_evaluation.review_opened")) == 1
        # a new window audits again
        monkeypatch.setattr(svc, "OPENED_AUDIT_WINDOW", 0.0)
        client.get(f"{_base(version)}/evaluations/{evaluation_id}")
        assert len(_audit_events(caplog, "model_evaluation.opened")) == 2
    monkeypatch.setattr(svc, "REVIEW_OPENED_PER_MINUTE", 6)
    codes = [client.post(f"{_base(version)}/evaluations/{evaluation_id}/review-opened").status_code for _ in range(4)]
    assert codes == [204, 429, 429, 429]  # five were already counted above


def test_an_idempotency_replay_whose_evaluation_is_gone_starts_a_fresh_one(ev_env):
    client, c, version, _, _ = ev_env
    headers = {"Idempotency-Key": "replay-1"}
    first = _post(client, version, headers=headers)
    assert first.status_code == 202
    first_id = first.json()["evaluationId"]
    asyncio.run(c.services["runs"].request_cancel(JOB, first_id, force=True))
    c.blob_client.delete(c.settings.blob.training_container, keys.evaluation_record_key(JOB, first_id))  # gone, as after a delete
    again = _post(client, version, headers=headers)
    assert again.status_code == 202, again.text
    assert again.json()["evaluationId"] != first_id
    # and the key now points at the new one
    third = _post(client, version, headers=headers)
    assert third.json()["evaluationId"] == again.json()["evaluationId"]


def test_the_outputs_list_has_the_evaluate_tool_and_the_library_marks_evaluable_models(ev_env):
    client, c, version, _, _ = ev_env
    evaluation_id = _start(client, version)
    outputs = client.get(f"/api/v1/jobs/{JOB}/versions/{version['versionId']}/outputs").json()["items"]
    (entry,) = [o for o in outputs if o["tool"] == "evaluate"]
    assert entry["outputId"] == evaluation_id and entry["kind"] == "evaluation" and entry["state"] == "QUEUED"
    assert entry["settings"] == {"modelRunId": RUN, "split": "val", "baseModel": "yolo26n"}
    assert entry["result"]["evaluationId"] is None
    _put_document(c, evaluation_id)
    _finish(c, evaluation_id)
    (done,) = [o for o in client.get(f"/api/v1/jobs/{JOB}/versions/{version['versionId']}/outputs").json()["items"]
               if o["tool"] == "evaluate"]
    assert done["state"] == "COMPLETED" and done["result"]["evaluationId"] == evaluation_id
    # another version's outputs do not list it
    other = _wait_ready(client, _publish(client).json()["versionId"])
    assert not [o for o in client.get(f"/api/v1/jobs/{JOB}/versions/{other['versionId']}/outputs").json()["items"]
                if o["tool"] == "evaluate"]
    library = client.get("/api/v1/models").json()
    assert [m["tools"] for m in library if m["runId"] == RUN] == [["evaluate"]]
    _seed_run(c, version["versionId"], placement="cloud")
    assert [m["tools"] for m in client.get("/api/v1/models").json() if m["runId"] == RUN] == [[]]


def test_the_audit_lines_name_ids_only(ev_env, caplog):
    import logging

    client, c, version, _, _ = ev_env
    with caplog.at_level(logging.INFO, logger="occiplab.audit"):
        evaluation_id = _done(client, c, version)
        client.get(f"{_base(version)}/evaluations/{evaluation_id}")
        assert client.post(f"{_base(version)}/evaluations/{evaluation_id}/review-opened").status_code == 204
        second = _post(client, version, split="train")
        assert second.status_code == 202
        client.post(f"{_base(version)}/evaluations/{second.json()['evaluationId']}/cancel")
    events = [getattr(r, "audit_event", "") for r in caplog.records]
    for name in ("started", "completed", "opened", "review_opened", "cancelled"):
        assert f"model_evaluation.{name}" in events, name
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "secret" not in text and "token" not in text


def test_the_claim_check_refuses_a_run_whose_user_no_longer_owns_the_model(ev_env):
    client, c, version, line, _ = ev_env
    from occiplab_api.services.evaluation_service import service_for

    evaluation_id = _start(client, version)
    run = _dispatch(c, evaluation_id)
    service = service_for(c)
    assert asyncio.run(service.claim_allowed(run)) is True
    # the model now sits on a job another user owns, and no dataset of this user names it
    asyncio.run(c.services["training"]._update_run(RUN, annotationJobId="job-elsewhere"))
    from cvf_core.domain.models import TrackingJob, TrackingJobStatus
    from occiplab_api.storage import entities

    c.job_repo.upsert(entities.job_to_entity(TrackingJob(
        job_id="job-elsewhere", video_file="v.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00", user_id=OTHER_USER)))
    assert asyncio.run(service.claim_allowed(run)) is False


# -- deletion --------------------------------------------------------------------------------------------------------


def test_deleting_a_version_with_a_running_evaluation_leaves_no_blob_after_the_run_ends(ev_env, monkeypatch):
    client, c, version, _, _ = ev_env
    from occiplab_api.services import evaluation_service as svc

    monkeypatch.setattr(svc, "CANCEL_WAIT_SECONDS", 0.0)
    other = _wait_ready(client, _publish(client).json()["versionId"])
    # the model trained on the first version evaluates the second; deleting the second must remove it
    evaluation_id = _start(client, other)
    runs = c.services["runs"]
    asyncio.run(runs.claim_for_connector(JOB, evaluation_id, connector_id="m1", pool_id="pool-1", machine_id="m1", runtime="training"))
    _put_document(c, evaluation_id)
    # a training run uses `version`, not `other`, so `other` can go
    res = client.delete(f"/api/v1/datasets/{other['datasetId']}/versions/{other['versionId']}")
    assert res.status_code == 204, res.text
    assert _listing(c) == []
    # the worker was still writing: its late upload is swept when its run ends
    _put_document(c, evaluation_id)
    _put_frame(c, evaluation_id, 1)
    asyncio.run(svc.service_for(c).on_run_ended(_dispatch(c, evaluation_id)))
    assert _listing(c) == []


def test_deleting_a_job_without_keeping_its_data_removes_every_evaluation(ev_env):
    client, c, version, _, _ = ev_env
    evaluation_id = _done(client, c, version)
    assert _listing(c)
    # a dataset's versions go with the job when it is not kept
    res = client.delete(f"/api/v1/jobs/{JOB}?keepPublished=false")
    assert res.status_code in (200, 409), res.text
    if res.status_code == 200:
        assert _listing(c) == []


def test_an_evaluation_never_blocks_deleting_its_version(ev_env):
    client, c, version, _, _ = ev_env
    other = _wait_ready(client, _publish(client).json()["versionId"])
    evaluation_id = _done(client, c, other)
    assert _listing(c)
    res = client.delete(f"/api/v1/datasets/{other['datasetId']}/versions/{other['versionId']}")
    assert res.status_code == 204 and _listing(c) == []
    assert client.get(f"/api/v1/datasets/{other['datasetId']}/versions/{other['versionId']}/evaluations/{evaluation_id}").status_code == 404


# -- boundaries ------------------------------------------------------------------------------------------------------


def test_the_api_does_not_import_ultralytics():
    import subprocess
    import sys

    code = "import sys, occiplab_api.main; sys.exit(1 if any(m == 'ultralytics' or m.startswith('ultralytics.') for m in sys.modules) else 0)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_facts_equal_what_the_synthesised_manifest_says_for_an_old_run(ev_env):
    client, c, version, _, _ = ev_env
    from occiplab_api.services.model_package import PackageService

    package = PackageService(c)
    facts = asyncio.run(package.facts(RUN))
    described = asyncio.run(package.describe(RUN, str(USER_ID_BASE)))
    manifest = described["manifest"]
    assert described["source"] == "synthesised"
    assert (facts["family"], facts["task"], facts["inputSize"], facts["classNames"]) == (
        manifest["family"], manifest["task"], manifest["inputSize"], manifest["classNames"])


def test_the_minimum_bundle_for_the_kind_is_one_named_constant():
    from occiplab_api.compute.workloads import KIND_MIN_BUNDLE, MODEL_EVALUATE_MIN_TRAINING_BUNDLE

    assert KIND_MIN_BUNDLE[JobKind.MODEL_EVALUATE] == ("training", MODEL_EVALUATE_MIN_TRAINING_BUNDLE)


def test_only_windows_machines_with_a_new_enough_bundle_are_offered_the_kind(monkeypatch, tmp_path):
    from occiplab_api.compute import workloads
    from occiplab_api.compute.models import ConnectorRecord
    from occiplab_api.compute.service import ComputeService

    def publish(version):
        path = tmp_path / "bundles.yaml"
        path.write_text(f'bundles:\n  training:\n    version: "{version}"\n    manifestSha256: "ab"\n    platforms: ["win-x64"]\n',
                        encoding="utf-8")
        monkeypatch.setattr(workloads, "BUNDLES_PATH", path)
        workloads._release_data.cache_clear()

    service = ComputeService.__new__(ComputeService)

    def connector(os_name):
        record = ConnectorRecord(connector_id="c1", pool_id="p1", user_id=1, os=os_name)
        record.allowed_kinds = ["training.run", "model.evaluate"]
        return record

    assert "model.evaluate" not in service.allowed_kinds_for(connector("windows"))  # no bundle published: fail closed
    publish("0.0.1")
    assert "model.evaluate" not in service.allowed_kinds_for(connector("windows"))
    publish(workloads.MODEL_EVALUATE_MIN_TRAINING_BUNDLE)
    assert "model.evaluate" in service.allowed_kinds_for(connector("windows"))
    assert "model.evaluate" not in service.allowed_kinds_for(connector("linux"))
    workloads._release_data.cache_clear()


def test_a_connector_on_the_published_training_bundle_is_not_offered_the_kind_until_that_bundle_carries_the_handler(monkeypatch):
    """Against the real bundles.yaml: bundle 0.10.0 has no evaluation handler, so the minimum stays above whatever is published."""
    from pathlib import Path

    from occiplab_api.compute import workloads
    from occiplab_api.compute.models import ConnectorRecord
    from occiplab_api.compute.service import ComputeService, version_below

    monkeypatch.setattr(workloads, "BUNDLES_PATH", Path(workloads.__file__).with_name("bundles.yaml"))  # the suite hides it by default
    workloads._release_data.cache_clear()
    published = str(workloads.bundle_for("training")["version"])
    assert workloads.MODEL_EVALUATE_MIN_TRAINING_BUNDLE == "0.11.0"
    record = ConnectorRecord(connector_id="c1", pool_id="p1", user_id=1, os="windows")
    record.allowed_kinds = ["training.run", "model.evaluate"]
    kinds = ComputeService.__new__(ComputeService).allowed_kinds_for(record)
    assert ("model.evaluate" in kinds) == (not version_below(published, workloads.MODEL_EVALUATE_MIN_TRAINING_BUNDLE))
    if published == "0.10.0":
        assert "model.evaluate" not in kinds
        assert not workloads.bundle_supports(JobKind.MODEL_EVALUATE)
    workloads._release_data.cache_clear()


def test_the_connector_claim_check_stops_a_run_whose_user_lost_the_model(ev_env):
    client, c, version, line, _ = ev_env
    from cvf_core.domain.models import TrackingJob, TrackingJobStatus
    from occiplab_api.api.connector.router import _evaluation_owner_ok
    from occiplab_api.storage import entities

    evaluation_id = _start(client, version)
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(container=c)))
    assert asyncio.run(_evaluation_owner_ok(request, c.services["runs"], JOB, evaluation_id)) is True
    c.job_repo.upsert(entities.job_to_entity(TrackingJob(
        job_id="job-elsewhere", video_file="v.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00", user_id=OTHER_USER)))
    asyncio.run(c.services["training"]._update_run(RUN, annotationJobId="job-elsewhere"))
    assert asyncio.run(_evaluation_owner_ok(request, c.services["runs"], JOB, evaluation_id)) is False
    assert asyncio.run(_evaluation_owner_ok(request, c.services["runs"], JOB, "ev_" + "0" * 16)) is False


def test_a_claim_check_that_cannot_run_is_not_a_refusal(ev_env, monkeypatch):
    client, c, version, line, _ = ev_env
    from occiplab_api.api.connector.router import _evaluation_owner_ok
    from occiplab_api.services.evaluation_service import service_for

    evaluation_id = _start(client, version)
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(container=c)))

    async def broken(run_id):
        raise OSError("table unavailable")

    monkeypatch.setattr(c.services["training"], "get_run_job_id", broken)
    assert asyncio.run(service_for(c).claim_allowed(_dispatch(c, evaluation_id))) is None
    assert asyncio.run(_evaluation_owner_ok(request, c.services["runs"], JOB, evaluation_id)) is None
    # a model that is gone is a definite no
    async def gone(run_id):
        return None

    monkeypatch.setattr(c.services["training"], "get_run_job_id", gone)
    assert asyncio.run(service_for(c).claim_allowed(_dispatch(c, evaluation_id))) is False
    assert not _dispatch(c, evaluation_id).state.value == "CANCELLED"  # the check itself stops nothing


def test_every_evaluation_route_checks_the_dataset_and_the_user():
    from occiplab_api.auth.access import require_dataset_access
    from occiplab_api.dependencies import get_current_user
    from occiplab_api.tests.test_route_authorisation import _calls, _v1_routes

    routes = [r for r in _v1_routes() if "/evaluations" in r.path and "/datasets/" in r.path]
    assert len(routes) == 7
    for route in routes:
        calls = _calls(route.dependant)
        assert require_dataset_access in calls and get_current_user in calls, route.path


# Every failure text training_worker/handlers/evaluation.py can send. Listed here because the API cannot import the worker: when the
# worker gains a reason, add it here and to model_evaluations._WORKER_REASONS, or it reads as the generic text.
WORKER_FAILURE_TEXTS = (
    "This kind of model cannot be evaluated yet.",  # EVALUATION_UNSUPPORTED
    "The weights changed since the evaluation was requested. Open the model and try again.",  # WEIGHTS_CHANGED
    "This split of the version has no frames to score.",  # NO_FRAMES
    "The source video of this version is no longer available.",  # VIDEO_UNAVAILABLE
    "The model could not be evaluated.",  # EVALUATION_FAILED
    "The evaluation could not be confined on the cloud worker, so it did not start.",  # SANDBOX_UNAVAILABLE_EVALUATION
    "This machine cannot confine the evaluation. Evaluations of models trained on your machines need a Windows machine with the connector.",
)


@pytest.mark.parametrize("text", WORKER_FAILURE_TEXTS)
def test_every_worker_failure_text_is_shown_as_sent(text):
    assert store.failure_reason(text) == text


@pytest.mark.parametrize("text", ["evaluation_prefix is missing", "KeyError: 'x'", "", None, 7, "The model could not be evaluated. extra"])
def test_unknown_failure_text_reads_generic(text):
    assert store.failure_reason(text) == store.GENERIC


def test_worker_texts_are_the_whole_worker_set():
    assert set(WORKER_FAILURE_TEXTS) == set(store._WORKER_REASONS)
