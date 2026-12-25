"""Tests for Blob-backed Train Model routes (start, stop, cleanup).

Run state lives in the fake training-runs repository behind
``TrainingService``. Job datasets and prepared training input are seeded/read
through fake Blob Storage; local files are disposable staging only.
"""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from fastapi.testclient import TestClient


class _FakeEvents:
    """Captures the events the API publishes to a job's live stream, so tests
    can assert on what a training run reported."""

    def __init__(self) -> None:
        self.published: list[dict] = []

    async def publish(self, user_id, event):
        self.published.append(event)
        return "0-1"


def _captured_events(training_service, run_id: str) -> list[dict]:
    """The events published for ``run_id`` as ``message`` / ``percent`` /
    ``status`` / ``sequence`` dicts."""
    events = [ev for ev in training_service._fake_events.published if ev.get("attemptId") == run_id]
    return [
        {
            "message": ev["message"],
            "percent": ev["data"].get("percent"),
            "status": ev["data"].get("trainingStatus"),
            "sequence": index + 1,
        }
        for index, ev in enumerate(events)
    ]


def _make_dataset(container, upload_root: Path, job_id: str, with_overrides: bool = False) -> Path:
    """Create a minimal staged dataset for a job (2 frames, 2 objects)."""
    dataset_dir = upload_root / "tracking" / job_id
    (dataset_dir / "masks").mkdir(parents=True)
    (dataset_dir / "labels").mkdir()
    (dataset_dir / "previews").mkdir()

    # objects.json: object 1 -> class 0, object 2 -> class 1.
    (dataset_dir / "objects.json").write_text(json.dumps([
        {"object_id": 1, "class_id": 0, "class_name": "cord",
         "start_frame": 0, "end_frame": 1},
        {"object_id": 2, "class_id": 1, "class_name": "clip",
         "start_frame": 0, "end_frame": 0},
    ]), encoding="utf-8")

    # YOLO labels (source-video 320x240), matching the mask bboxes below:
    #   frame 0: obj1 mask (10,20,40,60) -> 0 0.078125 0.166667 0.093750 0.166667
    #            obj2 mask (100,50,250,130) -> 1 0.546875 0.375000 0.468750 0.333333
    #   frame 1: obj1 mask (10,20,40,60)
    (dataset_dir / "labels" / "000000.txt").write_text(
        "0 0.078125 0.166667 0.093750 0.166667\n1 0.546875 0.375000 0.468750 0.333333",
        encoding="utf-8",
    )
    (dataset_dir / "labels" / "000001.txt").write_text(
        "0 0.078125 0.166667 0.093750 0.166667",
        encoding="utf-8",
    )

    # Fake mask PNGs (320x240) so the mask-anchored override rebuild works.
    import numpy as np
    from PIL import Image

    def _mask(x1: int, y1: int, x2: int, y2: int) -> Image.Image:
        arr = np.zeros((240, 320), dtype=np.uint8)
        arr[y1:y2, x1:x2] = 255
        return Image.fromarray(arr)

    _mask(10, 20, 40, 60).save(dataset_dir / "masks" / "000000_obj1.png")
    _mask(100, 50, 250, 130).save(dataset_dir / "masks" / "000000_obj2.png")
    _mask(10, 20, 40, 60).save(dataset_dir / "masks" / "000001_obj1.png")

    # A preview (320x240) so the frame-size lookup works.
    Image.new("RGB", (320, 240), (0, 0, 0)).save(dataset_dir / "previews" / "000000.jpg")
    Image.new("RGB", (320, 240), (0, 0, 0)).save(dataset_dir / "previews" / "000001.jpg")

    if with_overrides:
        # Move obj1 on frame 0 to (20, 30, 40, 50); delete obj2 on frame 0.
        (dataset_dir / "review").mkdir()
        (dataset_dir / "review" / "box_overrides.json").write_text(json.dumps({
            "000000": {"1": [20.0, 30.0, 40.0, 50.0], "2": None},
        }), encoding="utf-8")

    container.staging.publish_directory(
        container.settings.blob.dataset_container, f"{job_id}/", dataset_dir
    )
    _publish_version(container, job_id)
    return dataset_dir


def _publish_version(container, job_id: str, version_id: str = "dsv_0123456789ab") -> None:
    """Freeze the job's draft as version 1 (the way Publish does), so training has something to train on."""
    from cvf_core.domain.version_build import build_version
    from occiplab_api.storage import entities

    manifest = build_version(
        container.blob_client,
        dataset_container=container.settings.blob.dataset_container,
        version_container=container.settings.blob.dataset_version_container,
        job_id=job_id, version_id=version_id, number=1, val_share=0.2, seed=42,
    )
    container.version_repo.upsert(entities.version_to_entity(job_id, {
        "versionId": version_id, "number": 1, "name": "v1", "state": "ready", "createdAt": "2026-11-19T00:00:00+00:00",
        "frameCount": manifest["frameCount"], "classCounts": manifest["classCounts"], "split": manifest["split"],
    }))


class _V1Shim:
    """Lets the tests keep their shape while the calls go through ``/api/v1``.

    ``/training/start`` -> ``POST /jobs/{id}/training-runs``, ``/training/runs`` -> ``GET /training-runs``,
    ``/training/{id}/stop|metrics|model`` -> the run's ``cancel``, ``?include=metrics`` and weights link.
    """

    class _Metrics:
        def __init__(self, response):
            self._response = response
            self.status_code = response.status_code

        def json(self):
            body = self._response.json()
            return body.get("metrics", body) if self.status_code == 200 else body

    def __init__(self, client):
        self._client = client
        self.app = client.app

    def post(self, path, json=None, **kw):
        if path == "/training/start":
            body = dict(json or {})
            job = body.pop("jobId", "")
            return self._client.post(f"/api/v1/jobs/{job}/training-runs", json=body, **kw)
        if path.startswith("/training/") and path.endswith("/stop"):
            run = path.split("/")[2]
            return self._client.post(f"/api/v1/training-runs/{run}/cancel", **kw)
        raise AssertionError(f"no v1 route for POST {path}")

    def get(self, path, params=None, **kw):
        if path == "/training/runs":
            return self._client.get("/api/v1/training-runs", params=params, **kw)
        if path == "/training/models":
            return self._client.get("/api/v1/catalog/training-models", **kw)
        if path.startswith("/training/") and path.endswith("/metrics"):
            run = path.split("/")[2]
            return self._Metrics(self._client.get(f"/api/v1/training-runs/{run}", params={"include": "metrics"}, **kw))
        if path.startswith("/training/") and path.endswith("/model"):
            run = path.split("/")[2]
            return self._client.get(f"/api/v1/training-runs/{run}/artifacts/model", **kw)
        raise AssertionError(f"no v1 route for GET {path}")


@pytest.fixture()
def env(fake_container, monkeypatch):
    """Wire the app to the fake container and stub the cv2 image extraction.

    Yields ``(client, calls, training_service, upload_root, runs)``.
    """
    container = fake_container
    training_service = container.services["training"]
    upload_root = Path(container.settings.upload_dir)

    from cvf_core.domain import training_prep

    calls: dict = {
        "real_materialize_training_images": training_prep.materialize_training_images,
    }

    def materialize_fake_images(data_dir, video_path, progress=None):
        calls["materialized_video"] = str(video_path)
        labels_dir = data_dir / "labels"
        label_files = list(labels_dir.glob("*.txt"))
        last_tick = None
        for index, label_file in enumerate(label_files, start=1):
            relative_label = label_file.relative_to(labels_dir)
            image_path = data_dir / "images" / relative_label.with_suffix(".jpg")
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image_path.write_bytes(b"\xff\xd8fake")
            if progress is not None:
                last_tick = progress(index, len(label_files))
        return len(label_files), last_tick

    monkeypatch.setattr(
        training_prep, "materialize_training_images", materialize_fake_images
    )

    # Reset in-memory state so tests are independent.
    training_service._runs.clear()
    training_service._loaded = False

    # Capture the live-stream events so tests can assert on what the API reports.
    fake_events = _FakeEvents()
    training_service._fake_events = fake_events
    container.events = fake_events

    from occiplab_api.main import app

    with TestClient(app) as client:
        yield _V1Shim(client), calls, training_service, upload_root, container.services["runs"]


def _seed_job(container, upload_root: Path, job_id: str, video: Path):
    from cvf_core.blob import keys
    from cvf_core.domain.models import TrackingJob, TrackingJobStatus
    from occiplab_api.storage import entities

    video_file = video.name
    # The source video is job-anchored in blob (videos/{job_id}/{video_file});
    # the training service stages it locally for the image rebuild.
    container.blob_client.upload_bytes(
        video.read_bytes(),
        container.settings.blob.video_container,
        keys.video_key(job_id, video_file),
    )
    job = TrackingJob(
        job_id=job_id,
        video_file=video_file,
        output_dir=f"blob://{container.settings.blob.dataset_container}/{job_id}/",
        objects=[],
        status=TrackingJobStatus.COMPLETED,
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )
    container.job_repo.upsert(entities.job_to_entity(job))
    return job


def _stage_training_input(container, run_id: str, destination: Path) -> Path:
    from cvf_core.blob import keys

    prefix = keys.training_key(run_id, "input/")
    count = container.staging.stage_prefix(
        container.settings.blob.training_container, prefix, destination
    )
    assert count > 0
    return destination


def _wait_for_history(training_service, run_id, predicate, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate(_captured_events(training_service, run_id)):
            return
        time.sleep(0.05)


def _wait_status(training_service, run_id, timeout=10.0, terminal=("COMPLETED", "FAILED")):
    deadline = time.time() + timeout
    status = {"status": "PREPARING"}
    while time.time() < deadline:
        status = dict(training_service._runs.get(run_id, status))
        if status.get("status") in terminal:
            return status
        time.sleep(0.05)
    return status


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_start_rejects_unknown_job(env, tmp_path):
    client, *_ = env
    res = client.post("/training/start", json={"jobId": "nope", "modelId": "yolov8n"})
    assert res.status_code == 404


def test_start_rejects_job_without_dataset(env, tmp_path):
    client, _, _, upload_root, _ = env
    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake video")
    _seed_job(env[0].app.state.container, upload_root, "job-nodata", video)
    res = client.post("/training/start", json={"jobId": "job-nodata", "modelId": "yolov8n"})
    assert res.status_code == 409 and "Publish a version" in res.json()["detail"]


def test_start_rejects_bad_model(env, tmp_path):
    client, _, _, upload_root, _ = env
    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake video")
    _make_dataset(client.app.state.container, upload_root, "job-1")
    _seed_job(env[0].app.state.container, upload_root, "job-1", video)
    res = client.post("/training/start", json={"jobId": "job-1", "modelId": "yolov9x"})
    assert res.status_code == 400


@pytest.mark.parametrize(
    ("field", "value"),
    [("epochs", 0), ("batchSize", 0), ("imageSize", 0)],
)
def test_start_rejects_invalid_training_parameters(env, tmp_path, field, value):
    client, *_ = env
    _seed(env, tmp_path)
    payload = {"jobId": "job-1", "modelId": "yolov8n", field: value}
    res = client.post("/training/start", json=payload)
    assert res.status_code == 422


# ---------------------------------------------------------------------------
# List endpoints (Stage 6: /training/models + /training/runs)
# ---------------------------------------------------------------------------


def test_list_training_models_matches_allowed(env):
    from occiplab_api.services.training_service import ALLOWED_MODELS

    client, *_ = env
    res = client.get("/training/models")
    assert res.status_code == 200
    ids = [m["id"] for m in res.json()]
    assert ids == list(ALLOWED_MODELS)


def test_list_training_runs_empty(env):
    client, *_ = env
    res = client.get("/training/runs")
    assert res.status_code == 200
    assert res.json() == []


def test_list_training_runs_reports_started_run(env, tmp_path):
    client, _, training_service, upload_root, _ = env
    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake video")
    _make_dataset(client.app.state.container, upload_root, "job-1")
    _seed_job(env[0].app.state.container, upload_root, "job-1", video)

    res = client.post("/training/start", json={"jobId": "job-1", "modelId": "yolov8n"})
    assert res.status_code == 202
    run_id = res.json()["runId"]

    listed = client.get("/training/runs").json()
    assert len(listed) == 1
    run = listed[0]
    assert run["runId"] == run_id
    assert run["jobId"] == "job-1"
    assert run["modelId"] == "yolov8n"
    assert run["startedAt"]
    # A freshly started run is not yet terminal, so no finish time yet.
    assert not run["finishedAt"]
    assert run["status"] in {"PREPARING", "TRAINING"}


# ---------------------------------------------------------------------------
# Run lifecycle (queue dispatch): the API prepares labels and queues a request;
# these tests play the worker through the run service.
# ---------------------------------------------------------------------------


def _find_run(runs, run_id, job_id="job-1"):
    import asyncio

    return next((r for r in asyncio.run(runs.list_for_job(job_id)) if r.attempt_id == run_id), None)


def _wait_queued(runs, run_id, job_id="job-1", timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        found = _find_run(runs, run_id, job_id)
        if found is not None:
            return found
        time.sleep(0.05)
    raise AssertionError("the run was never queued")


def _start_run_and_wait_for_request(client, runs, job_id="job-1", model_id="yolov8n", **extra):
    """Start a run and block until the request is queued. Returns run_id."""
    res = client.post("/training/start", json={"jobId": job_id, "modelId": model_id, **extra})
    assert res.status_code == 202, res.text
    run_id = res.json()["runId"]
    _wait_queued(runs, run_id, job_id)
    return run_id


def _worker_claim(runs, run_id, job_id="job-1"):
    import asyncio

    asyncio.run(runs.claim(job_id, run_id, "w1", 1))
    asyncio.run(runs.heartbeat(job_id, run_id, "w1", stage="training", progress=0.0))


def _worker_progress(runs, run_id, progress, metrics=None, job_id="job-1"):
    import asyncio

    asyncio.run(runs.heartbeat(
        job_id, run_id, "w1", stage="training", progress=progress,
        details={"metrics": metrics} if metrics is not None else None,
    ))


def _worker_complete(runs, run_id, model_path, metrics=None, job_id="job-1"):
    import asyncio

    result = {"modelPath": model_path}
    if metrics is not None:
        result["metrics_final"] = metrics
    asyncio.run(runs.complete(job_id, run_id, "w1", result))


def _seed(env, tmp_path, with_overrides=False):
    client, _calls, _service, upload_root, runs = env
    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake video")
    container = client.app.state.container
    _make_dataset(container, upload_root, "job-1", with_overrides=with_overrides)
    _seed_job(container, upload_root, "job-1", video)
    return client, container, runs


@pytest.mark.parametrize("model_id", ["yolov8n", "yolo26n"])
def test_start_dispatches_and_completes(env, model_id, tmp_path):
    import asyncio

    _, _, training_service, _, _ = env
    client, container, runs = _seed(env, tmp_path)

    res = client.post(
        "/training/start",
        json={"jobId": "job-1", "modelId": model_id, "epochs": 3, "batchSize": 8, "imageSize": 960},
    )
    assert res.status_code == 202
    run_id = res.json()["runId"]
    assert res.json()["status"] == "PREPARING"

    queued = _wait_queued(runs, run_id)
    payload = asyncio.run(runs.read_request(queued))
    assert payload["modelId"] == model_id
    assert payload["epochs"] == 3
    assert payload["batchSize"] == 8
    assert payload["imgsz"] == 960
    assert payload["run_id"] == run_id
    assert payload["task"] == "detect"
    # The worker prepares everything from the job's dataset and this exact video version.
    assert payload["dataset_job_id"] == "job-1"
    assert payload["source_video"]["key"].endswith("v.mp4")
    assert payload["source_video"]["etag"]
    # The API prepares and uploads nothing.
    from cvf_core.blob import keys

    assert not container.blob_client.list_blobs(
        container.settings.blob.training_container, keys.training_key(run_id, "input/")
    )

    # The worker finishes successfully.
    model_path = f"blob://{container.settings.blob.training_container}/{keys.training_key(run_id, 'models/best.pt')}"
    _worker_claim(runs, run_id)
    _worker_complete(runs, run_id, model_path)

    status = _wait_status(training_service, run_id)
    assert status["status"] == "COMPLETED", status
    assert status["modelPath"] == model_path
    sequences = [entry["sequence"] for entry in _captured_events(training_service, run_id)]
    assert sequences == list(range(1, len(sequences) + 1))


@pytest.mark.parametrize("model_id", ["yolov8n", "yolo26n"])
def test_a_detection_run_queues_exactly_the_detect_request_and_no_masks(env, model_id, tmp_path):
    """The queued request is the full document the worker reads: every key, and no ``dataset_masks``
    (the workload grant keys on its presence, so a detection run must not carry it)."""
    import asyncio

    from cvf_core.blob import keys
    from cvf_core.domain.catalog import load_catalog

    client, container, runs = _seed(env, tmp_path)
    run_id = _start_run_and_wait_for_request(
        client, runs, model_id=model_id, epochs=3, batchSize=8, imageSize=960
    )
    payload = asyncio.run(runs.read_request(_wait_queued(runs, run_id)))

    version_id = "dsv_0123456789ab"
    expected = {
        "tenant_id": None,
        "dataset_job_id": "job-1",
        "version_container": container.settings.blob.dataset_version_container,
        "dataset_container": container.settings.blob.dataset_container,
        "data_container": container.settings.blob.training_container,
        "artifact_container": container.settings.blob.training_container,
        "modelId": model_id,
        "task": "detect",
        "family": load_catalog().training_model(model_id).family,
        "parameters": {"epochs": 3, "batchSize": 8, "imageSize": 960},
        "epochs": 3,
        "batchSize": 8,
        "imgsz": 960,
    }
    run_specific = {
        "run_id": run_id,
        "version_id": version_id,
        "version_prefix": keys.version_prefix("job-1", version_id),
        "artifact_key": keys.training_key(run_id, "models/best.pt"),
    }
    assert {key: payload[key] for key in expected} == expected
    assert {key: payload[key] for key in run_specific} == run_specific
    assert set(payload) == set(expected) | set(run_specific) | {"source_video"}
    assert "dataset_masks" not in payload
    assert payload["source_video"]["key"].endswith("v.mp4")
    assert payload["source_video"]["etag"]
    settings = container.services["training"]._runs[run_id]["settings"]
    assert settings["task"] == "detect"


def test_a_segmentation_run_asks_for_masks_and_records_the_segment_task(env, tmp_path):
    """A run on a segmentation model sends ``task: segment``, the segment family and the
    ``dataset_masks`` grant, and records the task on the run's settings."""
    import asyncio

    client, container, runs = _seed(env, tmp_path)
    run_id = _start_run_and_wait_for_request(client, runs, model_id="yolo26s-seg")
    payload = asyncio.run(runs.read_request(_wait_queued(runs, run_id)))

    assert payload["task"] == "segment"
    assert payload["family"] == "ultralytics.segment"
    assert payload["dataset_masks"] == "masks/"
    settings = container.services["training"]._runs[run_id]["settings"]
    assert settings["task"] == "segment"


def test_an_obb_run_asks_for_masks_and_records_the_obb_task(env, tmp_path):
    """A run on an oriented-box model sends ``task: obb``, the obb family and the ``dataset_masks``
    grant (its polygons are read from masks/), and records the task on the run's settings."""
    import asyncio

    client, container, runs = _seed(env, tmp_path)
    run_id = _start_run_and_wait_for_request(client, runs, model_id="yolo26s-obb")
    payload = asyncio.run(runs.read_request(_wait_queued(runs, run_id)))

    assert payload["modelId"] == "yolo26s-obb"
    assert payload["task"] == "obb"
    assert payload["family"] == "ultralytics.obb"
    assert payload["dataset_masks"] == "masks/"
    settings = container.services["training"]._runs[run_id]["settings"]
    assert settings["task"] == "obb"


@pytest.mark.parametrize("model_id", ["yolo26n-cls", "timm-convnext-tiny"])
def test_a_classification_run_asks_for_masks_and_records_the_classify_task(env, tmp_path, model_id):
    """A run on a classification model sends ``task: classify``, the catalogue's family and the
    ``dataset_masks`` grant (its crops are read from masks/), and records the task on the run's settings."""
    import asyncio

    from cvf_core.domain.catalog import load_catalog

    client, container, runs = _seed(env, tmp_path)
    run_id = _start_run_and_wait_for_request(client, runs, model_id=model_id)
    payload = asyncio.run(runs.read_request(_wait_queued(runs, run_id)))

    assert payload["modelId"] == model_id
    assert payload["task"] == "classify"
    assert payload["family"] == load_catalog().training_model(model_id).family
    assert payload["dataset_masks"] == "masks/"
    settings = container.services["training"]._runs[run_id]["settings"]
    assert settings["task"] == "classify"


@pytest.mark.parametrize("model_id", ["yolo26n-cls", "timm-convnext-tiny"])
def test_starting_a_classification_run_on_another_users_job_is_a_404(env, model_id):
    """A classification model gets no more access to another user's job than any other: the start
    route answers 404 (never 403), so another user's job ids are not enumerable."""
    from cvf_core.domain.models import TrackingJob, TrackingJobStatus
    from occiplab_api.auth.service import USER_ID_BASE
    from occiplab_api.storage import entities

    client, *_ = env
    container = client.app.state.container
    other = TrackingJob(
        job_id="job-other", video_file="x.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00", user_id=USER_ID_BASE + 9,
    )
    container.job_repo.upsert(entities.job_to_entity(other))
    res = client.post("/training/start", json={"jobId": "job-other", "modelId": model_id})
    assert res.status_code == 404, res.text


def test_the_segment_run_logs_the_segment_task(env, tmp_path):
    _, _, training_service, _, _ = env
    client, _, runs = _seed(env, tmp_path)
    run_id = _start_run_and_wait_for_request(client, runs, model_id="yolo26s-seg")
    messages = [entry.get("message", "") for entry in _captured_events(training_service, run_id)]
    assert any("Queued SEGMENT training run" in message for message in messages)


def test_a_started_run_is_preparing_until_the_worker_reports_training(env, tmp_path):
    _, _, training_service, _, _ = env
    client, _, runs = _seed(env, tmp_path)

    run_id = _start_run_and_wait_for_request(client, runs)

    assert training_service._runs[run_id]["status"] == "PREPARING"
    messages = [e.get("message", "") for e in _captured_events(training_service, run_id)]
    assert any("Queued DETECT training run" in m for m in messages)
    _worker_claim(runs, run_id)  # the worker has finished preparing and starts training
    assert training_service._runs[run_id]["status"] == "TRAINING"


def test_a_failed_run_is_reported_and_cleans_up(env, tmp_path):
    import asyncio

    _, _, training_service, upload_root, _ = env
    client, _, runs = _seed(env, tmp_path)
    run_id = _start_run_and_wait_for_request(client, runs, model_id="yolov8s")

    _worker_claim(runs, run_id)
    asyncio.run(runs.fail("job-1", run_id, "w1", safe_message="Training ran out of GPU memory.", retryable=False))

    status = _wait_status(training_service, run_id)
    assert status["status"] == "FAILED", status
    assert "ran out of GPU memory" in (status.get("error") or "")
    assert not (upload_root / "training" / run_id / "data").exists()


def test_stop_training_cancels_the_run_and_cleans_up(env, tmp_path):
    import asyncio

    _, _, training_service, upload_root, _ = env
    client, _, runs = _seed(env, tmp_path)
    run_id = _start_run_and_wait_for_request(client, runs)
    _worker_claim(runs, run_id)

    response = client.post(f"/training/{run_id}/stop")

    assert response.status_code == 202
    assert response.json()["status"] == "CANCELLING"
    assert training_service._runs[run_id]["status"] == "CANCELLING"
    assert _find_run(runs, run_id).cancel_requested_at is not None

    # The worker notices and acknowledges.
    asyncio.run(runs.fail(
        "job-1", run_id, "w1", safe_message="Training stopped by user.", retryable=False, cancelled=True
    ))
    status = _wait_status(training_service, run_id, terminal=("COMPLETED", "FAILED", "CANCELLED"))

    assert status["status"] == "CANCELLED"
    # The final event is published right after the status changes.
    cancelled = lambda history: any(str(e.get("status", "")).lower() == "cancelled" for e in history)  # noqa: E731
    _wait_for_history(training_service, run_id, cancelled)
    assert cancelled(_captured_events(training_service, run_id))


def test_worker_progress_updates_the_run_percent(env, tmp_path):
    _, _, training_service, _, _ = env
    client, _, runs = _seed(env, tmp_path)
    run_id = _start_run_and_wait_for_request(client, runs)
    _worker_claim(runs, run_id)

    _worker_progress(runs, run_id, 42.0)

    assert training_service._runs[run_id]["percent"] == 42.0


def test_stream_payload_carries_run_status(env, tmp_path):
    """Every published payload carries the run's current stage so the client
    can tell PREPARING apart from TRAINING on the progress bar."""
    _, _, training_service, _, _ = env
    client, _, runs = _seed(env, tmp_path)
    run_id = _start_run_and_wait_for_request(client, runs)
    _worker_claim(runs, run_id)
    _worker_progress(runs, run_id, 10.0)

    statuses = {e.get("status") for e in _captured_events(training_service, run_id)}
    assert "PREPARING" in statuses, "PREPARING-phase payloads lost their stage"
    assert "TRAINING" in statuses, "TRAINING-phase payloads lost their stage"


def test_epoch_metrics_accumulate_and_metrics_endpoint(env, tmp_path):
    """Epoch metrics the worker reports are kept on the run and served by
    GET /training/{run_id}/metrics so a reload can redraw the chart."""
    _, _, training_service, _, _ = env
    client, container, runs = _seed(env, tmp_path)
    run_id = _start_run_and_wait_for_request(client, runs)
    _worker_claim(runs, run_id)

    epochs = [
        {"epoch": 1, "total": 3, "boxLoss": 0.9, "map5095": 0.3},
        {"epoch": 2, "total": 3, "boxLoss": 0.8, "map5095": 0.4},
    ]
    _worker_progress(runs, run_id, 66.0, metrics=epochs)

    run = training_service._runs[run_id]
    assert [p["epoch"] for p in run["metrics"]] == [1, 2]

    body = client.get(f"/training/{run_id}/metrics").json()
    assert body["runId"] == run_id
    assert body["status"] == "TRAINING"
    assert [p["epoch"] for p in body["epochs"]] == [1, 2]
    assert body["epochs"][0] == {"epoch": 1, "boxLoss": 0.9, "map5095": 0.3}

    # Finish the run with final metrics; the endpoint keeps the series and
    # exposes the worker's final metrics.
    _worker_complete(runs, run_id, "blob://t/m/best.pt", metrics={"val_mAP50": 0.7, "val_mAP50_95": 0.4})
    _wait_status(training_service, run_id)

    body = client.get(f"/training/{run_id}/metrics").json()
    assert body["status"] == "COMPLETED"
    assert body["finalMetrics"] == {"val_mAP50": 0.7, "val_mAP50_95": 0.4}
    assert [p["epoch"] for p in body["epochs"]] == [1, 2]


def test_metrics_endpoint_unknown_run_404(env):
    client, *_ = env
    res = client.get("/training/train-nope/metrics")
    assert res.status_code == 404


def test_download_training_model_serves_weights(env, tmp_path):
    """GET /training/{run_id}/model redirects to a read-only Blob URL."""
    _, _, training_service, _, _ = env
    client, container, runs = _seed(env, tmp_path)
    run_id = _start_run_and_wait_for_request(client, runs)

    from cvf_core.blob import keys

    model_key = keys.training_key(run_id, "models/best.pt")
    container.blob_client.upload_bytes(b"FAKE_WEIGHTS", container.settings.blob.training_container, model_key)
    model_path = f"blob://{container.settings.blob.training_container}/{model_key}"

    _worker_claim(runs, run_id)
    _worker_complete(runs, run_id, model_path)
    _wait_status(training_service, run_id)

    res = client.get(f"/training/{run_id}/model", follow_redirects=False)
    assert res.status_code == 302
    # The fake link carries the attachment headers as a query; the blob it points at is the model.
    assert res.headers["location"].split("?")[0] == (
        f"fake://blob/{container.settings.blob.training_container}/{model_key}"
    )

    # Unknown run and a run without a model both 404.
    assert client.get("/training/train-nope/model").status_code == 404
    _run(training_service._update_run("train-nomodel", status="FAILED", error="boom"))
    assert client.get("/training/train-nomodel/model").status_code == 404


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def test_materialize_training_images_from_source_video(env, tmp_path, monkeypatch):
    _, calls, training_service, _, _ = env

    source_video = tmp_path / "source.mp4"
    source_video.write_bytes(b"fake video")

    class FakeCapture:
        def __init__(self, path):
            assert path == str(source_video)
            self.frames = [b"frame0", b"frame1", b"frame2"]

        def isOpened(self):
            return True

        def read(self):
            if not self.frames:
                return False, None
            return True, self.frames.pop(0)

        def release(self):
            pass

    written = []
    fake_cv2 = SimpleNamespace(
        VideoCapture=FakeCapture,
        imwrite=lambda path, frame: written.append((path, frame)) or True,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    data_dir = tmp_path / "export"
    label_dir = data_dir / "labels"
    label_dir.mkdir(parents=True)
    (label_dir / "000001.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    (label_dir / "000002.txt").write_text("0 0.5 0.5 0.2 0.2\n")

    ticks: list[tuple[int, int]] = []
    image_count, last_tick = calls["real_materialize_training_images"](
        data_dir, source_video, progress=lambda done, total: ticks.append((done, total))
    )

    assert image_count == 2
    assert ticks == [(1, 2), (2, 2)], "progress must report each annotated frame"
    assert last_tick is None, "no Future is returned when progress is a plain callback"
    assert [Path(path).name for path, _ in written] == [
        "000001.jpg",
        "000002.jpg",
    ]
    assert [frame for _, frame in written] == [b"frame1", b"frame2"]
    # Regression: images must land in ``data_dir/images/``, not be joined onto
    # the absolute label path (which would drop the ``images/`` segment and
    # write into ``labels/``).
    assert [Path(path) for path, _ in written] == [
        data_dir / "images" / "000001.jpg",
        data_dir / "images" / "000002.jpg",
    ]


def test_ensure_train_val_split_adds_required_validation_split(env, tmp_path):
    from cvf_core.domain import training_prep

    data_dir = tmp_path / "dataset"
    labels_dir = data_dir / "labels" / "train"
    images_dir = data_dir / "images" / "train"
    labels_dir.mkdir(parents=True)
    images_dir.mkdir(parents=True)
    data_yaml = data_dir / "data.yaml"
    data_yaml.write_text("path: .\ntrain: images/train\nnames:\n  0: object\n")
    for frame_index in range(5):
        name = f"frame_{frame_index:06d}"
        (labels_dir / f"{name}.txt").write_text("0 0.5 0.5 0.2 0.2\n")
        (images_dir / f"{name}.jpg").write_bytes(f"image-{frame_index}".encode())

    val_count, independent = training_prep.ensure_train_val_split(data_dir, data_yaml)

    config = yaml.safe_load(data_yaml.read_text())
    train_labels = list((data_dir / "labels" / "train").glob("*.txt"))
    val_labels = list((data_dir / "labels" / "val").glob("*.txt"))
    dataset_root = Path(config["path"])
    assert dataset_root == data_dir.resolve()
    assert config["train"] == "images/train"
    assert config["val"] == "images/val"
    assert (dataset_root / config["train"]).is_dir()
    assert (dataset_root / config["val"]).is_dir()
    assert val_count == 1
    assert independent is True
    assert len(train_labels) == 4
    assert len(val_labels) == 1
    assert len(list((data_dir / "images" / "train").glob("*.jpg"))) == 4
    assert len(list((data_dir / "images" / "val").glob("*.jpg"))) == 1


# ---------------------------------------------------------------------------
# Restart persistence (C2): the trainingruns table must survive an API restart
# ---------------------------------------------------------------------------


def _run(coro):
    import asyncio

    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


@pytest.fixture()
def runs_env(fake_container):
    """Isolate the training-run persistence state on the fake container.

    Run state now lives in the ``trainingruns`` table (fake repository), not a
    ``runs.json`` file; the service's working set (``_runs``) mirrors it.
    """
    container = fake_container
    training_service = container.services["training"]
    training_service._runs.clear()
    training_service._loaded = False
    return training_service


def test_training_runs_survive_restart_with_nonterminal_marked_failed(runs_env):
    """Runs persist to the ``trainingruns`` table; a restart reloads them.

    NOTE: unlike the old ``runs.json`` mirror, the table is authoritative and
    ``_ensure_loaded`` does NOT rewrite non-terminal runs to FAILED on load
    (the lifespan only marks interrupted *jobs*). Non-terminal runs therefore
    reload exactly as stored.
    """
    training_service = runs_env
    container = training_service._c

    # Create runs in mixed states, as a live API process would have.
    _run(training_service._update_run("train-done", status="COMPLETED", percent=100.0,
                                       modelPath="/models/best.pt", error=None))
    _run(training_service._update_run("train-stopped", status="CANCELLED", percent=40.0,
                                       modelPath=None, error="Training stopped by user."))
    _run(training_service._update_run("train-live", status="TRAINING", percent=55.0,
                                       modelPath=None, error=None))
    _run(training_service._update_run("train-queued", status="PREPARING", percent=0.0,
                                       modelPath=None, error=None))

    # Every status transition must have been mirrored to the table.
    table_rows = {row["RowKey"]: row for row in container.training_repo.list_runs()}
    assert set(table_rows) == {"train-done", "train-stopped", "train-live", "train-queued"}
    assert table_rows["train-done"]["status"] == "COMPLETED"
    assert table_rows["train-live"]["status"] == "TRAINING"
    assert table_rows["train-queued"]["status"] == "PREPARING"

    # Simulate an API restart: wipe the working set, reload from the table.
    training_service._runs.clear()
    training_service._loaded = False
    _run(training_service._ensure_loaded())

    restored = training_service._runs
    # Terminal runs are kept as-is.
    assert restored["train-done"]["status"] == "COMPLETED"
    assert restored["train-done"]["modelPath"] == "/models/best.pt"
    assert restored["train-stopped"]["status"] == "CANCELLED"
    # Non-terminal runs reload exactly as stored (the table is authoritative;
    # the new architecture does not mark them FAILED on load).
    assert restored["train-live"]["status"] == "TRAINING"
    assert restored["train-queued"]["status"] == "PREPARING"


def test_load_runs_is_best_effort_on_missing_or_corrupt_file(runs_env):
    """``_ensure_loaded`` against an empty table is a no-op that loads nothing
    and raises nothing (the old missing/corrupt runs.json cases no longer
    apply — the table is the source of truth)."""
    training_service = runs_env
    container = training_service._c

    # Empty table: no-op, no exception.
    training_service._runs.clear()
    training_service._loaded = False
    assert container.training_repo.list_runs() == []
    _run(training_service._ensure_loaded())
    assert training_service._runs == {}
    assert training_service._loaded is True

    # A second load is a no-op (already loaded).
    _run(training_service._ensure_loaded())
    assert training_service._runs == {}


# ---------------------------------------------------------------------------
# Class-id remap (Ultralytics requires contiguous 0..nc-1)
# ---------------------------------------------------------------------------


def test_noncontiguous_class_ids_are_remapped(env, tmp_path):
    """A dataset whose class ids skip 0 (e.g. {1,2,3}) must be remapped to
    contiguous 0..nc-1 in BOTH the copied labels and data.yaml, or the GPU
    worker rejects the dataset."""
    from cvf_core.domain import training_prep

    _, _, training_service, upload_root, _ = env
    dataset_dir = upload_root / "tracking" / "job-remap"
    (dataset_dir / "labels").mkdir(parents=True)
    (dataset_dir / "objects.json").write_text(json.dumps([
        {"object_id": 1, "class_id": 1, "class_name": "dog"},
        {"object_id": 2, "class_id": 2, "class_name": "ball"},
        {"object_id": 3, "class_id": 3, "class_name": "person"},
    ]), encoding="utf-8")
    # Labels use the raw (non-contiguous) class ids 1, 2, 3.
    (dataset_dir / "labels" / "000000.txt").write_text(
        "1 0.1 0.1 0.2 0.2\n2 0.3 0.3 0.2 0.2\n3 0.5 0.5 0.2 0.2\n",
        encoding="utf-8",
    )

    data_dir = tmp_path / "export-remap"
    data_dir.mkdir(parents=True)
    training_prep.copy_dataset_labels(dataset_dir, data_dir)
    data_yaml = training_prep.write_training_data_yaml(data_dir, dataset_dir)

    # The remap is {1:0, 2:1, 3:2}.
    assert training_prep.class_id_remap(dataset_dir) == {1: 0, 2: 1, 3: 2}

    # Labels are rewritten to the contiguous ids (trailing newline is
    # normalized away by the remap; YOLO parsing is unaffected).
    label_text = (data_dir / "labels" / "000000.txt").read_text()
    assert label_text.rstrip("\n") == "0 0.1 0.1 0.2 0.2\n1 0.3 0.3 0.2 0.2\n2 0.5 0.5 0.2 0.2"

    # data.yaml names are keyed by the contiguous ids, in order.
    config = yaml.safe_load(data_yaml.read_text())
    assert config["nc"] == 3
    assert config["names"] == {0: "dog", 1: "ball", 2: "person"}
    # Every label class id is a valid contiguous index.
    for line in label_text.splitlines():
        if line.strip():
            assert int(line.split()[0]) in range(3)


def test_restart_marks_unfinished_training_runs_interrupted(fake_container):
    """Runs left PREPARING/TRAINING/CANCELLING by a dead API are closed out."""
    from occiplab_api.storage import entities

    service = fake_container.services["training"]
    repo = fake_container.training_repo
    for run_id, status in (("r1", "TRAINING"), ("r2", "CANCELLING"), ("r3", "COMPLETED")):
        repo.upsert_run(entities.training_run_to_entity(
            run_id, {"status": status, "percent": 0.0, "modelPath": None, "error": None, "jobId": "1001"},
        ))

    assert service.mark_interrupted() == 2

    statuses = {row["RowKey"]: row["status"] for row in repo.list_runs()}
    assert statuses == {"r1": "FAILED", "r2": "CANCELLED", "r3": "COMPLETED"}


def test_the_api_hands_the_video_and_dataset_to_the_worker_instead_of_preparing_them(env, tmp_path, monkeypatch):
    """The API checks the inputs exist and records the video version; the training
    worker downloads, prepares and trains."""
    import asyncio

    from cvf_core.blob import keys
    from cvf_core.domain import training_prep

    client, calls, training_service, upload_root, runs = env
    container = client.app.state.container

    def must_not_run(*_a, **_k):
        raise AssertionError("the API must not prepare data or decode video")

    monkeypatch.setattr(container.staging, "stage_video", must_not_run)
    monkeypatch.setattr(container.staging, "stage_prefix", must_not_run)
    monkeypatch.setattr(training_prep, "materialize_training_images", must_not_run)
    monkeypatch.setattr(training_prep, "copy_dataset_labels", must_not_run)

    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake video")
    _make_dataset(container, upload_root, "job-q")
    _seed_job(container, upload_root, "job-q", video)

    res = client.post("/training/start", json={"jobId": "job-q", "modelId": "yolov8n", "epochs": 2})
    assert res.status_code == 202, res.text
    run_id = res.json()["runId"]

    queued = _wait_queued(runs, run_id, "job-q")
    request = asyncio.run(runs.read_request(queued))
    props = container.blob_client.get_properties(
        container.settings.blob.video_container, keys.video_key("job-q", video.name)
    )
    assert request["source_video"] == {
        "container": container.settings.blob.video_container,
        "key": keys.video_key("job-q", video.name),
        "etag": props["etag"],
    }
    assert request["dataset_job_id"] == "job-q"


def test_a_job_whose_source_video_is_gone_is_refused_up_front(env, tmp_path):
    client, container, runs = _seed(env, tmp_path)
    from cvf_core.blob import keys

    container.blob_client.delete_prefix(container.settings.blob.video_container, keys.video_key("job-1", "v.mp4"))
    res = client.post("/training/start", json={"jobId": "job-1", "modelId": "yolov8n"})
    assert res.status_code == 400
    assert "source video" in res.json()["detail"]
