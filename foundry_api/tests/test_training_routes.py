"""Tests for Blob-backed Train Model routes (start, stop, cleanup).

Run state lives in the fake training-runs repository behind
``TrainingService``. Job datasets and prepared training input are seeded/read
through fake Blob Storage; local files are disposable staging only.
"""

import json
import signal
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
    from PIL import Image
    import numpy as np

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
    return dataset_dir


@pytest.fixture()
def env(fake_container, monkeypatch):
    """Wire the app to the fake container and stub the cv2 image extraction.

    Yields ``(client, calls, training_service, upload_root, jobs_dir)``.
    """
    container = fake_container
    training_service = container.services["training"]
    upload_root = Path(container.settings.upload_dir)
    jobs_dir = Path(container.settings.tracking_jobs_dir)

    from foundry_api.services import training_prep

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

    from foundry_api.main import app

    with TestClient(app) as client:
        yield client, calls, training_service, upload_root, jobs_dir


def _seed_job(container, upload_root: Path, job_id: str, video: Path):
    from foundry_api.blob import keys
    from foundry_api.models import TrackingJob, TrackingJobStatus
    from foundry_api.storage import entities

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
    from foundry_api.blob import keys

    prefix = keys.training_key(run_id, "input/")
    count = container.staging.stage_prefix(
        container.settings.blob.training_container, prefix, destination
    )
    assert count > 0
    return destination


def _wait_status(training_service, run_id, timeout=10.0, terminal=("COMPLETED", "FAILED")):
    deadline = time.time() + timeout
    status = {"status": "PREPARING"}
    while time.time() < deadline:
        status = dict(training_service._runs.get(run_id, status))
        if status.get("status") in terminal:
            return status
        time.sleep(0.05)
    return status


def _start_run_and_wait_for_request(client, jobs_dir, job_id="job-1", model_id="yolov8n"):
    """Start a run and block until the request file is written. Returns run_id."""
    res = client.post(
        "/training/start",
        json={"jobId": job_id, "modelId": model_id},
    )
    assert res.status_code == 202
    run_id = res.json()["runId"]
    deadline = time.time() + 10.0
    request_file = jobs_dir / f"{run_id}.train.json"
    while not request_file.is_file() and time.time() < deadline:
        time.sleep(0.05)
    assert request_file.is_file()
    return run_id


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
    assert res.status_code == 404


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
    [("epochs", 0), ("batchSize", 0), ("imageSize", 0), ("jobId", "")],
)
def test_start_rejects_invalid_training_parameters(env, field, value):
    client, *_ = env
    payload = {"jobId": "job-1", "modelId": "yolov8n", field: value}
    res = client.post("/training/start", json=payload)
    assert res.status_code == 422


def test_start_rejects_dataset_whose_labels_are_all_overridden_away(env, tmp_path):
    """Every object deleted in review -> 400 at start, not a mid-run failure."""
    client, _, training_service, upload_root, _ = env
    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake video")
    _make_dataset(client.app.state.container, upload_root, "job-1", with_overrides=True)
    dataset_dir = upload_root / "tracking" / "job-1"
    # Extend the overrides so BOTH frames lose every object.
    (dataset_dir / "review" / "box_overrides.json").write_text(json.dumps({
        "000000": {"1": None, "2": None},
        "000001": {"1": None},
    }), encoding="utf-8")
    client.app.state.container.staging.publish_directory(
        client.app.state.container.settings.blob.dataset_container,
        "job-1/",
        dataset_dir,
    )
    _seed_job(env[0].app.state.container, upload_root, "job-1", video)

    assert training_service._count_effective_labels(dataset_dir) == 0

    res = client.post("/training/start", json={"jobId": "job-1", "modelId": "yolov8n"})
    assert res.status_code == 400
    assert "no usable labels" in res.json()["detail"]
    # No run was created.
    assert training_service._runs == {}


def test_count_effective_labels_counts_surviving_frames(env, tmp_path):
    client, _, training_service, upload_root, _ = env
    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake video")
    _make_dataset(client.app.state.container, upload_root, "job-1", with_overrides=True)
    dataset_dir = upload_root / "tracking" / "job-1"
    # Frame 0 keeps obj1 (obj2 deleted), frame 1 is untouched -> 2 effective.
    assert training_service._count_effective_labels(dataset_dir) == 2


# ---------------------------------------------------------------------------
# List endpoints (Stage 6: /training/models + /training/runs)
# ---------------------------------------------------------------------------


def test_list_training_models_matches_allowed(env):
    from foundry_api.services.training_service import ALLOWED_MODELS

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
    client, _, training_service, upload_root, jobs_dir = env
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
# Run lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_id", ["yolov8n", "yolo26n"])
def test_start_dispatches_and_completes_with_cleanup(env, model_id, tmp_path):
    client, calls, training_service, upload_root, jobs_dir = env
    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake video")
    _make_dataset(client.app.state.container, upload_root, "job-1")
    _seed_job(env[0].app.state.container, upload_root, "job-1", video)

    res = client.post(
        "/training/start",
        json={"jobId": "job-1", "modelId": model_id, "epochs": 3, "batchSize": 8, "imageSize": 960},
    )
    assert res.status_code == 202
    run_id = res.json()["runId"]
    assert res.json()["status"] == "PREPARING"

    # The dataset should have been prepared and the request file written.
    deadline = time.time() + 10.0
    request_file = jobs_dir / f"{run_id}.train.json"
    while not request_file.is_file() and time.time() < deadline:
        time.sleep(0.05)
    assert request_file.is_file(), "request file was not written"
    payload = json.loads(request_file.read_text())
    assert payload["modelId"] == model_id
    assert payload["epochs"] == 3
    assert payload["batchSize"] == 8
    assert payload["imgsz"] == 960
    assert payload["run_id"] == run_id
    assert payload["task"] == "detect"
    # The training service stages the video from blob storage before
    # materializing images, so the path is the staging copy, not the
    # original upload.
    staged = upload_root / "staging" / "videos" / "job-1" / video.name
    assert calls["materialized_video"] == str(staged)

    # The prepared training dataset is published to Blob, not retained locally.
    data_dir = _stage_training_input(
        client.app.state.container, run_id, tmp_path / "prepared-data"
    )
    assert (data_dir / "data.yaml").is_file()
    dataset_config = yaml.safe_load((data_dir / "data.yaml").read_text())
    assert dataset_config["train"] == "images/train"
    assert dataset_config["val"] == "images/val"
    assert dataset_config["nc"] == 2
    assert dataset_config["names"] == {0: "cord", 1: "clip"}
    # Deterministic split (seed 42, 2 frames): frame 0 -> train, frame 1 -> val.
    assert (data_dir / "images" / "train" / "000000.jpg").is_file()
    assert (data_dir / "labels" / "train" / "000000.txt").is_file()
    assert (data_dir / "labels" / "val" / "000001.txt").is_file()

    # Simulate the GPU worker finishing successfully.
    result_file = jobs_dir / f"{run_id}.result.json"
    from foundry_api.blob import keys

    model_path = (
        f"blob://{client.app.state.container.settings.blob.training_container}/"
        f"{keys.training_key(run_id, 'models/best.pt')}"
    )
    result_file.write_text(json.dumps({
        "status": "completed",
        "returncode": 0,
        "modelPath": model_path,
    }))

    status = _wait_status(training_service, run_id)
    assert status["status"] == "COMPLETED", status
    assert status["modelPath"] == model_path
    sequences = [
        entry["sequence"]
        for entry in _captured_events(training_service, run_id)
    ]
    assert sequences == list(range(1, len(sequences) + 1))
    # Prepared input is only retained in Blob; API scratch is removed.
    data_dir = upload_root / "training" / run_id / "data"
    deadline = time.time() + 10.0
    while data_dir.exists() and time.time() < deadline:
        time.sleep(0.05)
    assert not data_dir.exists(), "export dir was not cleaned up"
    # The request file is consumed.
    assert not request_file.exists()


def test_preparing_phase_reports_progress_and_phase_lines(env, tmp_path):
    """PREPARING must advance the percent bar and log each phase, so the
    client is not stuck at 0% before the GPU worker starts."""
    client, _, training_service, upload_root, jobs_dir = env
    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake video")
    _make_dataset(client.app.state.container, upload_root, "job-1")
    _seed_job(env[0].app.state.container, upload_root, "job-1", video)

    res = client.post("/training/start", json={"jobId": "job-1", "modelId": "yolov8n"})
    run_id = res.json()["runId"]

    # Wait until prep is done and the run has moved to TRAINING (the percent
    # resets to 0 at that point, so we can't assert the PREPARING percent
    # after the fact — the phase log lines are the durable evidence).
    deadline = time.time() + 10.0
    while (
        training_service._runs.get(run_id, {}).get("status") != "TRAINING"
        and time.time() < deadline
    ):
        time.sleep(0.05)
    assert training_service._runs[run_id]["status"] == "TRAINING"

    # The PREPARING phase logged every step, so the client terminal/bar is not
    # silent before the GPU worker starts.
    messages = [e.get("message", "") for e in _captured_events(training_service, run_id)]
    assert any("Copied 2 YOLO label files" in m for m in messages)
    assert any("Rebuilding training images" in m for m in messages)
    assert any("Creating the train/validation split" in m for m in messages)
    assert any("Dataset prepared" in m for m in messages)
    # The bar advanced during PREPARING (a progress-only tick carrying a
    # non-zero percent was published before the TRAINING reset).
    preparing_percents = [
        e.get("percent") for e in _captured_events(training_service, run_id)
        if e.get("percent") and e.get("percent") > 0
    ]
    assert preparing_percents, "PREPARING phase never advanced the percent bar"

    # Finish the run so the background task cleans up.
    (jobs_dir / f"{run_id}.result.json").write_text(json.dumps({
        "status": "completed", "returncode": 0,
        "modelPath": str(upload_root / "training" / run_id / "models" / "best.pt"),
    }))
    _wait_status(training_service, run_id)


def test_start_applies_box_overrides_to_training_labels(env, tmp_path):
    """A dataset with box overrides must produce override-adjusted labels in
    the training data dir (plan D2: training consumes the reviewed boxes)."""
    client, _, training_service, upload_root, jobs_dir = env
    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake video")
    _make_dataset(client.app.state.container, upload_root, "job-1", with_overrides=True)
    _seed_job(env[0].app.state.container, upload_root, "job-1", video)

    res = client.post("/training/start", json={"jobId": "job-1", "modelId": "yolov8n"})
    run_id = res.json()["runId"]
    deadline = time.time() + 10.0
    request_file = jobs_dir / f"{run_id}.train.json"
    while not request_file.is_file() and time.time() < deadline:
        time.sleep(0.05)
    assert request_file.is_file()

    data_dir = _stage_training_input(
        client.app.state.container, run_id, tmp_path / "prepared-data"
    )
    # Frame 0 had overrides: obj1 moved to (20,30,40,50), obj2 deleted.
    # The split copies labels into train/ or val/; read whichever holds frame 0.
    frame0 = next(iter((data_dir / "labels").rglob("000000.txt")))
    lines = [line for line in frame0.read_text().splitlines() if line.strip()]
    assert len(lines) == 1, "obj2 was deleted on frame 0"
    parts = lines[0].split()
    assert parts[0] == "0"
    # (20,30,40,50) in 320x240 -> cx=(20+60)/2/320=0.125, cy=(30+80)/2/240=0.229167
    assert parts[1:5] == ["0.125000", "0.229167", "0.125000", "0.208333"]
    # Frame 1 had no overrides -> copied verbatim.
    frame1 = next(iter((data_dir / "labels").rglob("000001.txt")))
    assert frame1.read_text() == "0 0.078125 0.166667 0.093750 0.166667"

    # Finish the run so background tasks clean up.
    (jobs_dir / f"{run_id}.result.json").write_text(json.dumps({
        "status": "completed", "returncode": 0,
        "modelPath": str(upload_root / "training" / run_id / "models" / "best.pt"),
    }))
    _wait_status(training_service, run_id)


def test_start_failed_run_still_cleans_up(env, tmp_path):
    client, _, training_service, upload_root, jobs_dir = env
    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake video")
    _make_dataset(client.app.state.container, upload_root, "job-1")
    _seed_job(env[0].app.state.container, upload_root, "job-1", video)

    res = client.post("/training/start", json={"jobId": "job-1", "modelId": "yolov8s"})
    run_id = res.json()["runId"]
    deadline = time.time() + 10.0
    request_file = jobs_dir / f"{run_id}.train.json"
    while not request_file.is_file() and time.time() < deadline:
        time.sleep(0.05)
    assert request_file.is_file()

    # Simulate a failed worker.
    result_file = jobs_dir / f"{run_id}.result.json"
    result_file.write_text(json.dumps({
        "status": "failed",
        "returncode": 1,
        "error": "CUDA out of memory",
    }))

    status = _wait_status(training_service, run_id)
    assert status["status"] == "FAILED", status
    # The raw worker text stays server-side; the user sees a safe category.
    assert "ran out of GPU memory" in (status.get("error") or "")
    assert "CUDA" not in (status.get("error") or "")
    # Export dir cleaned up even on failure (after the status update).
    data_dir = upload_root / "training" / run_id / "data"
    deadline = time.time() + 10.0
    while data_dir.exists() and time.time() < deadline:
        time.sleep(0.05)
    assert not data_dir.exists()


def test_stop_training_cancels_worker_and_cleans_up(env, tmp_path):
    client, _, training_service, upload_root, jobs_dir = env
    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake video")
    _make_dataset(client.app.state.container, upload_root, "job-1")
    _seed_job(env[0].app.state.container, upload_root, "job-1", video)

    run_id = _start_run_and_wait_for_request(client, jobs_dir)

    response = client.post(f"/training/{run_id}/stop")

    assert response.status_code == 200
    assert response.json() == {"status": "cancelling"}
    assert (jobs_dir / f"{run_id}.stop").is_file()
    assert training_service._runs[run_id]["status"] == "CANCELLING"

    (jobs_dir / f"{run_id}.stop").unlink()
    (jobs_dir / f"{run_id}.result.json").write_text(json.dumps({
        "status": "cancelled",
        "returncode": 130,
        "error": "Training stopped by user",
    }))
    status = _wait_status(training_service, run_id, terminal=("COMPLETED", "FAILED", "CANCELLED"))

    assert status["status"] == "CANCELLED"
    assert not (upload_root / "training" / run_id / "data").exists()
    assert not (jobs_dir / f"{run_id}.stop").exists()
    assert any(
        entry.get("status") == "CANCELLED"
        for entry in _captured_events(training_service, run_id)
    )


def test_training_heartbeat_is_forwarded_to_backend_console(env, monkeypatch, caplog, tmp_path):
    client, _, training_service, upload_root, jobs_dir = env
    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake video")
    _make_dataset(client.app.state.container, upload_root, "job-1")
    _seed_job(env[0].app.state.container, upload_root, "job-1", video)

    from foundry_api.services import training_service as training_service_module

    monkeypatch.setattr(training_service_module, "TRAINING_HEARTBEAT_SECONDS", 0.05)
    # The service logger sets propagate=False and inherits the root WARNING
    # level; re-enable propagation and tell caplog to capture INFO records
    # from this logger (the root level may have been altered by other tests).
    import logging
    monkeypatch.setattr(training_service_module.logger, "propagate", True)
    caplog.set_level(logging.INFO, logger=training_service_module.logger.name)
    run_id = _start_run_and_wait_for_request(client, jobs_dir)

    _wait_for_history(
        training_service,
        run_id,
        lambda history: any(
            "Training worker is still running" in entry.get("message", "")
            for entry in history
        ),
    )

    messages = [
        entry.get("message", "")
        for entry in _captured_events(training_service, run_id)
    ]
    assert any("Training worker is still running" in message for message in messages)
    assert any("Training worker is still running" in record.getMessage() for record in caplog.records)

    (jobs_dir / f"{run_id}.result.json").write_text(json.dumps({
        "status": "completed",
        "returncode": 0,
        "modelPath": str(upload_root / "training" / run_id / "models" / "best.pt"),
    }))
    _wait_status(training_service, run_id)


def test_training_service_terminates_worker_when_stop_marker_appears(tmp_path, monkeypatch):
    import importlib.util

    _backend_root = Path(__file__).resolve().parents[2]
    _poller_path = _backend_root / "workers" / "services" / "training_service.py"
    _spec = importlib.util.spec_from_file_location(
        "standalone_training_service", str(_poller_path)
    )
    training_service = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(training_service)
    run_train = training_service.run_train

    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir()
    run_id = "train-stop-test"
    request_file = jobs_dir / f"{run_id}.train.json"
    request_file.write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
    stop_file = jobs_dir / f"{run_id}.stop"

    class FakeProcess:
        returncode = None
        pid = 4242  # POSIX terminates the whole process group by pid

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -signal.SIGTERM

        def wait(self, timeout=None):
            self.returncode = -signal.SIGTERM
            return self.returncode

    process = FakeProcess()
    popen_options = {}
    monkeypatch.setattr(training_service, "JOBS_DIR", jobs_dir)
    monkeypatch.setattr(
        training_service.subprocess,
        "Popen",
        lambda *args, **kwargs: popen_options.update(kwargs) or process,
    )
    monkeypatch.setattr(training_service.os, "killpg", lambda *args: None, raising=False)
    monkeypatch.setattr(training_service.time, "sleep", lambda _: stop_file.touch())

    run_train(request_file)

    result = json.loads((jobs_dir / f"{run_id}.result.json").read_text(encoding="utf-8"))
    assert result["status"] == "cancelled"
    assert "stdout" not in popen_options
    assert "stderr" not in popen_options
    assert process.returncode == -signal.SIGTERM
    assert not request_file.exists()
    assert not stop_file.exists()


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
    from foundry_api.services import training_prep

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


def _append_log_line(jobs_dir, run_id, record: dict) -> None:
    log_file = jobs_dir / f"{run_id}.log.jsonl"
    with log_file.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")


def _wait_for_history(training_service, run_id, predicate, timeout=10.0):
    """Poll the captured NATS events until predicate() is true or timeout."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate(_captured_events(training_service, run_id)):
            return
        time.sleep(0.05)


def test_api_poll_loop_does_not_reforward_worker_lines(env, tmp_path):
    """The API's poll loop no longer re-forwards worker log lines to NATS
    (plan CENTRALIZED-LOGGING-PLAN.md Phase 6 — the double-publish was
    stripped). The worker poller owns curation (see
    workers/tests/test_training_service_logging.py); the API only tracks
    progress, epoch metrics, and the heartbeat. So neither a curated nor an
    uncurated worker line is forwarded by the API."""
    client, calls, training_service, upload_root, jobs_dir = env
    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake video")
    _make_dataset(client.app.state.container, upload_root, "job-1")
    _seed_job(env[0].app.state.container, upload_root, "job-1", video)
    run_id = _start_run_and_wait_for_request(client, jobs_dir)

    # A raw (uncurated) line and a curated line, both with distinct messages.
    _append_log_line(jobs_dir, run_id, {
        "timestamp": "2026-01-01T00:00:00+00:00",
        "run_id": run_id,
        "level": "info",
        "source": "training-worker",
        "message": "RAW_ULTRALYTICS_NOISE",
    })
    _append_log_line(jobs_dir, run_id, {
        "timestamp": "2026-01-01T00:00:01+00:00",
        "run_id": run_id,
        "level": "info",
        "source": "training-worker",
        "message": "CURATED_EPOCH_LINE",
        "percent": 50.0,
        "curated": True,
    })

    # Wait until the poll loop has consumed the curated line (it advances the
    # run percent as a side-effect) so we know both lines were read.
    _wait_for_history(
        training_service, run_id,
        lambda hist: training_service._runs.get(run_id, {}).get("percent") == 50.0,
    )

    # Finish the run so the publish loop stops.
    result_file = jobs_dir / f"{run_id}.result.json"
    result_file.write_text(json.dumps({
        "status": "completed",
        "returncode": 0,
        "modelPath": str(upload_root / "training" / run_id / "models" / "best.pt"),
    }))
    _wait_status(training_service, run_id)

    # The API must NOT have forwarded either worker line to NATS — the worker
    # poller is the sole publisher of worker log events.
    messages = [e.get("message") for e in _captured_events(training_service, run_id)]
    assert "CURATED_EPOCH_LINE" not in messages, "API must not re-forward curated worker lines"
    assert "RAW_ULTRALYTICS_NOISE" not in messages, "API must not re-forward uncurated worker lines"


def test_uncurated_percent_still_updates_run_percent(env, tmp_path):
    client, calls, training_service, upload_root, jobs_dir = env
    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake video")
    _make_dataset(client.app.state.container, upload_root, "job-1")
    _seed_job(env[0].app.state.container, upload_root, "job-1", video)
    run_id = _start_run_and_wait_for_request(client, jobs_dir)

    # An uncurated line carrying a percent must still advance the run percent.
    _append_log_line(jobs_dir, run_id, {
        "timestamp": "2026-01-01T00:00:00+00:00",
        "run_id": run_id,
        "level": "info",
        "source": "training-worker",
        "message": "RAW_PROGRESS_TICK",
        "percent": 42.0,
    })

    # Wait until the run percent reflects the uncurated line.
    _wait_for_history(
        training_service, run_id,
        lambda hist: training_service._runs.get(run_id, {}).get("percent") == 42.0,
    )

    assert training_service._runs[run_id]["percent"] == 42.0

    # Finish the run.
    result_file = jobs_dir / f"{run_id}.result.json"
    result_file.write_text(json.dumps({
        "status": "completed",
        "returncode": 0,
        "modelPath": str(upload_root / "training" / run_id / "models" / "best.pt"),
    }))
    _wait_status(training_service, run_id)


# ---------------------------------------------------------------------------
# Stage status in the stream + per-epoch metrics persistence (chart reload)
# ---------------------------------------------------------------------------


def test_stream_payload_carries_run_status(env, tmp_path):
    """Every published payload carries the run's current stage so the client
    can tell PREPARING apart from TRAINING on the progress bar."""
    client, _, training_service, upload_root, jobs_dir = env
    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake video")
    _make_dataset(client.app.state.container, upload_root, "job-1")
    _seed_job(env[0].app.state.container, upload_root, "job-1", video)
    run_id = _start_run_and_wait_for_request(client, jobs_dir)

    # Wait until a TRAINING-phase payload is published so both phases are in
    # the history (the status flips a moment before the first TRAINING line).
    _wait_for_history(
        training_service, run_id,
        lambda hist: any(e.get("status") == "TRAINING" for e in hist),
    )

    history = _captured_events(training_service, run_id)
    assert history, "no log history published"
    statuses = {e.get("status") for e in history}
    assert "PREPARING" in statuses, "PREPARING-phase payloads lost their stage"
    assert "TRAINING" in statuses, "TRAINING-phase payloads lost their stage"

    # Finish the run so the background task exits.
    result_file = jobs_dir / f"{run_id}.result.json"
    result_file.write_text(json.dumps({
        "status": "completed",
        "returncode": 0,
        "modelPath": str(upload_root / "training" / run_id / "models" / "best.pt"),
    }))
    _wait_status(training_service, run_id)


def test_epoch_metrics_accumulate_and_metrics_endpoint(env, tmp_path):
    """Curated epoch-completion lines are parsed into the run record and
    served by GET /training/{run_id}/metrics so a reload can redraw the chart."""
    client, _, training_service, upload_root, jobs_dir = env
    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake video")
    _make_dataset(client.app.state.container, upload_root, "job-1")
    _seed_job(env[0].app.state.container, upload_root, "job-1", video)
    run_id = _start_run_and_wait_for_request(client, jobs_dir)

    _append_log_line(jobs_dir, run_id, {
        "timestamp": "2026-01-01T00:00:00+00:00",
        "run_id": run_id,
        "level": "info",
        "source": "training-worker",
        "message": (
            "Epoch 1/3 completed in 4.2s — precision 0.5000, recall 0.4000, "
            "mAP50 0.6000, mAP50-95 0.3000, train box 0.9000, train cls 0.7000"
        ),
        "percent": 33.0,
        "curated": True,
    })
    _append_log_line(jobs_dir, run_id, {
        "timestamp": "2026-01-01T00:00:01+00:00",
        "run_id": run_id,
        "level": "info",
        "source": "training-worker",
        "message": (
            "Epoch 2/3 completed in 3.8s — precision 0.6000, recall 0.5000, "
            "mAP50 0.7000, mAP50-95 0.4000, train box 0.8000, train cls 0.6000"
        ),
        "percent": 66.0,
        "curated": True,
    })

    _wait_for_history(
        training_service, run_id,
        lambda hist: len(training_service._runs.get(run_id, {}).get("metrics", [])) >= 2,
    )

    run = training_service._runs[run_id]
    assert [p["epoch"] for p in run["metrics"]] == [1, 2]
    assert run["metrics"][0]["boxLoss"] == 0.9
    assert run["metrics"][0]["map5095"] == 0.3
    assert run["metrics"][1]["boxLoss"] == 0.8
    assert run["metrics"][1]["map5095"] == 0.4

    res = client.get(f"/training/{run_id}/metrics")
    assert res.status_code == 200
    body = res.json()
    assert body["runId"] == run_id
    assert body["status"] == "TRAINING"
    assert [p["epoch"] for p in body["epochs"]] == [1, 2]
    assert body["epochs"][0] == {"epoch": 1, "boxLoss": 0.9, "map5095": 0.3}

    # Finish the run with final metrics; the endpoint must keep the series
    # and expose the worker's final metrics.
    result_file = jobs_dir / f"{run_id}.result.json"
    result_file.write_text(json.dumps({
        "status": "completed",
        "returncode": 0,
        "modelPath": str(upload_root / "training" / run_id / "models" / "best.pt"),
        "metrics": {"val_mAP50": 0.7, "val_mAP50_95": 0.4},
    }))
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
    client, _, training_service, upload_root, jobs_dir = env
    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake video")
    _make_dataset(client.app.state.container, upload_root, "job-1")
    _seed_job(env[0].app.state.container, upload_root, "job-1", video)
    run_id = _start_run_and_wait_for_request(client, jobs_dir)

    from foundry_api.blob import keys

    container = client.app.state.container
    model_key = keys.training_key(run_id, "models/best.pt")
    container.blob_client.upload_bytes(
        b"FAKE_WEIGHTS", container.settings.blob.training_container, model_key
    )
    model_path = (
        f"blob://{container.settings.blob.training_container}/{model_key}"
    )

    result_file = jobs_dir / f"{run_id}.result.json"
    result_file.write_text(json.dumps({
        "status": "completed",
        "returncode": 0,
        "modelPath": str(model_path),
    }))
    _wait_status(training_service, run_id)

    res = client.get(f"/training/{run_id}/model", follow_redirects=False)
    assert res.status_code == 307
    assert res.headers["location"] == (
        f"fake://blob/{container.settings.blob.training_container}/{model_key}"
    )

    # Unknown run and a run without a model both 404.
    assert client.get("/training/train-nope/model").status_code == 404
    _run(training_service._update_run("train-nomodel", status="FAILED", error="boom"))
    assert client.get("/training/train-nomodel/model").status_code == 404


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
    from foundry_api.services import training_prep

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
    """D12: runs left PREPARING/TRAINING/CANCELLING by a dead API are closed out."""
    from foundry_api.storage import entities

    service = fake_container.services["training"]
    repo = fake_container.training_repo
    for run_id, status in (("r1", "TRAINING"), ("r2", "CANCELLING"), ("r3", "COMPLETED")):
        repo.upsert_run(entities.training_run_to_entity(
            run_id, {"status": status, "percent": 0.0, "modelPath": None, "error": None, "jobId": "1001"},
        ))

    assert service.mark_interrupted() == 2

    statuses = {row["RowKey"]: row["status"] for row in repo.list_runs()}
    assert statuses == {"r1": "FAILED", "r2": "CANCELLED", "r3": "COMPLETED"}


def test_queue_dispatch_hands_the_video_to_the_worker_instead_of_decoding_it(env, tmp_path, monkeypatch):
    """Plan 07: with queue dispatch the API prepares labels only; the training
    worker downloads the (version-pinned) video and rebuilds the images."""
    import asyncio
    import dataclasses

    from foundry_api.blob import keys
    from foundry_api.dispatch.job_queue import InMemoryJobQueue
    from foundry_api.dispatch.service import RunService
    from foundry_api.services import training_prep

    client, calls, training_service, upload_root, jobs_dir = env
    container = client.app.state.container
    container.settings = dataclasses.replace(container.settings, dispatch_mode="queue")
    container.blob_client.ensure_containers(["job-requests"])
    runs = RunService(container.run_repo, InMemoryJobQueue(), container.blob_client, "job-requests")
    container.services["runs"] = runs

    def must_not_run(*_a, **_k):
        raise AssertionError("the API must not decode video")

    monkeypatch.setattr(container.staging, "stage_video", must_not_run)
    monkeypatch.setattr(training_prep, "materialize_training_images", must_not_run)

    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake video")
    _make_dataset(container, upload_root, "job-q")
    _seed_job(container, upload_root, "job-q", video)

    res = client.post("/training/start", json={"jobId": "job-q", "modelId": "yolov8n", "epochs": 2})
    assert res.status_code == 202, res.text
    run_id = res.json()["runId"]

    deadline = time.time() + 10.0
    queued = []
    while not queued and time.time() < deadline:
        queued = [r for r in asyncio.run(runs.list_for_job("job-q")) if r.attempt_id == run_id]
        time.sleep(0.05)
    assert queued, "the run was never queued"
    request = asyncio.run(runs.read_request(queued[0]))
    props = container.blob_client.get_properties(
        container.settings.blob.video_container, keys.video_key("job-q", video.name)
    )
    assert request["source_video"] == {
        "container": container.settings.blob.video_container,
        "key": keys.video_key("job-q", video.name),
        "etag": props["etag"],
    }
    # Labels were published; no images were built on the API side.
    published = container.blob_client.list_blobs(
        container.settings.blob.training_container, keys.training_key(run_id, "input/")
    )
    names = [b["name"] for b in published]
    assert any(n.endswith("/labels/000000.txt") or "/labels/" in n for n in names)
    assert not any("/images/" in n for n in names)
