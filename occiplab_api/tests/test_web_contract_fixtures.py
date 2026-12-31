"""The web app's test fixtures are real API responses.

The React app's tests feed it these files, so they can only describe what the API
really sends. This test regenerates them from the running app and fails when they
differ, so an API change that would break the web app shows up here. To refresh after
an intended change, delete the file and run the test once (it writes the new one and
fails, telling you to review and commit it).
"""

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cvf_core.domain.models import ObjectTrack, TrackingJob, TrackingJobStatus
from cvf_core.domain.training_results import epoch_point, metrics_series_document
from occiplab_api.storage import entities
from occiplab_api.tests.test_published_api import _ready
from occiplab_api.tests.test_training_comparison import _seed_run, _store_document
from occiplab_api.tests.test_versions_api import JOB, env  # noqa: F401  (env is a fixture)

# The UI's fixture folder: the monorepo's web/src/test/fixtures, or another checkout pointed at by UI_FIXTURES_DIR.
FIXTURES = Path(os.environ["UI_FIXTURES_DIR"]) if os.environ.get("UI_FIXTURES_DIR") else (
    Path(__file__).resolve().parents[3] / "web" / "src" / "test" / "fixtures")


def _seed(c, job_id, status, **extra):
    from occiplab_api.auth.service import USER_ID_BASE

    job = TrackingJob(
        job_id=job_id, video_file=f"clip-{job_id}.mp4", output_dir="x", objects=[], status=status,
        draft=extra.pop("draft", False), created_at="2026-11-14T00:00:00+00:00",
        updated_at="2026-11-14T00:00:00+00:00", user_id=USER_ID_BASE, **extra,
    )
    c.job_repo.upsert(entities.job_to_entity(job))


@pytest.fixture()
def api(fake_container):
    from occiplab_api.main import app

    _seed(fake_container, "1001", TrackingJobStatus.COMPLETED)
    _seed(fake_container, "1002", TrackingJobStatus.TRACKING, progress=42.0, current_frame=126, total_frames=300)
    _seed(fake_container, "1003", TrackingJobStatus.QUEUED, draft=True)
    with TestClient(app) as client:
        yield client


def _check(name: str, body) -> None:
    if not FIXTURES.is_dir():
        pytest.skip("UI_FIXTURES_DIR is not set and there is no web/src/test/fixtures folder")
    path = FIXTURES / name
    text = json.dumps(body, indent=2, sort_keys=True) + "\n"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        pytest.fail(f"Wrote {path}; review it and commit it, then run the test again.")
    assert path.read_text(encoding="utf-8") == text, (
        f"{name} no longer matches what the API sends. If that is intended, delete the file and rerun."
    )


def test_job_list(api):
    res = api.get("/api/v1/jobs", params={"limit": 20})
    assert res.status_code == 200
    _check("jobs-list.json", res.json())


def test_job_workspace(api):
    res = api.get("/api/v1/jobs/1001", params={"include": "classes,objects,workflow,video,media,quality"})
    assert res.status_code == 200
    _check("job-workspace.json", res.json())


def test_not_found_problem(api):
    res = api.get("/api/v1/jobs/9999")
    assert res.status_code == 404
    body = res.json()
    body["traceId"] = "trace-id"  # varies per request
    _check("problem-not-found.json", body)


OBJECT = {
    "object_id": 1, "class_id": 0, "class_name": "car", "start_frame": 12,
    "initial_bbox": {"x1": 10, "y1": 20, "x2": 110, "y2": 90},
    "reanchors": [{"frame": 40, "bbox": {"x1": 30, "y1": 25, "x2": 140, "y2": 100}}],
}


def _seed_annotations(c):
    tracked = ObjectTrack.from_dict(OBJECT)
    tracked.track_state = "tracked"  # job 1001 is a finished run, so its object has results
    c.object_repo.upsert(entities.object_to_entity("1001", tracked))
    c.class_repo.upsert(entities.class_to_entity("1001", {"id": "0", "name": "car", "color": "#ef4444"}))


def test_annotated_workspace(api, fake_container):
    _seed_annotations(fake_container)
    res = api.get("/api/v1/jobs/1001", params={"include": "classes,objects,workflow"})
    assert res.status_code == 200
    body = res.json()
    assert res.headers.get("etag")
    _check("job-workspace-annotated.json", body)


def test_saving_annotations(api, fake_container):
    _seed_annotations(fake_container)
    first = api.get("/api/v1/jobs/1001/annotations")
    etag = first.headers["etag"]
    objects = [{
        "objectId": 1, "classId": 0, "className": "car", "startFrame": 12,
        "initialBbox": {"x1": 10, "y1": 20, "x2": 110, "y2": 90},
        "reanchors": [{"frame": 40, "bbox": {"x1": 30, "y1": 25, "x2": 140, "y2": 100}}],
    }]
    saved = api.put("/api/v1/jobs/1001/annotations", json={"objects": objects}, headers={"If-Match": etag})
    assert saved.status_code == 200, saved.text
    _check("annotations-saved.json", saved.json())
    stale = api.put("/api/v1/jobs/1001/annotations", json={"objects": objects}, headers={"If-Match": 'W/"stale"'})
    assert stale.status_code == 412
    body = stale.json()
    body["traceId"] = "trace-id"
    _check("problem-stale.json", body)
    missing = api.put("/api/v1/jobs/1001/annotations", json={"objects": objects})
    assert missing.status_code == 428


def _seed_trackable(c, job_id="1004"):
    from occiplab_api.auth.service import USER_ID_BASE

    job = TrackingJob(
        job_id=job_id, video_file="clip.mp4", output_dir="x", objects=[], status=TrackingJobStatus.QUEUED, draft=True,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00", user_id=USER_ID_BASE,
    )
    c.job_repo.upsert(entities.job_to_entity(job))
    c.object_repo.upsert(entities.object_to_entity(job_id, ObjectTrack.from_dict(OBJECT)))
    c.class_repo.upsert(entities.class_to_entity(job_id, {"id": "0", "name": "car", "color": "#ef4444"}))


def _normalise_run(body: dict) -> dict:
    # Ids and times differ on every run.
    for key in ("runId", "queuedAt", "startedAt", "finishedAt"):
        if body.get(key):
            body[key] = f"<{key}>"
    return body


def test_tracking_run(api, fake_container):
    _seed_trackable(fake_container)
    started = api.post("/api/v1/jobs/1004/tracking-runs", json={"modelId": "-1"}, headers={"Idempotency-Key": "k1"})
    assert started.status_code == 202, started.text
    run_id = started.json()["runId"]
    _check("tracking-run-started.json", _normalise_run(started.json()))
    got = api.get(f"/api/v1/jobs/1004/tracking-runs/{run_id}")
    assert got.status_code == 200
    listed = api.get("/api/v1/jobs/1004/tracking-runs")
    assert listed.status_code == 200
    body = listed.json()
    _check("tracking-runs-list.json", [_normalise_run(i) for i in body] if isinstance(body, list) else {
        **body, "items": [_normalise_run(i) for i in body.get("items", [])]})
    again = api.post("/api/v1/jobs/1004/tracking-runs", json={"modelId": "-1"})
    assert again.status_code == 409
    body = again.json()
    body["traceId"] = "trace-id"
    _check("problem-already-running.json", body)


def test_tracking_models(api):
    res = api.get("/api/v1/catalog/tracking-models")
    assert res.status_code == 200
    _check("tracking-models.json", res.json())


def test_quality_issues_and_actions(api, fake_container):
    import asyncio

    from occiplab_api.tests.test_training_routes import _make_dataset

    _seed_annotations(fake_container)
    _make_dataset(fake_container, Path(fake_container.settings.upload_dir), "1001")
    issues = [
        {"frameId": "000000", "fileName": "000000.jpg", "errors": ["obj1: empty mask"], "warnings": [], "status": "pending"},
        {"frameId": "000020", "fileName": "000020.jpg", "errors": ["obj1: large center jump"], "warnings": ["x"], "status": "pending"},
    ]
    asyncio.run(fake_container.services["quality"].persist_reannotation(
        "1001", {"totalFrames": 40, "goodFrames": 38, "flaggedFrames": 2}, issues))
    listed = api.get("/api/v1/jobs/1001/quality-issues", params={"limit": 50})
    assert listed.status_code == 200
    _check("quality-issues.json", listed.json())
    changed = api.patch("/api/v1/jobs/1001/quality-issues", json={"action": "ignore", "frameIds": ["000000"]})
    assert changed.status_code == 200, changed.text
    _check("quality-issues-changed.json", changed.json())


def test_review_frame_and_reanchor(api, fake_container):
    from occiplab_api.tests.test_training_routes import _make_dataset

    _seed_annotations(fake_container)
    _make_dataset(fake_container, Path(fake_container.settings.upload_dir), "1001")
    frame = api.get("/api/v1/jobs/1001/review/frames/0")
    assert frame.status_code == 200, frame.text
    body = frame.json()
    if body["imageUrl"]:  # the picture's ETag differs on every run
        body["imageUrl"] = body["imageUrl"].split("&v=")[0] + "&v=<etag>"
    _check("review-frame.json", body)

    started = api.post("/api/v1/jobs/1001/reanchors", json={"items": [
        {"objectId": 1, "startFrame": 0, "bbox": {"x1": 12, "y1": 22, "x2": 112, "y2": 92}}]})
    assert started.status_code == 202, started.text
    body = started.json()
    op = body["operationId"]
    body["operationId"] = "<operationId>"
    _check("reanchor-started.json", body)
    got = api.get(f"/api/v1/jobs/1001/reanchors/{op}")
    assert got.status_code == 200
    body = got.json()
    body["operationId"] = "<operationId>"
    _check("reanchor-status.json", body)


def test_job_logs_and_stream(fake_container):
    """A page of history and the SSE frames of the same events, as the terminal reads them."""
    import asyncio

    from occiplab_api.auth.service import USER_ID_BASE
    from occiplab_api.realtime.hub import RealtimeHub, stream_events
    from occiplab_api.realtime.publisher import EventPublisher, job_events_key
    from occiplab_api.realtime.streams import InMemoryStreams

    backend = InMemoryStreams()
    fake_container.events = EventPublisher(backend)
    fake_container.realtime_hub = RealtimeHub(backend)
    _seed_trackable(fake_container, "1005")
    events = [
        {"jobId": "1005", "ts": "2026-11-14T10:00:00+00:00", "scope": "tracking", "type": "log", "level": "info",
         "event": "tracking.started", "message": "Worker process starting", "attemptId": "A1"},
        {"jobId": "1005", "ts": "2026-11-14T10:00:05+00:00", "scope": "tracking", "type": "progress", "level": "info",
         "event": "tracking.progress", "message": "Progress: 30/300 frames (10%).", "attemptId": "A1",
         "data": {"percent": 10.0, "currentFrame": 30, "totalFrames": 300, "stage": "tracking"}},
    ]
    for event in events:
        asyncio.run(fake_container.events.publish(USER_ID_BASE, event))

    def stable(text: str) -> str:
        import re

        ids = {}
        def swap(match):
            return ids.setdefault(match.group(0), f"{1700000000000 + len(ids)}-0")
        return re.sub(r"\b\d{13}-\d+\b", swap, text)

    with TestClient(__import__("occiplab_api.main", fromlist=["app"]).app) as client:
        page = client.get("/api/v1/jobs/1005/logs", params={"limit": 50})
        assert page.status_code == 200, page.text
        _check("job-logs.json", json.loads(stable(json.dumps(page.json()))))

    async def frames():
        out = []
        gen = stream_events(
            fake_container.realtime_hub, backend, job_events_key(fake_container.events.key_prefix, "1005"), "0-0",
            catchup_max=100, heartbeat_seconds=60, expires_at=None,
        )
        async for frame in gen:
            if frame.startswith(":"):
                continue
            out.append(frame)
            if len(out) == 2:
                break
        await gen.aclose()
        return out

    _check("job-events-stream.json", json.loads(stable(json.dumps(asyncio.run(frames())))))


def _without_sizes(body):
    """Byte sizes of the dataset files depend on the platform (line endings in text files, the zlib and Pillow
    build that compresses the PNG masks), so they are set to 0 before the comparison."""
    if isinstance(body, dict):
        return {k: 0 if k in ("sizeBytes", "totalBytes") else _without_sizes(v) for k, v in body.items()}
    if isinstance(body, list):
        return [_without_sizes(v) for v in body]
    return body


def test_dataset_browser(api, fake_container):
    from occiplab_api.tests.test_training_routes import _make_dataset

    _seed_annotations(fake_container)
    _make_dataset(fake_container, Path(fake_container.settings.upload_dir), "1001")
    summary = api.get("/api/v1/jobs/1001/dataset")
    assert summary.status_code == 200, summary.text
    _check("dataset-summary.json", _without_sizes(summary.json()))
    top = api.get("/api/v1/jobs/1001/dataset/files")
    assert top.status_code == 200
    _check("dataset-files-top.json", _without_sizes(top.json()))
    folder = api.get("/api/v1/jobs/1001/dataset/files", params={"path": "previews", "limit": 2})
    assert folder.status_code == 200, folder.text
    _check("dataset-files-folder.json", _without_sizes(folder.json()))


def test_training_runs(api, fake_container, monkeypatch):
    """Training is dispatched to a GPU worker, so the service is stubbed with the data a real run reports."""
    from occiplab_api.services.training_service import TrainingService

    runs = {"run-1": {
        "runId": "run-1", "status": "TRAINING", "percent": 40.0, "jobId": "1001", "modelId": "yolo26n",
        "modelPath": None, "error": None, "startedAt": "2026-11-14T00:00:00+00:00", "finishedAt": None,
    }}

    async def start(self, job_id, model_id, family, parameters, preset, preset_changed, version_id=None, owner_user_id=None):
        return "run-1"

    async def list_runs(self, job_ids=None):
        return [r for r in runs.values() if job_ids is None or r["jobId"] in job_ids]

    async def run_job(self, run_id):
        return "1001" if run_id in runs else None

    async def metrics(self, run_id):
        return {"runId": run_id, "status": "TRAINING", "modelPath": None, "error": None, "finalMetrics": None,
                "epochs": [{"epoch": 1, "boxLoss": 1.2, "map5095": 0.1}, {"epoch": 2, "boxLoss": 0.9, "map5095": 0.25}]}

    for name, fn in [("start_training", start), ("list_runs", list_runs), ("get_run_job_id", run_job),
                     ("get_run_metrics", metrics)]:
        monkeypatch.setattr(TrainingService, name, fn)
    started = api.post("/api/v1/jobs/1001/training-runs", json={"modelId": "yolo26n", "epochs": 5})
    assert started.status_code == 202, started.text
    _check("training-run-started.json", started.json())
    _check("training-runs-list.json", api.get("/api/v1/training-runs", params={"jobId": "1001"}).json())
    detail = api.get("/api/v1/training-runs/run-1", params={"include": "metrics"})
    assert detail.status_code == 200, detail.text
    _check("training-run-detail.json", detail.json())
    _check("training-models.json", api.get("/api/v1/catalog/training-models").json())
    _check("training-contract.json", api.get("/api/v1/catalog/training-contract").json())


def _detect_series(base, step, peak):
    """A 20-epoch detection series: map5095 climbs to ``peak`` then eases off, the losses fall."""
    points = []
    for i in range(1, 21):
        map5095 = base + step * min(i, peak) - 0.005 * max(0, i - peak)
        points.append(epoch_point(i, {
            "trainBoxLoss": round(1.5 - 0.055 * i, 4),
            "valBoxLoss": round(1.6 - 0.055 * i, 4),
            "map5095": round(map5095, 4),
        }))
    return points


def test_training_comparison(env):
    """The comparison of two finished detection runs of one version: the shape the UI's compare screen reads."""
    client, container = env
    version = _ready(client)
    ds, vid = version["datasetId"], version["versionId"]

    # Two finished detection runs of the published version, each with a full 20-epoch metrics series.
    for run_id, started, finished in (("train-a", "2026-11-19T10:00:00+00:00", "2026-11-19T11:00:00+00:00"),
                                      ("train-b", "2026-11-19T12:00:00+00:00", "2026-11-19T13:00:00+00:00")):
        _seed_run(container.services["training"], run_id, annotationJobId=JOB, versionId=vid,
                   modelId="yolov8n", settings={"family": "ultralytics.detect", "task": "detect"},
                   startedAt=started, finishedAt=finished, resultDocuments=["metrics-series"])
    _store_document(container, "train-a", "metrics-series",
                    metrics_series_document(_detect_series(0.05, 0.02, 20), {"map5095": 0.45}, best_epoch=20))
    _store_document(container, "train-b", "metrics-series",
                    metrics_series_document(_detect_series(0.03, 0.026, 18), {"map5095": 0.498}, best_epoch=18))

    res = client.get(f"/api/v1/datasets/{ds}/versions/{vid}/training-comparison",
                     params=[("run", "train-a"), ("run", "train-b")])
    assert res.status_code == 200, res.text
    body = res.json()
    body["datasetId"] = "<datasetId>"  # random per run
    body["versionId"] = "<versionId>"
    _check("training-comparison.json", body)
