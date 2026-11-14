"""The web app's test fixtures are real API responses (plan 11 §7).

The React app's tests feed it these files, so they can only describe what the API
really sends. This test regenerates them from the running app and fails when they
differ, so an API change that would break the web app shows up here. To refresh after
an intended change, delete the file and run the test once (it writes the new one and
fails, telling you to review and commit it).
"""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from foundry_api.models import ObjectTrack, TrackingJob, TrackingJobStatus
from foundry_api.storage import entities

FIXTURES = Path(__file__).resolve().parents[3] / "web" / "src" / "test" / "fixtures"


def _seed(c, job_id, status, **extra):
    from foundry_api.auth.service import USER_ID_BASE

    job = TrackingJob(
        job_id=job_id, video_file=f"clip-{job_id}.mp4", output_dir="x", objects=[], status=status,
        draft=extra.pop("draft", False), created_at="2026-11-14T00:00:00+00:00",
        updated_at="2026-11-14T00:00:00+00:00", user_id=USER_ID_BASE, **extra,
    )
    c.job_repo.upsert(entities.job_to_entity(job))


@pytest.fixture()
def api(fake_container):
    from foundry_api.main import app

    _seed(fake_container, "1001", TrackingJobStatus.COMPLETED)
    _seed(fake_container, "1002", TrackingJobStatus.TRACKING, progress=42.0, current_frame=126, total_frames=300)
    _seed(fake_container, "1003", TrackingJobStatus.QUEUED, draft=True)
    with TestClient(app) as client:
        yield client


def _check(name: str, body) -> None:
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
    c.object_repo.upsert(entities.object_to_entity("1001", ObjectTrack.from_dict(OBJECT)))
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
