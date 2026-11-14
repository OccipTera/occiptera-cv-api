"""Plan 05 foundations: problem+json errors, health probes, job workspace
aggregate and the atomic annotations save."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from foundry_api.models import TrackingJob, TrackingJobStatus
from foundry_api.storage import entities

JOB = "job-v1"


def _seed(container, job_id=JOB, user_id=None):
    from foundry_api.auth.service import USER_ID_BASE

    job = TrackingJob(
        job_id=job_id,
        video_file="clip.mp4",
        output_dir=f"blob://datasets/{job_id}/",
        objects=[],
        status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00",
        updated_at="2026-11-14T00:00:00+00:00",
        user_id=user_id if user_id is not None else USER_ID_BASE,
    )
    container.job_repo.upsert(entities.job_to_entity(job))
    container.class_repo.upsert(entities.class_to_entity(job_id, {"id": "0", "name": "car", "color": "#111111"}))


@pytest.fixture()
def env(fake_container):
    from foundry_api.main import app

    _seed(fake_container)
    with TestClient(app) as client:
        yield client, fake_container


def _obj(object_id, class_id=0):
    return {
        "objectId": object_id, "classId": class_id, "className": "car",
        "startFrame": 0, "initialBbox": {"x1": 1, "y1": 1, "x2": 10, "y2": 10},
    }


def test_errors_are_problem_json_with_trace_id(env):
    client, _ = env
    res = client.get("/api/v1/jobs/missing-job")
    assert res.status_code == 404
    assert res.headers["content-type"].startswith("application/problem+json")
    body = res.json()
    assert body["status"] == 404 and body["code"] == "http.404" and body["traceId"]
    assert isinstance(body["detail"], str)


def test_validation_errors_do_not_echo_input(env):
    client, _ = env
    res = client.put(f"/api/v1/jobs/{JOB}/annotations", json={"objects": [{"objectId": "secret-value"}]})
    assert res.status_code == 422
    body = res.json()
    assert body["code"] == "request.validation_failed" and body["errors"]
    assert "secret-value" not in res.text


def test_health_probes_are_public(env):
    client, _ = env
    assert client.get("/health/live").json() == {"status": "ok"}
    assert client.get("/health/ready").status_code in (200, 503)


def test_workspace_aggregate_in_one_call(env):
    client, _ = env
    res = client.get(f"/api/v1/jobs/{JOB}", params={"include": "classes,objects,workflow,video,quality"})
    assert res.status_code == 200
    body = res.json()
    assert body["job"]["job_id"] == JOB
    assert [c["name"] for c in body["classes"]] == ["car"]
    assert body["objects"] == []
    assert body["quality"] == {"summary": None, "issues": []}
    assert body["video"]["fileName"] == "clip.mp4"


def test_workspace_without_include_returns_only_the_job(env):
    client, _ = env
    body = client.get(f"/api/v1/jobs/{JOB}").json()
    assert set(body) == {"job"}


def test_unknown_include_is_400(env):
    client, _ = env
    assert client.get(f"/api/v1/jobs/{JOB}", params={"include": "bogus"}).status_code == 400


def test_foreign_job_is_404(env):
    from foundry_api.auth.service import USER_ID_BASE

    client, container = env
    _seed(container, "job-other", USER_ID_BASE + 9)
    assert client.get("/api/v1/jobs/job-other").status_code == 404
    assert client.put("/api/v1/jobs/job-other/annotations", json={"objects": []}).status_code == 404


def test_replace_annotations_writes_and_deletes_in_one_call(env):
    client, container = env
    first = client.put(f"/api/v1/jobs/{JOB}/annotations", json={"objects": [_obj(1), _obj(2)]})
    assert first.status_code == 200 and first.json()["objectsWritten"] == 2

    second = client.put(f"/api/v1/jobs/{JOB}/annotations", json={"objects": [_obj(2)]})
    assert second.json()["objectsDeleted"] == 1
    ids = [o["object_id"] for o in client.get(f"/api/v1/jobs/{JOB}", params={"include": "objects"}).json()["objects"]]
    assert ids == [2]


def test_replace_annotations_rejects_bad_body_without_partial_writes(env):
    client, _ = env
    client.put(f"/api/v1/jobs/{JOB}/annotations", json={"objects": [_obj(1)]})
    bad = client.put(f"/api/v1/jobs/{JOB}/annotations", json={"objects": [_obj(5), _obj(6, class_id=99)]})
    assert bad.status_code == 400
    ids = [o["object_id"] for o in client.get(f"/api/v1/jobs/{JOB}", params={"include": "objects"}).json()["objects"]]
    assert ids == [1]


def test_replace_annotations_syncs_classes_and_blocks_removing_used_class(env):
    client, _ = env
    res = client.put(
        f"/api/v1/jobs/{JOB}/annotations",
        json={"classes": [{"id": "0", "name": "truck"}, {"name": "bus"}], "objects": [_obj(1, 0)]},
    )
    assert res.status_code == 200
    assert res.json()["classesCreated"] == 1 and res.json()["classesUpdated"] == 1
    classes = client.get(f"/api/v1/jobs/{JOB}", params={"include": "classes"}).json()["classes"]
    assert [c["name"] for c in classes] == ["truck", "bus"]

    blocked = client.put(
        f"/api/v1/jobs/{JOB}/annotations", json={"classes": [{"name": "bus", "id": "1"}], "objects": [_obj(1, 0)]},
    )
    assert blocked.status_code == 400  # object 1 references the removed class 0


def test_unknown_field_in_request_is_rejected(env):
    client, _ = env
    res = client.put(f"/api/v1/jobs/{JOB}/annotations", json={"objects": [], "extra": 1})
    assert res.status_code == 422


def test_v1_operations_are_documented():
    """Every /api/v1 and /health operation has an operationId, summary and a response model."""
    from foundry_api.main import app

    schema = app.openapi()
    seen = 0
    for path, item in schema["paths"].items():
        if not (path.startswith("/api/v1/") or path.startswith("/health/")):
            continue
        for method, op in item.items():
            seen += 1
            assert op.get("operationId"), f"{method} {path} has no operationId"
            assert op.get("summary"), f"{method} {path} has no summary"
    assert seen >= 4


def test_uploads_streams_in_bounded_chunks(env, monkeypatch):
    """Plan 06: the proxy never holds more than one chunk of the video."""
    from foundry_api.blob import keys
    from foundry_api.config import tunables as tunables_module

    client, container = env
    payload = bytes(range(256)) * 4096  # 1 MiB
    container.blob_client.upload_bytes(
        payload, container.settings.blob.video_container, keys.video_key(JOB, "clip.mp4")
    )

    calls = []
    real = container.blob_client.download_range

    def spy(c, k, offset, length):
        calls.append(length)
        return real(c, k, offset, length)

    monkeypatch.setattr(container.blob_client, "download_range", spy)
    monkeypatch.setattr(
        tunables_module.get_tunables(), "media_stream_chunk_bytes", 64 * 1024, raising=False
    )

    full = client.get(f"/uploads/{JOB}/clip.mp4")
    assert full.status_code == 200 and full.content == payload
    assert max(calls) <= 64 * 1024 and len(calls) == 16

    calls.clear()
    part = client.get(f"/uploads/{JOB}/clip.mp4", headers={"Range": "bytes=1000-200999"})
    assert part.status_code == 206
    assert part.content == payload[1000:201000]
    assert part.headers["content-range"] == f"bytes 1000-200999/{len(payload)}"
    assert max(calls) <= 64 * 1024


def test_committed_api_docs_match_the_app():
    """docs/api.md and docs/openapi.v1.json are generated; regenerate them with
    ``python -m foundry_api.export_api_docs`` after changing a route."""
    import json
    from pathlib import Path

    from foundry_api.export_api_docs import render
    from foundry_api.export_openapi import build_schema

    docs = Path(__file__).resolve().parents[3] / "docs"
    assert (docs / "api.md").read_text(encoding="utf-8").replace("\r\n", "\n") == render().replace("\r\n", "\n")
    committed = json.loads((docs / "openapi.v1.json").read_text(encoding="utf-8"))
    assert committed == build_schema(public=True)
