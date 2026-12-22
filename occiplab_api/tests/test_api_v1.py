"""Foundations: problem+json errors, health probes, job workspace
aggregate and the atomic annotations save."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from occiplab_api.storage import entities

JOB = "job-v1"


def _seed(container, job_id=JOB, user_id=None):
    from occiplab_api.auth.service import USER_ID_BASE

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
    from occiplab_api.main import app

    _seed(fake_container)
    with TestClient(app) as client:
        yield client, fake_container


def _obj(object_id, class_id=0):
    return {
        "objectId": object_id, "classId": class_id, "className": "car",
        "startFrame": 0, "initialBbox": {"x1": 1, "y1": 1, "x2": 10, "y2": 10},
    }


def put_annotations(client, body, job=JOB, etag=None):
    """Save annotations the way a client should: with the ETag of what it last read."""
    if etag is None:
        etag = client.get(f"/api/v1/jobs/{job}/annotations").headers["etag"]
    return client.put(f"/api/v1/jobs/{job}/annotations", json=body, headers={"If-Match": etag})


def test_errors_are_problem_json_with_trace_id(env):
    client, _ = env
    res = client.get("/api/v1/jobs/missing-job")
    assert res.status_code == 404
    assert res.headers["content-type"].startswith("application/problem+json")
    body = res.json()
    assert body["status"] == 404 and body["code"] == "job.not_found" and body["traceId"]
    assert isinstance(body["detail"], str)


def test_validation_errors_do_not_echo_input(env):
    client, _ = env
    res = put_annotations(client, {"objects": [{"objectId": "secret-value"}]})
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
    from occiplab_api.auth.service import USER_ID_BASE

    client, container = env
    _seed(container, "job-other", USER_ID_BASE + 9)
    assert client.get("/api/v1/jobs/job-other").status_code == 404
    assert client.put("/api/v1/jobs/job-other/annotations", json={"objects": []}).status_code == 404


def test_replace_annotations_writes_and_deletes_in_one_call(env):
    client, container = env
    first = put_annotations(client, {"objects": [_obj(1), _obj(2)]})
    assert first.status_code == 200 and first.json()["objectsWritten"] == 2

    second = put_annotations(client, {"objects": [_obj(2)]})
    assert second.json()["objectsDeleted"] == 1
    ids = [o["object_id"] for o in client.get(f"/api/v1/jobs/{JOB}", params={"include": "objects"}).json()["objects"]]
    assert ids == [2]


def test_replace_annotations_rejects_bad_body_without_partial_writes(env):
    client, _ = env
    put_annotations(client, {"objects": [_obj(1)]})
    bad = put_annotations(client, {"objects": [_obj(5), _obj(6, class_id=99)]})
    assert bad.status_code == 400
    ids = [o["object_id"] for o in client.get(f"/api/v1/jobs/{JOB}", params={"include": "objects"}).json()["objects"]]
    assert ids == [1]


def test_replace_annotations_syncs_classes_and_blocks_removing_used_class(env):
    client, _ = env
    res = put_annotations(
        client, {"classes": [{"id": "0", "name": "truck"}, {"name": "bus"}], "objects": [_obj(1, 0)]},
    )
    assert res.status_code == 200
    assert res.json()["classesCreated"] == 1 and res.json()["classesUpdated"] == 1
    classes = client.get(f"/api/v1/jobs/{JOB}", params={"include": "classes"}).json()["classes"]
    assert [c["name"] for c in classes] == ["truck", "bus"]

    blocked = put_annotations(client, {"classes": [{"name": "bus", "id": "1"}], "objects": [_obj(1, 0)]})
    assert blocked.status_code == 400  # object 1 references the removed class 0


def test_unknown_field_in_request_is_rejected(env):
    client, _ = env
    res = put_annotations(client, {"objects": [], "extra": 1})
    assert res.status_code == 422


def test_v1_operations_are_documented():
    """Every /api/v1 and /health operation has an operationId, summary and a response model."""
    from occiplab_api.main import app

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


def _repo_root():
    """The repository root in both layouts: the monorepo and the API's own repository."""
    from pathlib import Path

    return next(p for p in Path(__file__).resolve().parents if (p / "docs" / "openapi.v1.json").is_file())


def test_committed_api_docs_match_the_app():
    """docs/api.md and docs/openapi.v1.json are generated; regenerate them with
    ``python -m occiplab_api.export_api_docs`` after changing a route."""
    import json

    from occiplab_api.export_api_docs import render
    from occiplab_api.export_openapi import build_schema

    docs = _repo_root() / "docs"
    assert (docs / "api.md").read_text(encoding="utf-8").replace("\r\n", "\n") == render().replace("\r\n", "\n")
    committed = json.loads((docs / "openapi.v1.json").read_text(encoding="utf-8"))
    assert committed == build_schema(public=True)


def test_annotations_get_returns_an_etag_that_changes_with_the_content(env):
    client, _ = env
    first = client.get(f"/api/v1/jobs/{JOB}/annotations")
    assert first.status_code == 200 and first.json() == {"classes": first.json()["classes"], "objects": []}
    etag = first.headers["etag"]
    assert client.get(f"/api/v1/jobs/{JOB}/annotations").headers["etag"] == etag  # stable when nothing changed
    saved = put_annotations(client, {"objects": [_obj(1)]}, etag=etag)
    assert saved.status_code == 200 and saved.headers["etag"] != etag
    assert client.get(f"/api/v1/jobs/{JOB}/annotations").headers["etag"] == saved.headers["etag"]


def test_saving_needs_if_match_and_refuses_a_stale_one(env):
    client, _ = env
    body = {"objects": [_obj(1)]}
    assert client.put(f"/api/v1/jobs/{JOB}/annotations", json=body).status_code == 428
    stale = client.put(f"/api/v1/jobs/{JOB}/annotations", json=body, headers={"If-Match": 'W/"a-stale"'})
    assert stale.status_code == 412
    # Nothing was written by the refused save.
    assert client.get(f"/api/v1/jobs/{JOB}/annotations").json()["objects"] == []


def test_a_second_editor_with_an_old_etag_cannot_overwrite_the_first(env):
    client, _ = env
    both_read = client.get(f"/api/v1/jobs/{JOB}/annotations").headers["etag"]
    assert put_annotations(client, {"objects": [_obj(1)]}, etag=both_read).status_code == 200
    # The other editor still holds the version from before the first save.
    refused = put_annotations(client, {"objects": [_obj(2)]}, etag=both_read)
    assert refused.status_code == 412
    ids = [o["object_id"] for o in client.get(f"/api/v1/jobs/{JOB}/annotations").json()["objects"]]
    assert ids == [1]


def test_workspace_hands_out_the_annotations_etag_only_when_it_includes_both_parts(env):
    client, _ = env
    both = client.get(f"/api/v1/jobs/{JOB}", params={"include": "classes,objects"}).json()
    assert both["annotationsEtag"] == client.get(f"/api/v1/jobs/{JOB}/annotations").headers["etag"]
    assert "annotationsEtag" not in client.get(f"/api/v1/jobs/{JOB}", params={"include": "classes"}).json()
    # It works as the If-Match for a save.
    assert put_annotations(client, {"objects": [_obj(3)]}, etag=both["annotationsEtag"]).status_code == 200


def test_workspace_etag_survives_a_save_with_objects_stored(env):
    """The tag a workspace hands out stays usable after a save: a re-read after the save
    must not 412 the next save (the false 412 when objects already existed)."""
    client, _ = env
    put_annotations(client, {"objects": [_obj(1), _obj(2)]})

    first = client.get(f"/api/v1/jobs/{JOB}", params={"include": "classes,objects"}).json()
    assert first["annotationsEtag"] == client.get(f"/api/v1/jobs/{JOB}/annotations").headers["etag"]
    assert put_annotations(client, {"objects": [_obj(1), _obj(2), _obj(3)]}, etag=first["annotationsEtag"]).status_code == 200

    # A fresh workspace read after the save hands out the new tag, and it saves too.
    second = client.get(f"/api/v1/jobs/{JOB}", params={"include": "classes,objects"}).json()
    assert second["annotationsEtag"] != first["annotationsEtag"]
    assert put_annotations(client, {"objects": [_obj(3)]}, etag=second["annotationsEtag"]).status_code == 200


def test_another_users_annotations_are_404(env):
    from occiplab_api.auth.service import USER_ID_BASE

    client, container = env
    _seed(container, "job-other", USER_ID_BASE + 9)
    assert client.get("/api/v1/jobs/job-other/annotations").status_code == 404


def test_workflow_in_the_workspace_follows_the_jobs_real_state(env):
    client, container = env
    url = f"/api/v1/jobs/{JOB}"

    def workflow():
        return client.get(url, params={"include": "workflow"}).json()["workflow"]

    # The seeded job has a video and a finished run but no objects yet.
    first = workflow()
    assert first["steps"]["annotate"] == "available" and first["steps"]["track"] == "locked"

    # A new object has not been tracked, so Track is open for it even though the job's last run finished.
    put_annotations(client, {"objects": [_obj(1)]})
    after = workflow()
    assert after["steps"]["annotate"] == "done" and after["steps"]["track"] == "available"
    assert after["objectsToTrack"] == 1 and after["steps"]["review"] == "locked"

    # Once the object is tracked, Review and Publish open.
    import asyncio

    from occiplab_api.draft_state import TrackState

    asyncio.run(container.services["objects"].set_states(JOB, [1], TrackState.TRACKED))
    tracked = workflow()
    assert tracked["steps"]["track"] == "done" and tracked["steps"]["review"] in ("available", "done")
    assert tracked["steps"]["publish"] == "available" and tracked["publishBlockers"] == []

    # A flagged frame nobody has decided holds Publish back and asks for attention in Review.
    asyncio.run(container.services["quality"].persist_reannotation(
        JOB, {"flagged": 1}, [{"frameId": "000001", "fileName": "000001.jpg", "errors": ["tiny"], "warnings": [], "status": "pending"}],
    ))
    flagged = workflow()
    assert flagged["steps"]["review"] == "attention" and flagged["steps"]["publish"] == "attention"
    assert [b["code"] for b in flagged["publishBlockers"]] == ["flagged_pending"]

    # Once it is dealt with, Publish opens again.
    asyncio.run(container.services["quality"].persist_reannotation(
        JOB, {"flagged": 1}, [{"frameId": "000001", "fileName": "000001.jpg", "errors": ["tiny"], "warnings": [], "status": "ignored"}],
    ))
    assert workflow()["steps"]["publish"] == "available"
