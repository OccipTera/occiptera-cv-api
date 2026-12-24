"""Q6: HTTP error paths for the /api/v1/jobs area.

Covers what the API must refuse for jobs: another user's job (404, not 403,
no existence leak), an unknown job (404 problem+json), bad input (422, no
stack trace or internal path), and the documented 428/412 If-Match behaviour
on update and delete.
"""

import pytest
from fastapi.testclient import TestClient

from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from occiplab_api.storage import entities

PROBLEM = "application/problem+json"


def seed(c, job_id, user_id=None, video_file="v.mp4", draft=True, status=TrackingJobStatus.QUEUED):
    from occiplab_api.auth.service import USER_ID_BASE

    job = TrackingJob(
        job_id=job_id, video_file=video_file, output_dir="x", objects=[], status=status,
        draft=draft, created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00",
        user_id=user_id if user_id is not None else USER_ID_BASE,
    )
    c.job_repo.upsert(entities.job_to_entity(job))


@pytest.fixture()
def env(fake_container):
    from occiplab_api.main import app

    c = fake_container
    seed(c, "1001")
    with TestClient(app) as client:
        yield client, c


def _assert_problem(res, status, code=None):
    assert res.status_code == status, res.text
    assert res.headers["content-type"].startswith(PROBLEM), res.headers.get("content-type")
    body = res.json()
    assert body["status"] == status
    assert "code" in body and "traceId" in body
    if code is not None:
        assert body["code"] == code, body
    return body


def test_another_users_job_is_404_on_every_endpoint(env):
    """A foreign job is a 404 (not 403, not 200) on every jobs endpoint, and the
    body never reveals that the job exists."""
    from occiplab_api.auth.service import USER_ID_BASE

    client, c = env
    seed(c, "9999", USER_ID_BASE + 3)
    for res in (
        client.get("/api/v1/jobs/9999"),
        client.patch("/api/v1/jobs/9999", json={}, headers={"If-Match": "W/\"x\""}),
        client.delete("/api/v1/jobs/9999"),
        client.get("/api/v1/jobs/9999/annotations"),
        client.put("/api/v1/jobs/9999/annotations", json={"objects": []}, headers={"If-Match": "W/\"x\""}),
    ):
        assert res.status_code == 404, res.request.url
        assert "9999" not in res.text  # the id is not echoed back as a hint


def test_unknown_job_is_404_problem_json(env):
    client, _ = env
    _assert_problem(client.get("/api/v1/jobs/nope"), 404, code="job.not_found")


def test_update_without_if_match_is_428(env):
    client, _ = env
    _assert_problem(client.patch("/api/v1/jobs/1001", json={}), 428, code="precondition.required")


def test_update_with_stale_if_match_is_412(env):
    client, _ = env
    _assert_problem(
        client.patch("/api/v1/jobs/1001", json={}, headers={"If-Match": "W/\"stale\""}),
        412, code="precondition.failed",
    )


def test_delete_with_stale_if_match_is_412(env):
    client, _ = env
    _assert_problem(
        client.delete("/api/v1/jobs/1001", headers={"If-Match": "W/\"stale\""}),
        412, code="precondition.failed",
    )


def test_update_with_matching_etag_succeeds(env):
    """The happy path that the 412 test guards: a fresh ETag is accepted."""
    client, _ = env
    etag = client.get("/api/v1/jobs/1001").headers["ETag"]
    assert client.patch("/api/v1/jobs/1001", json={}, headers={"If-Match": etag}).status_code == 200


def test_create_job_with_bad_class_is_422(env):
    client, _ = env
    _assert_problem(
        client.post("/api/v1/jobs", json={"classes": [{"name": ""}]}),
        422, code="request.validation_failed",
    )


def test_create_job_with_too_many_classes_is_422(env):
    client, _ = env
    _assert_problem(
        client.post("/api/v1/jobs", json={"classes": [{"name": f"c{i}"} for i in range(201)]}),
        422, code="request.validation_failed",
    )


def test_create_job_rejects_unknown_field(env):
    client, _ = env
    _assert_problem(
        client.post("/api/v1/jobs", json={"classes": [], "bogus": 1}),
        422, code="request.validation_failed",
    )


def test_replace_annotations_without_if_match_is_428(env):
    """The route requires If-Match before touching the body; a missing header is 428."""
    client, _ = env
    _assert_problem(
        client.put("/api/v1/jobs/1001/annotations", json={"objects": []}),
        428, code="precondition.required",
    )


def test_replace_annotations_with_bad_object_is_422(env):
    client, _ = env
    _assert_problem(
        client.put(
            "/api/v1/jobs/1001/annotations",
            json={"objects": [{"object_id": "not-an-int", "class_id": 0, "initial_bbox": {"x1": 0, "y1": 0, "x2": 1, "y2": 1}}]},
            headers={"If-Match": "W/\"x\""},
        ),
        422, code="request.validation_failed",
    )


def test_replace_annotations_with_too_many_objects_is_422(env):
    client, _ = env
    objects = [
        {"object_id": i, "class_id": 0, "initial_bbox": {"x1": 0, "y1": 0, "x2": 1, "y2": 1}}
        for i in range(2001)
    ]
    _assert_problem(
        client.put("/api/v1/jobs/1001/annotations", json={"objects": objects}, headers={"If-Match": "W/\"x\""}),
        422, code="request.validation_failed",
    )


def test_unknown_include_is_400(env):
    client, _ = env
    _assert_problem(client.get("/api/v1/jobs/1001", params={"include": "bogus"}), 400)


def test_invalid_cursor_is_400(env):
    client, _ = env
    _assert_problem(client.get("/api/v1/jobs", params={"cursor": "%%%not-base64%%%"}), 400)


def test_bad_status_filter_is_400(env):
    client, _ = env
    _assert_problem(client.get("/api/v1/jobs", params={"status": "bogus"}), 400)


def test_error_bodies_leak_no_stack_trace_or_internal_path(env):
    """A 422 and a 404 must carry no Python traceback, no file path and no
    'Traceback' / 'Error' type name."""
    client, _ = env
    for res in (
        client.post("/api/v1/jobs", json={"classes": [{"name": ""}]}),
        client.get("/api/v1/jobs/nope"),
    ):
        text = res.text
        assert "Traceback" not in text
        assert ".py" not in text
        assert "site-packages" not in text
