"""Q6: HTTP error paths for the /api/v1/jobs/{jobId}/reanchors area.

Covers what the API must refuse for re-anchors: another user's job (404), an
unknown job/operation (404 problem+json), bad input (422/400, no leak), and the
wrong-state refusal when the job has no finished tracking to re-anchor from.
"""

import pytest
from fastapi.testclient import TestClient

from cvf_core.domain.models import ObjectTrack, TrackingJob, TrackingJobStatus
from occiplab_api.storage import entities

PROBLEM = "application/problem+json"

OBJECT = {
    "object_id": 1, "class_id": 0, "class_name": "car", "start_frame": 0,
    "initial_bbox": {"x1": 1, "y1": 1, "x2": 20, "y2": 20}, "reanchors": [],
}


def seed(c, job_id, user_id=None, with_object=True, video_file="v.mp4"):
    from occiplab_api.auth.service import USER_ID_BASE

    job = TrackingJob(
        job_id=job_id, video_file=video_file, output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        draft=False, created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00",
        user_id=user_id if user_id is not None else USER_ID_BASE,
    )
    c.job_repo.upsert(entities.job_to_entity(job))
    if with_object:
        c.object_repo.upsert(entities.object_to_entity(job_id, ObjectTrack.from_dict(OBJECT)))
        c.class_repo.upsert(entities.class_to_entity(job_id, {"id": "0", "name": "car", "color": "#fff"}))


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


def _item(**over):
    item = {"objectId": 1, "startFrame": 0, "bbox": {"x1": 1, "y1": 1, "x2": 20, "y2": 20}}
    item.update(over)
    return item


def test_another_users_job_is_404_on_both_endpoints(env):
    from occiplab_api.auth.service import USER_ID_BASE

    client, c = env
    seed(c, "9999", USER_ID_BASE + 3)
    assert client.post("/api/v1/jobs/9999/reanchors", json={"items": [_item()]}).status_code == 404
    assert client.get("/api/v1/jobs/9999/reanchors/op-1").status_code == 404


def test_unknown_job_is_404_problem_json(env):
    client, _ = env
    _assert_problem(client.post("/api/v1/jobs/nope/reanchors", json={"items": [_item()]}), 404)


def test_empty_items_is_422(env):
    client, _ = env
    _assert_problem(client.post("/api/v1/jobs/1001/reanchors", json={"items": []}), 422)


def test_too_many_items_is_422(env):
    client, _ = env
    _assert_problem(
        client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item()] * 51}),
        422,
    )


def test_unknown_field_is_422(env):
    client, _ = env
    _assert_problem(client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item()], "bogus": 1}), 422)


def test_negative_start_frame_is_422(env):
    client, _ = env
    _assert_problem(client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(startFrame=-1)]}), 422)


def test_bad_bbox_shape_is_422(env):
    client, _ = env
    _assert_problem(
        client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(bbox={"x1": 1, "y1": 1})]}),
        422,
    )


def test_reanchoring_an_unknown_object_is_404(env):
    """With a dataset present, an object id that is not part of the job is a 404."""
    from cvf_core.blob import keys

    client, c = env
    c.blob_client.upload_bytes(b"[]", c.settings.blob.dataset_container, keys.dataset_key("1001", "objects.json"))
    _assert_problem(
        client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(objectId=99)]}),
        404, code="reanchor.object_not_found",
    )


def test_reanchoring_without_a_finished_dataset_is_404(env):
    """A job that never tracked (no video / no dataset) cannot be re-anchored."""
    client, c = env
    seed(c, "2001", video_file="")  # no video -> no dataset
    _assert_problem(
        client.post("/api/v1/jobs/2001/reanchors", json={"items": [_item()]}),
        404, code="reanchor.no_dataset",
    )


def test_duplicate_object_in_one_operation_is_422(env):
    client, _ = env
    _assert_problem(
        client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(), _item()]}),
        422,
    )


def test_unknown_operation_is_404(env):
    client, _ = env
    _assert_problem(client.get("/api/v1/jobs/1001/reanchors/does-not-exist"), 404)


def test_error_bodies_leak_no_stack_trace_or_internal_path(env):
    client, _ = env
    for res in (
        client.post("/api/v1/jobs/1001/reanchors", json={"items": []}),
        client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(objectId=99)]}),
        client.get("/api/v1/jobs/1001/reanchors/does-not-exist"),
    ):
        text = res.text
        assert "Traceback" not in text
        assert ".py" not in text
        assert "site-packages" not in text
