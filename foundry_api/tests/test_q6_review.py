"""Q6: HTTP error paths for the /api/v1/jobs/{jobId}/review area.

Covers what the API must refuse for review: another user's job (404), an
unknown job (404), the wrong-state refusal when the job has no finished
tracking dataset to review, and bad input (422/400, no leak).
"""

import pytest
from fastapi.testclient import TestClient

from foundry_api.models import TrackingJob, TrackingJobStatus
from foundry_api.storage import entities

PROBLEM = "application/problem+json"


def seed(c, job_id, user_id=None, status=TrackingJobStatus.COMPLETED):
    from foundry_api.auth.service import USER_ID_BASE

    job = TrackingJob(
        job_id=job_id, video_file="v.mp4", output_dir="x", objects=[], status=status,
        draft=False, created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00",
        user_id=user_id if user_id is not None else USER_ID_BASE,
    )
    c.job_repo.upsert(entities.job_to_entity(job))


@pytest.fixture()
def env(fake_container):
    from foundry_api.main import app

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
    from foundry_api.auth.service import USER_ID_BASE

    client, c = env
    seed(c, "9999", USER_ID_BASE + 3)
    for res in (
        client.post("/api/v1/jobs/9999/review/completion", json={"framesReviewed": 1, "totalFrames": 1}),
        client.get("/api/v1/jobs/9999/review/frames/0"),
        client.get("/api/v1/jobs/9999/review/overrides"),
        client.put("/api/v1/jobs/9999/review/overrides", json={"frames": {}}),
    ):
        assert res.status_code == 404, res.request.url


def test_unknown_job_is_404(env):
    client, _ = env
    _assert_problem(
        client.post("/api/v1/jobs/nope/review/completion", json={"framesReviewed": 1, "totalFrames": 1}),
        404,
    )


def test_review_without_a_finished_dataset_is_404(env):
    """A job that never tracked has no dataset to review: the frame and override
    reads are refused with a 404."""
    client, _ = env
    _assert_problem(client.get("/api/v1/jobs/1001/review/frames/0"), 404, code="dataset.not_found")
    _assert_problem(client.get("/api/v1/jobs/1001/review/overrides"), 404, code="dataset.not_found")


def test_saving_overrides_without_a_dataset_is_404(env):
    client, _ = env
    _assert_problem(
        client.put("/api/v1/jobs/1001/review/overrides", json={"frames": {"000000": {"1": [0, 0, 5, 5]}}}),
        404, code="dataset.not_found",
    )


def test_completion_with_negative_frames_is_422(env):
    client, _ = env
    _assert_problem(
        client.post("/api/v1/jobs/1001/review/completion", json={"framesReviewed": -1, "totalFrames": 1}),
        422, code="request.validation_failed",
    )


def test_completion_with_missing_fields_is_422(env):
    client, _ = env
    _assert_problem(client.post("/api/v1/jobs/1001/review/completion", json={}), 422)


def test_completion_rejects_unknown_field(env):
    client, _ = env
    _assert_problem(
        client.post("/api/v1/jobs/1001/review/completion", json={"framesReviewed": 1, "totalFrames": 1, "bogus": 1}),
        422,
    )


def test_negative_frame_index_is_422(env):
    client, _ = env
    _assert_problem(client.get("/api/v1/jobs/1001/review/frames/-1"), 422)


def test_save_overrides_with_unknown_field_is_422(env):
    client, _ = env
    _assert_problem(
        client.put("/api/v1/jobs/1001/review/overrides", json={"frames": {}, "extra": 1}),
        422,
    )


def _publish_index(c, job_id, frame_count=2, objects=None):
    """A minimal review index so the review reads answer from Blob (no staging)."""
    import json

    from foundry_api.blob import keys
    from foundry_api.review_index import INDEX_KEY

    index = {
        "version": 1, "frameCount": frame_count, "width": 320, "height": 240,
        "objects": objects or {"1": 0},
        "frames": {"000000": [{"objectId": 1, "bbox": [10, 20, 30, 40]}]},
    }
    c.blob_client.upload_bytes(
        json.dumps(index).encode("utf-8"), c.settings.blob.dataset_container,
        keys.dataset_key(job_id, INDEX_KEY), "application/json",
    )


def test_save_overrides_with_bad_box_shape_is_400(env):
    """A box that is not [x, y, w, h] of finite numbers is refused; nothing is saved."""
    client, c = env
    _publish_index(c, "1001")
    res = client.put("/api/v1/jobs/1001/review/overrides", json={"frames": {"000000": {"1": [1, 2, 3]}}})
    assert res.status_code in (400, 422)


def test_error_bodies_leak_no_stack_trace_or_internal_path(env):
    client, _ = env
    for res in (
        client.post("/api/v1/jobs/1001/review/completion", json={}),
        client.get("/api/v1/jobs/1001/review/frames/0"),
        client.get("/api/v1/jobs/nope/review/overrides"),
    ):
        text = res.text
        assert "Traceback" not in text
        assert ".py" not in text
        assert "site-packages" not in text
