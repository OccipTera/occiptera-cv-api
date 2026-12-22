"""Q28: each re-anchor 404 cause has its own problem code and message.

Before Q28 the route caught every ``KeyError`` from ``start_reanchors`` and
reported any unknown key as "Job not found", so a stale object id (the dataset
still carries a box for an object deleted from the annotations after tracking)
and a missing dataset were indistinguishable from a missing job. Now each
cause raises ``ReanchorRefused`` with its own reason, and the route maps only
those reasons.
"""

import asyncio

import pytest
from fastapi.testclient import TestClient

from cvf_core.domain.models import ObjectTrack, TrackingJob, TrackingJobStatus
from occiplab_api.services.tracking_service import ReanchorRefused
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


def seed_dataset(c, job_id):
    from cvf_core.blob import keys

    c.blob_client.upload_bytes(b"[]", c.settings.blob.dataset_container, keys.dataset_key(job_id, "objects.json"))


@pytest.fixture()
def env(fake_container):
    from occiplab_api.main import app

    c = fake_container
    seed(c, "1001")
    seed_dataset(c, "1001")
    with TestClient(app) as client:
        yield client, c


def _assert_problem(res, status, code, detail_contains=None):
    assert res.status_code == status, res.text
    assert res.headers["content-type"].startswith(PROBLEM), res.headers.get("content-type")
    body = res.json()
    assert body["code"] == code, body
    if detail_contains is not None:
        assert detail_contains in body["detail"], body
    return body


def _item(**over):
    item = {"objectId": 1, "startFrame": 0, "bbox": {"x1": 1, "y1": 1, "x2": 20, "y2": 20}}
    item.update(over)
    return item


def test_unknown_job_gets_the_job_not_found_code(env):
    """Cause 1: a job that does not exist (or is not yours) is ``job.not_found``."""
    client, _ = env
    _assert_problem(
        client.post("/api/v1/jobs/nope/reanchors", json={"items": [_item()]}),
        404, code="job.not_found",
    )


def test_missing_dataset_gets_its_own_code_not_job_not_found(env):
    """Cause 2: the job exists but never tracked — its own code, not a job 404."""
    client, c = env
    seed(c, "2001")  # video set, but no dataset blobs
    body = _assert_problem(
        client.post("/api/v1/jobs/2001/reanchors", json={"items": [_item()]}),
        404, code="reanchor.no_dataset",
    )
    assert "Job not found" not in body["detail"]


def test_stale_object_id_names_the_object_and_its_own_code(env):
    """Cause 3: the dataset still has a box for an object the annotations no
    longer include (deleted after tracking) — the message names the id."""
    client, _ = env
    body = _assert_problem(
        client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(objectId=7)]}),
        404, code="reanchor.object_not_found", detail_contains="Object 7",
    )
    assert "Job not found" not in body["detail"]


def test_a_valid_reanchor_is_still_queued(env):
    """The happy path is untouched: a known object with a dataset queues a run."""
    client, c = env
    res = client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item()]})
    assert res.status_code == 202, res.text
    operation_id = res.json()["operationId"]
    assert operation_id
    queued = asyncio.run(c.services["runs"].list_for_job("1001"))
    assert len(queued) == 1 and queued[0].attempt_id in operation_id


def test_service_reports_the_missing_job_as_its_own_reason(env):
    """Called directly (no route dependency), a missing job is
    ``ReanchorRefused(JOB_NOT_FOUND)`` — never a bare KeyError the route
    would have to guess at."""
    _, c = env
    service = c.services["tracking"]

    with pytest.raises(ReanchorRefused) as excinfo:
        asyncio.run(service.start_reanchors("nope", [
            {"object_id": 1, "start_frame": 0, "bbox": {"x1": 1, "y1": 1, "x2": 20, "y2": 20}},
        ]))
    assert excinfo.value.reason == ReanchorRefused.JOB_NOT_FOUND


def test_service_reports_a_stale_object_id_with_the_id(env):
    """The service names the offending object id so the route can show it."""
    _, c = env
    service = c.services["tracking"]

    with pytest.raises(ReanchorRefused) as excinfo:
        asyncio.run(service.start_reanchors("1001", [
            {"object_id": 99, "start_frame": 0, "bbox": {"x1": 1, "y1": 1, "x2": 20, "y2": 20}},
        ]))
    assert excinfo.value.reason == ReanchorRefused.OBJECT_NOT_FOUND
    assert "99" in str(excinfo.value)
