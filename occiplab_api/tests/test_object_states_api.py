"""Saving annotations moves each object's tracking state by the draft rules (design contract section 2)."""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from occiplab_api.draft_state import TrackState
from occiplab_api.storage import entities

JOB = "job-states"


def _obj(object_id, x2=10, start=0, class_id=0, name="car"):
    return {
        "objectId": object_id, "classId": class_id, "className": name,
        "startFrame": start, "initialBbox": {"x1": 1, "y1": 1, "x2": x2, "y2": 10},
    }


@pytest.fixture()
def env(fake_container):
    from occiplab_api.auth.service import USER_ID_BASE
    from occiplab_api.main import app

    job = TrackingJob(
        job_id=JOB, video_file="clip.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00", user_id=USER_ID_BASE,
    )
    fake_container.job_repo.upsert(entities.job_to_entity(job))
    for cid, name in (("0", "car"), ("1", "truck")):
        fake_container.class_repo.upsert(entities.class_to_entity(JOB, {"id": cid, "name": name, "color": "#111111"}))
    with TestClient(app) as client:
        yield client, fake_container


def _put(client, objects):
    etag = client.get(f"/api/v1/jobs/{JOB}/annotations").headers["etag"]
    return client.put(f"/api/v1/jobs/{JOB}/annotations", json={"objects": objects}, headers={"If-Match": etag})


def _states(client):
    return {o["object_id"]: o["track_state"] for o in client.get(f"/api/v1/jobs/{JOB}/annotations").json()["objects"]}


def _track_all(container, ids):
    asyncio.run(container.services["objects"].set_states(JOB, ids, TrackState.TRACKED))


def test_new_objects_start_as_new_and_can_be_saved_again_unchanged(env):
    client, container = env
    assert _put(client, [_obj(1), _obj(2)]).status_code == 200
    assert _states(client) == {1: "new", 2: "new"}
    _track_all(container, [1, 2])
    assert _put(client, [_obj(1), _obj(2)]).status_code == 200
    assert _states(client) == {1: "tracked", 2: "tracked"}


def test_moving_one_seed_makes_only_that_object_stale(env):
    client, container = env
    _put(client, [_obj(1), _obj(2), _obj(3)])
    _track_all(container, [1, 2, 3])
    assert _put(client, [_obj(1), _obj(2, x2=40), _obj(3)]).status_code == 200
    assert _states(client) == {1: "tracked", 2: "stale", 3: "tracked"}


def test_changing_the_seed_frame_makes_the_object_stale(env):
    client, container = env
    _put(client, [_obj(1)])
    _track_all(container, [1])
    _put(client, [_obj(1, start=5)])
    assert _states(client) == {1: "stale"}


def test_changing_only_the_class_keeps_the_object_tracked(env):
    client, container = env
    _put(client, [_obj(1)])
    _track_all(container, [1])
    assert _put(client, [_obj(1, class_id=1, name="truck")]).status_code == 200
    assert _states(client) == {1: "tracked"}


def test_an_object_that_was_never_tracked_stays_new_when_edited(env):
    client, _ = env
    _put(client, [_obj(1)])
    _put(client, [_obj(1, x2=50)])
    assert _states(client) == {1: "new"}


def test_adding_an_object_after_tracking_leaves_the_others_tracked(env):
    client, container = env
    _put(client, [_obj(1)])
    _track_all(container, [1])
    _put(client, [_obj(1), _obj(2)])
    assert _states(client) == {1: "tracked", 2: "new"}


def test_an_object_in_a_run_cannot_be_changed_or_deleted(env):
    client, container = env
    _put(client, [_obj(1), _obj(2)])
    asyncio.run(container.services["objects"].set_states(JOB, [1], TrackState.TRACKING))

    changed = _put(client, [_obj(1, x2=99), _obj(2)])
    assert changed.status_code == 409 and "being tracked" in changed.json()["detail"]
    deleted = _put(client, [_obj(2)])
    assert deleted.status_code == 409
    assert _states(client) == {1: "tracking", 2: "new"}  # nothing was written

    assert _put(client, [_obj(1), _obj(2, x2=30)]).status_code == 200  # saving the busy object unchanged is fine
    assert _states(client) == {1: "tracking", 2: "new"}


def test_deleting_a_tracked_object_removes_its_masks(env):
    client, container = env
    _put(client, [_obj(1), _obj(2)])
    _track_all(container, [1, 2])
    blob = container.blob_client
    bucket = container.settings.blob.dataset_container
    for name in ("masks/000000_obj1.png", "masks/000001_obj1.png", "masks/000000_obj2.png", "labels/000000.txt"):
        blob.upload_bytes(b"x", bucket, f"{JOB}/{name}")
    assert _put(client, [_obj(2)]).status_code == 200
    left = {b["name"] for b in blob.list_blobs(bucket, f"{JOB}/")}
    assert left == {f"{JOB}/masks/000000_obj2.png", f"{JOB}/labels/000000.txt"}


def test_the_workspace_shows_each_objects_state(env):
    client, container = env
    _put(client, [_obj(1)])
    _track_all(container, [1])
    objects = client.get(f"/api/v1/jobs/{JOB}", params={"include": "objects"}).json()["objects"]
    assert [(o["object_id"], o["track_state"]) for o in objects] == [(1, "tracked")]
