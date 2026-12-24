"""The preview of a tracking run: what it would track and what it would drop.

``GET /api/v1/jobs/{jobId}/tracking-runs/preview`` is a dry run. With
``scope=changed`` it lists the new and stale objects and counts the corrections
of the stale ones (a changed seed drops them); with ``scope=all`` it lists every
object and counts all of their corrections. It changes nothing, and another
user's job is a 404.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from cvf_core.blob import keys
from cvf_core.domain.models import BoundingBox, ObjectTrack, TrackingJob, TrackingJobStatus
from occiplab_api.auth.service import USER_ID_BASE
from occiplab_api.storage import entities

JOB = "job-preview"


def _obj(object_id: int, track_state: str, class_id: int = 0, name: str = "car") -> ObjectTrack:
    return ObjectTrack(
        object_id=object_id,
        class_id=class_id,
        class_name=name,
        start_frame=0,
        initial_bbox=BoundingBox(x1=1, y1=1, x2=10, y2=10),
        track_state=track_state,
    )


def _seed_objects(c, job_id: str, states: dict[int, str], user_id: int = USER_ID_BASE) -> None:
    job = TrackingJob(
        job_id=job_id, video_file="clip.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00", user_id=user_id,
    )
    c.job_repo.upsert(entities.job_to_entity(job))
    for object_id, state in states.items():
        c.object_repo.upsert(entities.object_to_entity(job_id, _obj(object_id, state)))
    c.class_repo.upsert(entities.class_to_entity(job_id, {"id": "0", "name": "car", "color": "#111111"}))


@pytest.fixture()
def env(fake_container):
    from occiplab_api.main import app

    c = fake_container
    # 1 tracked, 2 stale, 3 new, 4 tracked.
    _seed_objects(c, JOB, {1: "tracked", 2: "stale", 3: "new", 4: "tracked"})
    with TestClient(app) as client:
        yield client, c


def _seed_corrections(c, job_id: str) -> None:
    """Two box overrides (one per tracked-to-be object) and one not-visible mark, plus an ignored frame."""
    blob = c.blob_client
    bucket = c.settings.blob.dataset_container
    overrides = {
        "000000": {"2": [1.0, 1.0, 2.0, 2.0]},
        "000001": {"3": [3.0, 3.0, 4.0, 4.0]},
        "000002": {"1": [5.0, 5.0, 6.0, 6.0]},
    }
    exclusions = {
        "ignoredFrames": [7],
        "notVisible": {"0": ["2"]},
    }
    blob.upload_bytes(
        json.dumps(overrides, indent=2).encode("utf-8"), bucket,
        keys.dataset_key(job_id, "review/box_overrides.json"), "application/json",
    )
    blob.upload_bytes(
        json.dumps(exclusions, indent=2).encode("utf-8"), bucket,
        keys.dataset_key(job_id, "review/exclusions.json"), "application/json",
    )


def test_scope_changed_lists_only_new_and_stale_objects(env):
    client, _ = env
    body = client.get(f"/api/v1/jobs/{JOB}/tracking-runs/preview", params={"scope": "changed"}).json()
    assert body["scope"] == "changed"
    assert body["objectIds"] == [2, 3]


def test_scope_all_lists_every_object(env):
    client, _ = env
    body = client.get(f"/api/v1/jobs/{JOB}/tracking-runs/preview", params={"scope": "all"}).json()
    assert body["scope"] == "all"
    assert body["objectIds"] == [1, 2, 3, 4]


def test_scope_changed_counts_only_the_stale_objects_corrections(env):
    client, c = env
    _seed_corrections(c, JOB)
    body = client.get(f"/api/v1/jobs/{JOB}/tracking-runs/preview", params={"scope": "changed"}).json()
    # Only the stale object (2) drops corrections: one override on frame 0 and one not-visible on frame 0.
    # The new object (3) has never been tracked, so its corrections are not dropped.
    assert body["droppedCorrections"] == 2


def test_scope_all_counts_every_objects_corrections(env):
    client, c = env
    _seed_corrections(c, JOB)
    body = client.get(f"/api/v1/jobs/{JOB}/tracking-runs/preview", params={"scope": "all"}).json()
    # Every object drops its corrections: object 1 (1 override), 2 (1 override + 1 not-visible), 3 (1 override).
    assert body["droppedCorrections"] == 4


def test_the_preview_changes_nothing(env):
    client, c = env
    _seed_corrections(c, JOB)
    bucket = c.settings.blob.dataset_container
    before = {
        "review/box_overrides.json": c.blob_client.download_bytes(bucket, keys.dataset_key(JOB, "review/box_overrides.json")),
        "review/exclusions.json": c.blob_client.download_bytes(bucket, keys.dataset_key(JOB, "review/exclusions.json")),
    }
    client.get(f"/api/v1/jobs/{JOB}/tracking-runs/preview", params={"scope": "all"})
    client.get(f"/api/v1/jobs/{JOB}/tracking-runs/preview", params={"scope": "changed"})
    for rel, data in before.items():
        assert c.blob_client.download_bytes(bucket, keys.dataset_key(JOB, rel)) == data
    # The objects' states are untouched.
    states = {o["object_id"]: o["track_state"] for o in client.get(f"/api/v1/jobs/{JOB}/annotations").json()["objects"]}
    assert states == {1: "tracked", 2: "stale", 3: "new", 4: "tracked"}


def test_another_users_job_is_404(env):
    client, c = env
    _seed_objects(c, "9999", {1: "tracked"}, user_id=USER_ID_BASE + 3)
    assert client.get("/api/v1/jobs/9999/tracking-runs/preview", params={"scope": "changed"}).status_code == 404
