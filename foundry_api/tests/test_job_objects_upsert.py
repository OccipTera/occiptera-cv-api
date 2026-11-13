"""Tests for the per-object REST endpoints (jobs-endpoint decomposition).

Objects moved out of the ``TrackingJobs`` row into the ``JobObjects`` table
with dedicated endpoints (D4):
- ``GET/POST /tracking/jobs/{id}/objects``
- ``GET/PUT/DELETE /tracking/jobs/{id}/objects/{object_id}``

Covers:
- POST creates an object (201), persists it to the JobObjects table and
  keeps the job row's ``objectsCount`` in sync;
- GET list / GET one / PUT partial update / DELETE;
- class_id out of range -> 400;
- an invalid object payload returns 400;
- object mutation on a COMPLETED job sets ``modified`` + invalidates the
  tracking step onward;
- the slim job payload no longer embeds objects/classes/steps.

The R3/R1 ``_worker_objects_payload`` tests still apply (worker file
contract unchanged).
"""

import pytest
from fastapi.testclient import TestClient


VALID_OBJECT = {
    "object_id": 1,
    "class_id": 0,
    "class_name": "player",
    "start_frame": 0,
    "start_time": 0.0,
    "initial_bbox": {"x1": 10, "y1": 10, "x2": 50, "y2": 60},
}


@pytest.fixture()
def env(fake_container):
    """Yield (TestClient, container) wired to in-memory fake repositories."""
    from foundry_api.main import app

    with TestClient(app) as client:
        yield client, fake_container


def _seed_job(container, job_id, **kwargs):
    """Seed a job row directly into the fake job repository (sync, no loop)."""
    from foundry_api.models import TrackingJob, TrackingJobStatus
    from foundry_api.storage import entities

    defaults = dict(
        job_id=job_id,
        video_file="/opt/uploads/v.mp4",
        output_dir=f"/opt/uploads/tracking/{job_id}",
        status=TrackingJobStatus.QUEUED,
        progress=0.0,
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )
    defaults.update(kwargs)
    job = TrackingJob(**defaults)
    container.job_repo.upsert(entities.job_to_entity(job))
    return job


def _seed_object(container, job_id, obj_dict):
    from foundry_api.models import ObjectTrack
    from foundry_api.storage import entities

    obj = ObjectTrack.from_dict(obj_dict)
    container.object_repo.upsert(entities.object_to_entity(job_id, obj))
    return obj


def _seed_class(container, job_id, class_def):
    from foundry_api.storage import entities

    container.class_repo.upsert(entities.class_to_entity(job_id, class_def))
    return class_def


def _job_from_repo(container, job_id):
    """Read a job row from the fake job repository and map it to a domain object."""
    from foundry_api.storage import entities
    row = container.job_repo.get(job_id)
    if row is None:
        return None
    return entities.job_from_entity(row)


def _allocate_job(client):
    response = client.post("/tracking/jobs/allocate-id")
    assert response.status_code == 200
    return response.json()["jobId"]


# ---------------------------------------------------------------------------
# POST /jobs/{id}/objects
# ---------------------------------------------------------------------------

def test_post_object_creates_and_persists(env):
    client, container = env
    from foundry_api.models import TrackingJobStatus

    job_id = _allocate_job(client)
    _seed_class(container, job_id, {"id": "0", "name": "player", "color": "#ff0000"})

    resp = client.post(f"/tracking/jobs/{job_id}/objects", json=VALID_OBJECT)
    assert resp.status_code == 201
    body = resp.json()
    assert body["object_id"] == 1
    assert body["class_id"] == 0
    assert body["initial_bbox"] == VALID_OBJECT["initial_bbox"]

    # Persisted to the JobObjects table (fake repo).
    row = container.object_repo.get(job_id, 1)
    assert row is not None
    assert row["className"] == "player"

    # The job row's objectsCount is maintained.
    job_row = container.job_repo.get(job_id)
    assert job_row["objectsCount"] == 1


def test_post_object_class_id_out_of_range_400(env):
    client, container = env
    job_id = _allocate_job(client)
    # Only one class (index 0) exists; class_id 1 is out of range.
    _seed_class(container, job_id, {"id": "0", "name": "player", "color": "#ff0000"})

    resp = client.post(
        f"/tracking/jobs/{job_id}/objects",
        json=dict(VALID_OBJECT, class_id=1),
    )
    assert resp.status_code == 400


def test_post_object_invalid_payload_400(env):
    client, container = env
    job_id = _allocate_job(client)
    _seed_class(container, job_id, {"id": "0", "name": "player", "color": "#ff0000"})

    # initial_bbox is required; omitting it is invalid (422 from pydantic).
    bad = {"object_id": 1, "class_id": 0, "class_name": "x", "start_frame": 0}
    resp = client.post(f"/tracking/jobs/{job_id}/objects", json=bad)
    assert resp.status_code == 422


def test_post_object_unknown_job_404(env):
    client, _ = env
    resp = client.post("/tracking/jobs/nope/objects", json=VALID_OBJECT)
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# GET /jobs/{id}/objects  +  GET /jobs/{id}/objects/{object_id}
# ---------------------------------------------------------------------------

def test_get_objects_list_and_single(env):
    client, container = env
    job_id = _allocate_job(client)
    _seed_class(container, job_id, {"id": "0", "name": "player", "color": "#ff0000"})
    _seed_object(container, job_id, VALID_OBJECT)
    _seed_object(container, job_id, dict(VALID_OBJECT, object_id=2, class_name="enemy"))

    resp = client.get(f"/tracking/jobs/{job_id}/objects")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body) == 2
    assert {item["object_id"] for item in body} == {1, 2}

    single = client.get(f"/tracking/jobs/{job_id}/objects/1")
    assert single.status_code == 200
    assert single.json()["object_id"] == 1
    assert single.json()["class_name"] == "player"

    missing = client.get(f"/tracking/jobs/{job_id}/objects/99")
    assert missing.status_code == 404


# ---------------------------------------------------------------------------
# PUT /jobs/{id}/objects/{object_id}  (partial update)
# ---------------------------------------------------------------------------

def test_put_object_partial_update(env):
    client, container = env
    job_id = _allocate_job(client)
    _seed_class(container, job_id, {"id": "0", "name": "player", "color": "#ff0000"})
    _seed_object(container, job_id, VALID_OBJECT)

    new_bbox = {"x1": 20, "y1": 20, "x2": 80, "y2": 90}
    resp = client.put(
        f"/tracking/jobs/{job_id}/objects/1",
        json={"initial_bbox": new_bbox, "start_frame": 5},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["initial_bbox"] == new_bbox
    assert body["start_frame"] == 5
    # Untouched fields are preserved.
    assert body["class_id"] == 0
    assert body["class_name"] == "player"

    row = container.object_repo.get(job_id, 1)
    assert row["startFrame"] == 5


def test_put_object_missing_404(env):
    client, container = env
    job_id = _allocate_job(client)
    resp = client.put(f"/tracking/jobs/{job_id}/objects/42", json={"start_frame": 1})
    assert resp.status_code == 404


def test_object_mutation_on_completed_job_sets_modified_and_invalidates(env):
    client, container = env
    from foundry_api.models import TrackingJobStatus, record_step

    job_id = "job-mod"
    job = _seed_job(container, job_id, status=TrackingJobStatus.COMPLETED)
    _seed_class(container, job_id, {"id": "0", "name": "player", "color": "#ff0000"})
    _seed_object(container, job_id, VALID_OBJECT)

    # Seed a completed step state so invalidation has something to drop.
    from foundry_api.storage import entities

    record_step(job, "tracking")
    container.steps_repo.upsert(entities.steps_to_entity(job_id, job.steps))

    resp = client.put(
        f"/tracking/jobs/{job_id}/objects/1",
        json={"initial_bbox": {"x1": 1, "y1": 1, "x2": 2, "y2": 2}},
    )
    assert resp.status_code == 200

    # The slim job payload now reports modified=True.
    slim = client.get(f"/tracking/jobs/{job_id}").json()
    assert slim["modified"] is True

    # The tracking step was invalidated (dropped from completed).
    steps = client.get(f"/tracking/jobs/{job_id}/steps").json()
    assert "tracking" not in steps["completed"]


# ---------------------------------------------------------------------------
# DELETE /jobs/{id}/objects/{object_id}
# ---------------------------------------------------------------------------

def test_delete_object_removes_row_and_syncs_count(env):
    client, container = env
    job_id = _allocate_job(client)
    _seed_class(container, job_id, {"id": "0", "name": "player", "color": "#ff0000"})
    _seed_object(container, job_id, VALID_OBJECT)
    _seed_object(container, job_id, dict(VALID_OBJECT, object_id=2))
    # Sync the count so the delete has a non-zero baseline.
    job_row = container.job_repo.get(job_id)
    job_row["objectsCount"] = 2
    container.job_repo.upsert(job_row)

    resp = client.delete(f"/tracking/jobs/{job_id}/objects/1")
    assert resp.status_code == 204  # Issue 10E: no ack body
    assert container.object_repo.get(job_id, 1) is None
    assert container.object_repo.get(job_id, 2) is not None

    # objectsCount dropped to 1.
    assert container.job_repo.get(job_id)["objectsCount"] == 1

    missing = client.delete(f"/tracking/jobs/{job_id}/objects/1")
    assert missing.status_code == 404


# ---------------------------------------------------------------------------
# DELETE /jobs/{id}/objects  (bulk clear, Issue 12)
# ---------------------------------------------------------------------------

def test_delete_all_objects_removes_every_row_and_syncs_count(env):
    client, container = env
    job_id = _allocate_job(client)
    _seed_class(container, job_id, {"id": "0", "name": "player", "color": "#ff0000"})
    _seed_object(container, job_id, VALID_OBJECT)
    _seed_object(container, job_id, dict(VALID_OBJECT, object_id=2))
    _seed_object(container, job_id, dict(VALID_OBJECT, object_id=3))
    job_row = container.job_repo.get(job_id)
    job_row["objectsCount"] = 3
    container.job_repo.upsert(job_row)

    resp = client.delete(f"/tracking/jobs/{job_id}/objects")
    assert resp.status_code == 200
    body = resp.json()
    assert body["deleted"] == 3
    assert "message" in body

    # Every row is gone and the maintained count is back to 0.
    assert container.object_repo.list(job_id) == []
    assert container.job_repo.get(job_id)["objectsCount"] == 0


def test_delete_all_objects_on_empty_job_is_a_noop(env):
    client, container = env
    job_id = _allocate_job(client)

    resp = client.delete(f"/tracking/jobs/{job_id}/objects")
    assert resp.status_code == 200
    assert resp.json()["deleted"] == 0


def test_delete_all_objects_404_for_missing_job(env):
    client, _container = env
    resp = client.delete("/tracking/jobs/does-not-exist/objects")
    assert resp.status_code == 404


def test_delete_all_objects_marks_completed_job_modified(env):
    """A bulk clear on a COMPLETED job sets ``modified`` (same contract as the
    single-object delete)."""
    client, container = env
    from foundry_api.models import TrackingJobStatus

    job_id = "job-bulk-mod"
    _seed_job(container, job_id, status=TrackingJobStatus.COMPLETED)
    _seed_class(container, job_id, {"id": "0", "name": "player", "color": "#ff0000"})
    _seed_object(container, job_id, VALID_OBJECT)
    _seed_object(container, job_id, dict(VALID_OBJECT, object_id=2))

    resp = client.delete(f"/tracking/jobs/{job_id}/objects")
    assert resp.status_code == 200
    assert resp.json()["deleted"] == 2

    # The slim job payload now reports modified=True.
    slim = client.get(f"/tracking/jobs/{job_id}").json()
    assert slim["modified"] is True


# ---------------------------------------------------------------------------
# PUT /jobs/{id}/objects/sync  (bulk create/update/delete in one call)
# ---------------------------------------------------------------------------

def test_sync_applies_create_update_delete_in_one_call(env):
    client, container = env
    job_id = _allocate_job(client)
    _seed_class(container, job_id, {"id": "0", "name": "player", "color": "#ff0000"})
    _seed_class(container, job_id, {"id": "1", "name": "enemy", "color": "#00ff00"})
    # Pre-existing object to update, and one to delete.
    _seed_object(container, job_id, dict(VALID_OBJECT, object_id=10))
    _seed_object(container, job_id, dict(VALID_OBJECT, object_id=11))

    new_bbox = {"x1": 30, "y1": 30, "x2": 90, "y2": 100}
    resp = client.put(
        f"/tracking/jobs/{job_id}/objects/sync",
        json={
            "create": [dict(VALID_OBJECT, object_id=20, class_id=1, class_name="enemy")],
            "update": [{"object_id": 10, "initial_bbox": new_bbox, "class_id": 1}],
            "delete": [11],
        },
    )
    assert resp.status_code == 200
    assert resp.json() == {"created": 1, "updated": 1, "deleted": 1}

    # Created object persisted.
    assert container.object_repo.get(job_id, 20) is not None
    # Updated object has the new bbox + class.
    updated_row = container.object_repo.get(job_id, 10)
    assert updated_row["classId"] == 1
    # Deleted object gone.
    assert container.object_repo.get(job_id, 11) is None

    # objectsCount re-synced once to the final row count (10 + 20 = 2).
    job_row = container.job_repo.get(job_id)
    assert job_row["objectsCount"] == 2


def test_sync_empty_body_is_noop(env):
    client, container = env
    job_id = _allocate_job(client)
    _seed_class(container, job_id, {"id": "0", "name": "player", "color": "#ff0000"})

    resp = client.put(f"/tracking/jobs/{job_id}/objects/sync", json={})
    assert resp.status_code == 200
    assert resp.json() == {"created": 0, "updated": 0, "deleted": 0}


def test_sync_create_class_id_out_of_range_400(env):
    client, container = env
    job_id = _allocate_job(client)
    # Only class 0 exists; class_id 1 is out of range.
    _seed_class(container, job_id, {"id": "0", "name": "player", "color": "#ff0000"})

    resp = client.put(
        f"/tracking/jobs/{job_id}/objects/sync",
        json={"create": [dict(VALID_OBJECT, class_id=1)]},
    )
    assert resp.status_code == 400
    # Fail-fast: nothing was written.
    assert container.object_repo.get(job_id, 1) is None


def test_sync_delete_missing_object_is_noop(env):
    client, container = env
    job_id = _allocate_job(client)
    _seed_class(container, job_id, {"id": "0", "name": "player", "color": "#ff0000"})
    _seed_object(container, job_id, VALID_OBJECT)

    # Deleting a non-existent object is not an error (idempotent sync).
    resp = client.put(
        f"/tracking/jobs/{job_id}/objects/sync",
        json={"delete": [999]},
    )
    assert resp.status_code == 200
    assert resp.json()["deleted"] == 0
    # The real object is untouched.
    assert container.object_repo.get(job_id, 1) is not None


def test_sync_unknown_job_404(env):
    client, _ = env
    resp = client.put(
        "/tracking/jobs/nope/objects/sync",
        json={"create": [VALID_OBJECT]},
    )
    assert resp.status_code == 404


def test_sync_on_completed_job_marks_modified(env):
    client, container = env
    from foundry_api.models import TrackingJobStatus

    # Seed a COMPLETED job directly (before the working set loads it) so the
    # route's get_job reads COMPLETED and the mutation must set modified.
    job_id = "2001"
    _seed_job(container, job_id, status=TrackingJobStatus.COMPLETED)
    _seed_class(container, job_id, {"id": "0", "name": "player", "color": "#ff0000"})

    resp = client.put(
        f"/tracking/jobs/{job_id}/objects/sync",
        json={"create": [VALID_OBJECT]},
    )
    assert resp.status_code == 200
    reloaded = _job_from_repo(container, job_id)
    assert reloaded.modified is True


def test_sync_route_not_captured_as_object_id(env):
    """The literal ``sync`` segment must hit the sync route, not be parsed as
    an integer object_id (which would 422/404)."""
    client, container = env
    job_id = _allocate_job(client)
    _seed_class(container, job_id, {"id": "0", "name": "player", "color": "#ff0000"})

    resp = client.put(f"/tracking/jobs/{job_id}/objects/sync", json={})
    assert resp.status_code == 200
    assert "created" in resp.json()


# ---------------------------------------------------------------------------
# Slim job payload
# ---------------------------------------------------------------------------

def test_get_job_is_slim_no_objects_classes_steps(env):
    client, container = env
    job_id = _allocate_job(client)
    _seed_class(container, job_id, {"id": "0", "name": "player", "color": "#ff0000"})
    _seed_object(container, job_id, VALID_OBJECT)

    resp = client.get(f"/tracking/jobs/{job_id}")
    assert resp.status_code == 200
    body = resp.json()
    assert "objects" not in body
    assert "classes" not in body
    assert "steps" not in body
    # Drawn seed boxes are derivable from objects — never a payload field.
    assert "boxes" not in body
    # Slim fields stay.
    assert "modified" in body
    assert "draft" in body
    assert "status" in body
    assert "progress" in body
    assert body["objects_count"] == 0  # count not synced in this seed path


# ---------------------------------------------------------------------------
# R3: _worker_objects_payload normalizes reanchor boxes (min/max)
# ---------------------------------------------------------------------------

def test_worker_objects_payload_normalizes_reanchor_boxes():
    """R3: inverted reanchor boxes must be min/max-normalized like the initial box."""
    from foundry_api.models import BoundingBox, ObjectTrack, Reanchor
    from foundry_api.services.tracking_service import _worker_objects_payload

    obj = ObjectTrack(
        object_id=1,
        class_id=0,
        class_name="player",
        start_frame=0,
        initial_bbox=BoundingBox(x1=10, y1=10, x2=50, y2=60),
        reanchors=[
            # Inverted: x1 > x2, y1 > y2
            Reanchor(frame=10, bbox=BoundingBox(x1=50, y1=60, x2=10, y2=10)),
        ],
    )
    payload = _worker_objects_payload([obj])
    assert payload[0]["reanchors"][0]["box"] == [10, 10, 50, 60]


def test_worker_objects_payload_includes_reanchors():
    """R1: objects.json (via _worker_objects_payload) carries reanchor provenance."""
    from foundry_api.models import BoundingBox, ObjectTrack, Reanchor
    from foundry_api.services.tracking_service import _worker_objects_payload

    obj = ObjectTrack(
        object_id=1,
        class_id=0,
        class_name="player",
        start_frame=0,
        initial_bbox=BoundingBox(x1=10, y1=10, x2=50, y2=60),
        reanchors=[
            Reanchor(frame=10, bbox=BoundingBox(x1=5, y1=5, x2=20, y2=25)),
            Reanchor(frame=20, bbox=BoundingBox(x1=15, y1=15, x2=30, y2=35)),
        ],
    )
    payload = _worker_objects_payload([obj])
    reanchors = payload[0]["reanchors"]
    assert len(reanchors) == 2
    assert reanchors[0] == {"frame": 10, "box": [5, 5, 20, 25]}
    assert reanchors[1] == {"frame": 20, "box": [15, 15, 30, 35]}
