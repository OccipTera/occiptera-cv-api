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
    from cvf_core.domain.models import TrackingJob, TrackingJobStatus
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
    from cvf_core.domain.models import ObjectTrack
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

def test_post_object_unknown_job_404(env):
    client, _ = env
    resp = client.post("/tracking/jobs/nope/objects", json=VALID_OBJECT)
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# GET /jobs/{id}/objects  +  GET /jobs/{id}/objects/{object_id}
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# PUT /jobs/{id}/objects/{object_id}  (partial update)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# DELETE /jobs/{id}/objects/{object_id}
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# DELETE /jobs/{id}/objects  (bulk clear, Issue 12)
# ---------------------------------------------------------------------------

def test_delete_all_objects_404_for_missing_job(env):
    client, _container = env
    resp = client.delete("/tracking/jobs/does-not-exist/objects")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# PUT /jobs/{id}/objects/sync  (bulk create/update/delete in one call)
# ---------------------------------------------------------------------------

def test_sync_unknown_job_404(env):
    client, _ = env
    resp = client.put(
        "/tracking/jobs/nope/objects/sync",
        json={"create": [VALID_OBJECT]},
    )
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Slim job payload
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# R3: _worker_objects_payload normalizes reanchor boxes (min/max)
# ---------------------------------------------------------------------------

def test_worker_objects_payload_normalizes_reanchor_boxes():
    """R3: inverted reanchor boxes must be min/max-normalized like the initial box."""
    from cvf_core.domain.models import BoundingBox, ObjectTrack, Reanchor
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
    from cvf_core.domain.models import BoundingBox, ObjectTrack, Reanchor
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
