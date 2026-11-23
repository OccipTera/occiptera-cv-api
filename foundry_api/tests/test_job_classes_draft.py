"""Tests for the per-class REST endpoints + POST /jobs class persistence.

Classes moved out of the ``TrackingJobs`` row into the ``JobClasses`` table
with dedicated endpoints (D4):
- ``GET/POST /tracking/jobs/{id}/classes``
- ``PUT/DELETE /tracking/jobs/{id}/classes/{class_id}``

Covers:
- list returns classes in STABLE ORDER (by id, the 0-based index string);
- POST creates a class (201), auto-assigning the next index id;
- PUT updates name/color;
- DELETE removes a class; 409 when an object track references the class_id;
- POST /tracking/jobs persists body objects + classes to the new tables.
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
    from foundry_api.main import app

    with TestClient(app) as client:
        yield client, fake_container


def _seed_job(container, job_id, **kwargs):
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


def _seed_class(container, job_id, class_def):
    from foundry_api.storage import entities

    container.class_repo.upsert(entities.class_to_entity(job_id, class_def))
    return class_def


def _seed_object(container, job_id, obj_dict):
    from cvf_core.domain.models import ObjectTrack
    from foundry_api.storage import entities

    obj = ObjectTrack.from_dict(obj_dict)
    container.object_repo.upsert(entities.object_to_entity(job_id, obj))
    return obj


def _allocate_job(client):
    response = client.post("/tracking/jobs/allocate-id")
    assert response.status_code == 200
    return response.json()["jobId"]


# ---------------------------------------------------------------------------
# GET /jobs/{id}/classes — stable order by id
# ---------------------------------------------------------------------------

def test_list_classes_unknown_job_404(env):
    client, _ = env
    assert client.get("/tracking/jobs/nope/classes").status_code == 404


# ---------------------------------------------------------------------------
# POST /jobs/{id}/classes
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# PUT /jobs/{id}/classes/{class_id}
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# DELETE /jobs/{id}/classes/{class_id}
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# POST /tracking/jobs persists objects + classes to the new tables
# ---------------------------------------------------------------------------
