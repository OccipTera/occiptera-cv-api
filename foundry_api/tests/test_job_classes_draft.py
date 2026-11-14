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


def _seed_class(container, job_id, class_def):
    from foundry_api.storage import entities

    container.class_repo.upsert(entities.class_to_entity(job_id, class_def))
    return class_def


def _seed_object(container, job_id, obj_dict):
    from foundry_api.models import ObjectTrack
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

def test_list_classes_returns_stable_order_by_id(env):
    client, container = env
    job_id = _allocate_job(client)
    # Insert out of order; the endpoint must return them sorted by id.
    _seed_class(container, job_id, {"id": "2", "name": "boss", "color": "#0000ff"})
    _seed_class(container, job_id, {"id": "0", "name": "player", "color": "#ff0000"})
    _seed_class(container, job_id, {"id": "1", "name": "enemy", "color": "#00ff00"})

    resp = client.get(f"/tracking/jobs/{job_id}/classes")
    assert resp.status_code == 200
    body = resp.json()
    assert [item["id"] for item in body] == ["0", "1", "2"]
    assert [item["name"] for item in body] == ["player", "enemy", "boss"]


def test_list_classes_unknown_job_404(env):
    client, _ = env
    assert client.get("/tracking/jobs/nope/classes").status_code == 404


# ---------------------------------------------------------------------------
# POST /jobs/{id}/classes
# ---------------------------------------------------------------------------

def test_post_class_creates_with_auto_id(env):
    client, container = env
    job_id = _allocate_job(client)
    _seed_class(container, job_id, {"id": "0", "name": "player", "color": "#ff0000"})

    # No id supplied -> auto-assigned to the next index (1).
    resp = client.post(
        f"/tracking/jobs/{job_id}/classes",
        json={"name": "enemy", "color": "#00ff00"},
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body == {"id": "1", "name": "enemy", "color": "#00ff00"}
    assert container.class_repo.get(job_id, "1") is not None


def test_post_class_with_explicit_id(env):
    client, container = env
    job_id = _allocate_job(client)

    resp = client.post(
        f"/tracking/jobs/{job_id}/classes",
        json={"id": "3", "name": "boss", "color": "#0000ff"},
    )
    assert resp.status_code == 201
    assert resp.json()["id"] == "3"
    assert container.class_repo.get(job_id, "3") is not None


def test_post_class_empty_name_400(env):
    client, _ = env
    job_id = _allocate_job(client)
    resp = client.post(f"/tracking/jobs/{job_id}/classes", json={"name": "  "})
    assert resp.status_code == 400


def test_post_class_duplicate_name_409(env):
    """Issue 10: creating a class whose name already exists (case-
    insensitive) is rejected with 409 and does NOT create a second row."""
    client, container = env
    job_id = _allocate_job(client)
    _seed_class(container, job_id, {"id": "0", "name": "player", "color": "#ff0000"})

    resp = client.post(
        f"/tracking/jobs/{job_id}/classes",
        json={"name": "PLAYER", "color": "#00ff00"},
    )
    assert resp.status_code == 409
    # Still exactly one row for the job.
    assert len(container.class_repo.list(job_id)) == 1
    assert container.class_repo.get(job_id, "0")["name"] == "player"


def test_post_class_same_name_twice_produces_one_row(env):
    """Regression (Issue 10): the create-then-retry flow must never leave
    two rows with the same name."""
    client, container = env
    job_id = _allocate_job(client)

    first = client.post(
        f"/tracking/jobs/{job_id}/classes",
        json={"name": "enemy", "color": "#00ff00"},
    )
    assert first.status_code == 201

    retry = client.post(
        f"/tracking/jobs/{job_id}/classes",
        json={"name": "enemy", "color": "#00ff00"},
    )
    assert retry.status_code == 409
    rows = container.class_repo.list(job_id)
    assert len(rows) == 1
    assert rows[0]["name"] == "enemy"


# ---------------------------------------------------------------------------
# PUT /jobs/{id}/classes/{class_id}
# ---------------------------------------------------------------------------

def test_put_class_updates_name_and_color(env):
    client, container = env
    job_id = _allocate_job(client)
    _seed_class(container, job_id, {"id": "0", "name": "player", "color": "#ff0000"})

    resp = client.put(
        f"/tracking/jobs/{job_id}/classes/0",
        json={"name": "hero", "color": "#123456"},
    )
    assert resp.status_code == 200
    assert resp.json() == {"id": "0", "name": "hero", "color": "#123456"}


def test_put_class_missing_404(env):
    client, _ = env
    job_id = _allocate_job(client)
    resp = client.put(f"/tracking/jobs/{job_id}/classes/9", json={"name": "x"})
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# DELETE /jobs/{id}/classes/{class_id}
# ---------------------------------------------------------------------------

def test_delete_class_removes_row(env):
    client, container = env
    job_id = _allocate_job(client)
    _seed_class(container, job_id, {"id": "0", "name": "player", "color": "#ff0000"})

    resp = client.delete(f"/tracking/jobs/{job_id}/classes/0")
    assert resp.status_code == 200
    assert container.class_repo.get(job_id, "0") is None


def test_delete_class_in_use_409(env):
    client, container = env
    job_id = _allocate_job(client)
    _seed_class(container, job_id, {"id": "0", "name": "player", "color": "#ff0000"})
    # An object track references class_id 0 -> delete must be rejected.
    _seed_object(container, job_id, VALID_OBJECT)

    resp = client.delete(f"/tracking/jobs/{job_id}/classes/0")
    assert resp.status_code == 409
    # The row is still there.
    assert container.class_repo.get(job_id, "0") is not None


def test_delete_class_missing_404(env):
    client, _ = env
    job_id = _allocate_job(client)
    resp = client.delete(f"/tracking/jobs/{job_id}/classes/7")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# POST /tracking/jobs persists objects + classes to the new tables
# ---------------------------------------------------------------------------

def test_post_job_persists_objects_and_classes_to_new_tables(env, monkeypatch):
    client, container = env
    from foundry_api.models import ObjectTrack

    # No real worker dispatch in this test.
    async def no_op_dispatch(*_args):
        return None

    monkeypatch.setattr(container.services["tracking"], "start_tracking", no_op_dispatch)

    classes = [
        {"id": "0", "name": "player", "color": "#ff0000"},
        {"id": "1", "name": "enemy", "color": "#00ff00"},
    ]
    resp = client.post(
        "/tracking/jobs",
        json={"objects": [VALID_OBJECT], "classes": classes, "modelId": "base_plus"},
    )
    assert resp.status_code == 200
    body = resp.json()
    job_id = body["job_id"]

    # The response is the slim job (no objects/classes/steps keys).
    assert "objects" not in body
    assert "classes" not in body
    assert "steps" not in body
    assert body["objects_count"] == 1

    # Objects persisted to the JobObjects table.
    obj_row = container.object_repo.get(job_id, 1)
    assert obj_row is not None
    assert obj_row["className"] == "player"

    # Classes persisted to the JobClasses table.
    class_row = container.class_repo.get(job_id, "0")
    assert class_row is not None
    assert class_row["name"] == "player"
    assert container.class_repo.get(job_id, "1") is not None

    # The objects endpoint serves them back.
    objs = client.get(f"/tracking/jobs/{job_id}/objects").json()
    assert len(objs) == 1
    assert objs[0]["object_id"] == 1


def test_post_job_class_id_out_of_range_400(env, monkeypatch):
    client, container = env

    async def no_op_dispatch(*_args):
        return None

    monkeypatch.setattr(container.services["tracking"], "start_tracking", no_op_dispatch)

    # One class (index 0) but the object references class_id 1.
    resp = client.post(
        "/tracking/jobs",
        json={
            "objects": [dict(VALID_OBJECT, class_id=1)],
            "classes": [{"id": "0", "name": "player", "color": "#ff0000"}],
            "modelId": "base_plus",
        },
    )
    assert resp.status_code == 400
