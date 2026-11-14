"""Tests for ``GET /tracking/jobs`` (paginated summary cards, D2 + Issue 9).

The list endpoint returns an envelope ``{items, total, page, limit}`` where
``items`` are the slim card payload (identity, thumbnail, status, created_at,
draft, objects_count, review). The full-aggregate list mode (and the
``?summary=true`` param) is retired — per-job details come from
``GET /jobs/{id}`` + the object/class/steps sub-endpoints.

``objects_count`` comes from the maintained ``objectsCount`` column on the
job row, never from a table query. Filtering (``status`` / ``search``) and
pagination (``page`` / ``limit``) happen server-side (Issue 9).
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

SUMMARY_FIELDS = {
    "job_id",
    "video_file",
    "thumbnail_url",
    "status",
    "created_at",
    "last_accessed_at",
    "draft",
    "objects_count",
    "review",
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
        video_file="clip.mp4",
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


def _items(resp):
    """The ``items`` list from the paginated envelope."""
    return resp.json()["items"]


def test_list_returns_paginated_envelope(env):
    client, container = env
    _seed_job(container, "job-s1", draft=True)

    resp = client.get("/tracking/jobs")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body.keys()) == {"items", "total", "page", "limit"}
    assert body["total"] == 1
    assert body["page"] == 1
    assert body["limit"] == 20
    assert len(body["items"]) == 1
    entry = body["items"][0]
    assert set(entry.keys()) - {"live"} == SUMMARY_FIELDS
    assert entry["job_id"] == "job-s1"
    assert entry["draft"] is True
    assert entry["objects_count"] == 0
    assert entry["review"] is None
    # A signed link straight to storage, not a route on the API.
    assert entry["thumbnail_url"].endswith("source-videos/job-s1/clip.mp4.jpg")


def test_list_summary_param_is_ignored(env):
    """The retired ``?summary`` param no longer changes the response shape."""
    client, container = env
    _seed_job(container, "job-s2")

    resp = client.get("/tracking/jobs", params={"summary": "false"})
    assert resp.status_code == 200
    entry = _items(resp)[0]
    # Still the slim card shape (the param is gone from the signature).
    assert set(entry.keys()) - {"live"} == SUMMARY_FIELDS


def test_list_objects_count_from_maintained_column(env):
    client, container = env
    job_id = "job-s3"
    job = _seed_job(container, job_id)
    # Two objects in the JobObjects table + the maintained count column.
    _seed_object(container, job_id, VALID_OBJECT)
    _seed_object(container, job_id, dict(VALID_OBJECT, object_id=2, class_name="enemy"))
    job.objects_count = 2
    from foundry_api.storage import entities

    container.job_repo.upsert(entities.job_to_entity(job, objects_count=2))

    resp = client.get("/tracking/jobs")
    entry = next(item for item in _items(resp) if item["job_id"] == job_id)
    assert entry["objects_count"] == 2


def test_list_carries_review_summary(env):
    client, container = env
    review = {
        "completed": True,
        "framesReviewed": 10,
        "totalFrames": 10,
        "updatedAt": "2026-01-02T00:00:00+00:00",
    }
    # Seed via the in-memory working set: the review state lives in its own
    # table and is NOT re-attached when a job row is rebuilt from the table,
    # so a table-seeded job would list with review=None (current behavior).
    # Mark the working set loaded so list_jobs does not re-read the table
    # (which would clobber the in-memory review).
    job = _seed_job(container, "job-s4")
    job.review = review
    job_service = container.services["job"]
    job_service._jobs["job-s4"] = job
    job_service._loaded = True

    resp = client.get("/tracking/jobs")
    entry = next(item for item in _items(resp) if item["job_id"] == "job-s4")
    assert entry["review"] == review


def test_list_does_not_embed_full_aggregate(env):
    """The retired full-list mode is gone: no objects/classes/boxes/steps."""
    client, container = env
    job_id = "job-s5"
    _seed_job(container, job_id)
    _seed_object(container, job_id, VALID_OBJECT)

    resp = client.get("/tracking/jobs")
    entry = next(item for item in _items(resp) if item["job_id"] == job_id)
    for key in ("objects", "classes", "boxes", "steps", "progress", "output_dir"):
        assert key not in entry


# ---------------------------------------------------------------------------
# Pagination + server-side filtering (Issue 9)
# ---------------------------------------------------------------------------


def test_list_pagination_slices_and_reports_total(env):
    client, container = env
    for i in range(5):
        # Distinct created_at so the sort order is deterministic (desc).
        _seed_job(container, f"job-p{i}", created_at=f"2026-01-0{i + 1}T00:00:00+00:00")

    page1 = client.get("/tracking/jobs", params={"limit": 2, "page": 1}).json()
    assert page1["total"] == 5
    assert page1["limit"] == 2
    assert [j["job_id"] for j in page1["items"]] == ["job-p4", "job-p3"]

    page3 = client.get("/tracking/jobs", params={"limit": 2, "page": 3}).json()
    assert page3["total"] == 5
    assert [j["job_id"] for j in page3["items"]] == ["job-p0"]


def test_list_status_filter_is_server_side(env):
    client, container = env
    from foundry_api.models import TrackingJobStatus

    _seed_job(container, "job-c1", status=TrackingJobStatus.COMPLETED)
    _seed_job(container, "job-f1", status=TrackingJobStatus.FAILED)
    _seed_job(container, "job-t1", status=TrackingJobStatus.TRACKING)
    _seed_job(container, "job-d1", draft=True, status=TrackingJobStatus.QUEUED)

    completed = client.get("/tracking/jobs", params={"status": "completed"}).json()
    assert [j["job_id"] for j in completed["items"]] == ["job-c1"]

    # In-flight statuses collapse to the "progress" group. The QUEUED draft
    # (job-d1) is ALSO in-flight, so it appears here too — mirroring the
    # client's matchesJobFilter (the "draft" tab is a separate, status-
    # independent filter).
    progress = client.get("/tracking/jobs", params={"status": "progress"}).json()
    assert sorted(j["job_id"] for j in progress["items"]) == ["job-d1", "job-t1"]

    drafts = client.get("/tracking/jobs", params={"status": "draft"}).json()
    assert [j["job_id"] for j in drafts["items"]] == ["job-d1"]

    failed = client.get("/tracking/jobs", params={"status": "failed"}).json()
    assert [j["job_id"] for j in failed["items"]] == ["job-f1"]


def test_list_search_filters_by_video_name_and_job_id(env):
    client, container = env
    _seed_job(container, "job-v1", video_file="alpha_clip.mp4")
    _seed_job(container, "job-v2", video_file="beta_clip.mp4")
    _seed_job(container, "1001", video_file="gamma_clip.mp4")

    by_video = client.get("/tracking/jobs", params={"search": "ALPHA"}).json()
    assert [j["job_id"] for j in by_video["items"]] == ["job-v1"]

    by_id = client.get("/tracking/jobs", params={"search": "job-v2"}).json()
    assert [j["job_id"] for j in by_id["items"]] == ["job-v2"]

    # The Job#<id> display name is searchable for numeric ids.
    by_display = client.get("/tracking/jobs", params={"search": "JOB#1001"}).json()
    assert [j["job_id"] for j in by_display["items"]] == ["1001"]


def test_list_status_and_search_combine(env):
    client, container = env
    from foundry_api.models import TrackingJobStatus

    _seed_job(container, "job-x1", video_file="alpha.mp4", status=TrackingJobStatus.COMPLETED)
    _seed_job(container, "job-x2", video_file="alpha.mp4", status=TrackingJobStatus.FAILED)

    resp = client.get(
        "/tracking/jobs", params={"status": "completed", "search": "alpha"}
    ).json()
    assert [j["job_id"] for j in resp["items"]] == ["job-x1"]
    assert resp["total"] == 1


def test_job_stats_aggregates_over_all_jobs(env):
    """The Home stat cards come from ``GET /jobs/stats`` (Issue 9) — computed
    over the whole job set, not a single page."""
    client, container = env
    from foundry_api.models import TrackingJob

    # Two jobs with objects + one completed review.
    j1 = _seed_job(container, "job-st1")
    j1.objects_count = 3
    j2 = _seed_job(container, "job-st2")
    j2.objects_count = 4
    j2.review = {
        "completed": True,
        "framesReviewed": 10,
        "totalFrames": 10,
        "updatedAt": "2026-01-02T00:00:00+00:00",
    }
    # A third job with an INCOMPLETE review (must not count its frames).
    j3 = _seed_job(container, "job-st3")
    j3.review = {"completed": False, "framesReviewed": 5, "totalFrames": 8,
                 "updatedAt": "2026-01-02T00:00:00+00:00"}
    # Seed the working set so the in-memory review/objects_count survive.
    job_service = container.services["job"]
    for job in (j1, j2, j3):
        job_service._jobs[job.job_id] = job
    job_service._loaded = True

    resp = client.get("/tracking/jobs/stats")
    assert resp.status_code == 200
    assert resp.json() == {"jobs": 3, "objectsLabeled": 7, "framesReviewed": 10}


# ---------------------------------------------------------------------------
# Recently accessed (Issue 13): POST /jobs/{id}/access + recency sort
# ---------------------------------------------------------------------------


def test_access_endpoint_sets_last_accessed_at(env):
    client, container = env
    _seed_job(container, "job-a1")

    resp = client.post("/tracking/jobs/job-a1/access")
    # 204 No Content (Issue 10E): the stamp is persisted, not returned.
    assert resp.status_code == 204

    # Persisted to the row (the column survives a working-set reload).
    row = container.job_repo.get("job-a1")
    assert row["lastAccessedAt"]


def test_access_endpoint_missing_job_404(env):
    client, _ = env
    assert client.post("/tracking/jobs/nope/access").status_code == 404


def test_list_sorts_by_last_accessed_then_created(env):
    """Most recently accessed first; a never-accessed job falls back to its
    created time (legacy rows have no lastAccessedAt column)."""
    client, container = env
    # job-old was created first but accessed most recently -> must lead.
    _seed_job(
        container, "job-old",
        created_at="2026-01-01T00:00:00+00:00",
        last_accessed_at="2026-02-03T00:00:00+00:00",
    )
    # job-new was created last but never accessed -> sorts by created_at.
    _seed_job(container, "job-new", created_at="2026-02-01T00:00:00+00:00")
    # job-mid: accessed between the other two stamps.
    _seed_job(
        container, "job-mid",
        created_at="2026-01-15T00:00:00+00:00",
        last_accessed_at="2026-01-20T00:00:00+00:00",
    )

    resp = client.get("/tracking/jobs")
    assert [j["job_id"] for j in _items(resp)] == ["job-old", "job-new", "job-mid"]


def test_access_reorders_the_list(env):
    """Opening a job moves it to the front of the list (the user-visible
    effect of Issue 13)."""
    client, container = env
    _seed_job(container, "job-r1", created_at="2026-01-01T00:00:00+00:00")
    _seed_job(container, "job-r2", created_at="2026-01-02T00:00:00+00:00")

    before = client.get("/tracking/jobs")
    assert [j["job_id"] for j in _items(before)] == ["job-r2", "job-r1"]

    # Open the older job (204 No Content, Issue 10E — the stamp is persisted).
    assert client.post("/tracking/jobs/job-r1/access").status_code == 204
    after = client.get("/tracking/jobs")
    assert [j["job_id"] for j in _items(after)] == ["job-r1", "job-r2"]
    # The summary card carries the stamp.
    entry = next(j for j in _items(after) if j["job_id"] == "job-r1")
    assert entry["last_accessed_at"]


def test_legacy_row_without_access_column_loads_as_none(env):
    """A row written before the column existed (no lastAccessedAt key) loads
    with last_accessed_at=None and sorts by created_at — no migration."""
    client, container = env
    from foundry_api.models import TrackingJob, TrackingJobStatus
    from foundry_api.storage import entities

    job = TrackingJob(
        job_id="job-legacy",
        video_file="clip.mp4",
        output_dir="/opt/uploads/tracking/job-legacy",
        status=TrackingJobStatus.QUEUED,
        created_at="2026-01-05T00:00:00+00:00",
        updated_at="2026-01-05T00:00:00+00:00",
    )
    row = entities.job_to_entity(job)
    row.pop("lastAccessedAt", None)  # simulate a pre-migration row
    container.job_repo.upsert(row)

    resp = client.get("/tracking/jobs")
    entry = next(j for j in _items(resp) if j["job_id"] == "job-legacy")
    assert entry["last_accessed_at"] is None
