"""``GET /api/v1/jobs``: card fields, filtering, search, paging, totals and recency (ported from the old list tests)."""

import pytest
from fastapi.testclient import TestClient

from cvf_core.domain.models import ObjectTrack, TrackingJob, TrackingJobStatus
from occiplab_api.storage import entities

VALID_OBJECT = {
    "object_id": 1, "class_id": 0, "class_name": "player", "start_frame": 0, "start_time": 0.0,
    "initial_bbox": {"x1": 10, "y1": 10, "x2": 50, "y2": 60},
}


@pytest.fixture()
def env(fake_container):
    from occiplab_api.main import app

    with TestClient(app) as client:
        yield client, fake_container


def seed(container, job_id, **kwargs):
    defaults = dict(
        job_id=job_id, video_file="clip.mp4", output_dir=f"/opt/uploads/tracking/{job_id}",
        status=TrackingJobStatus.QUEUED, progress=0.0,
        created_at="2026-01-01T00:00:00+00:00", updated_at="2026-01-01T00:00:00+00:00",
    )
    defaults.update(kwargs)
    job = TrackingJob(**defaults)
    container.job_repo.upsert(entities.job_to_entity(job))
    return job


def seed_tracking(container, job_id):
    """A job whose run is under way: the job row says so and so does its one object."""
    job = seed(container, job_id, status=TrackingJobStatus.TRACKING)
    container.object_repo.upsert(entities.object_to_entity(job_id, ObjectTrack.from_dict(dict(VALID_OBJECT, track_state="tracking"))))
    return job


def ids(response):
    return [item["jobId"] for item in response.json()["items"]]


def test_a_card_has_the_summary_fields_and_a_signed_thumbnail(env):
    client, container = env
    seed(container, "job-s1", draft=True)
    entry = client.get("/api/v1/jobs").json()["items"][0]
    assert entry["jobId"] == "job-s1" and entry["draft"] is True and entry["objectsCount"] == 0
    assert entry.get("review") is None
    assert entry["thumbnailUrl"] == "/api/v1/jobs/job-s1/thumbnail"  # a path that needs sign-in, not a storage link
    for key in ("objects", "classes", "boxes", "steps", "outputDir"):
        assert key not in entry


def test_the_object_count_comes_from_the_maintained_column(env):
    client, container = env
    job = seed(container, "job-s3")
    for object_id in (1, 2):
        container.object_repo.upsert(entities.object_to_entity("job-s3", ObjectTrack.from_dict(dict(VALID_OBJECT, object_id=object_id))))
    container.job_repo.upsert(entities.job_to_entity(job, objects_count=2))
    entry = next(i for i in client.get("/api/v1/jobs").json()["items"] if i["jobId"] == "job-s3")
    assert entry["objectsCount"] == 2


def test_a_card_carries_the_review_summary(env):
    client, container = env
    review = {"completed": True, "framesReviewed": 10, "totalFrames": 10, "updatedAt": "2026-01-02T00:00:00+00:00"}
    job = seed(container, "job-s4")
    job.review = review
    service = container.services["job"]
    service._jobs["job-s4"] = job
    service._loaded = True
    entry = next(i for i in client.get("/api/v1/jobs").json()["items"] if i["jobId"] == "job-s4")
    assert entry["review"] == review


def test_paging_slices_and_reports_the_total(env):
    client, container = env
    for i in range(5):
        seed(container, f"job-p{i}", created_at=f"2026-01-0{i + 1}T00:00:00+00:00")
    first = client.get("/api/v1/jobs", params={"limit": 2}).json()
    assert first["total"] == 5 and [j["jobId"] for j in first["items"]] == ["job-p4", "job-p3"]
    second = client.get("/api/v1/jobs", params={"limit": 2, "cursor": first["nextCursor"]}).json()
    assert [j["jobId"] for j in second["items"]] == ["job-p2", "job-p1"]
    last = client.get("/api/v1/jobs", params={"limit": 2, "cursor": second["nextCursor"]}).json()
    assert [j["jobId"] for j in last["items"]] == ["job-p0"] and not last.get("nextCursor")


def test_the_status_filter_is_applied_by_the_server(env):
    client, container = env
    seed(container, "job-c1", status=TrackingJobStatus.COMPLETED)
    seed(container, "job-f1", status=TrackingJobStatus.FAILED)
    seed(container, "job-t1", status=TrackingJobStatus.TRACKING)
    seed(container, "job-d1", draft=True, status=TrackingJobStatus.QUEUED)
    assert ids(client.get("/api/v1/jobs", params={"status": "completed"})) == ["job-c1"]
    # In-flight statuses collapse to the "progress" group; a draft is not in it (it has not been started).
    assert ids(client.get("/api/v1/jobs", params={"status": "progress"})) == ["job-t1"]
    assert ids(client.get("/api/v1/jobs", params={"status": "draft"})) == ["job-d1"]
    assert ids(client.get("/api/v1/jobs", params={"status": "failed"})) == ["job-f1"]


def test_search_matches_the_video_name_the_id_and_the_display_name(env):
    client, container = env
    seed(container, "job-v1", video_file="alpha_clip.mp4")
    seed(container, "job-v2", video_file="beta_clip.mp4")
    seed(container, "1001", video_file="gamma_clip.mp4")
    assert ids(client.get("/api/v1/jobs", params={"search": "ALPHA"})) == ["job-v1"]
    assert ids(client.get("/api/v1/jobs", params={"search": "job-v2"})) == ["job-v2"]
    assert ids(client.get("/api/v1/jobs", params={"search": "JOB#1001"})) == ["1001"]


def test_status_and_search_combine(env):
    client, container = env
    seed(container, "job-x1", video_file="alpha.mp4", status=TrackingJobStatus.COMPLETED)
    seed(container, "job-x2", video_file="alpha.mp4", status=TrackingJobStatus.FAILED)
    body = client.get("/api/v1/jobs", params={"status": "completed", "search": "alpha"}).json()
    assert [j["jobId"] for j in body["items"]] == ["job-x1"] and body["total"] == 1


def test_the_first_page_totals_cover_every_job_not_just_the_page(env):
    client, container = env
    j1 = seed(container, "job-st1")
    j1.objects_count = 3
    j2 = seed(container, "job-st2")
    j2.objects_count = 4
    j2.review = {"completed": True, "framesReviewed": 10, "totalFrames": 10, "updatedAt": "2026-01-02T00:00:00+00:00"}
    j3 = seed(container, "job-st3")
    j3.review = {"completed": False, "framesReviewed": 5, "totalFrames": 8, "updatedAt": "2026-01-02T00:00:00+00:00"}
    service = container.services["job"]
    for job in (j1, j2, j3):
        service._jobs[job.job_id] = job
    service._loaded = True
    stats = client.get("/api/v1/jobs", params={"limit": 1}).json()["stats"]
    assert stats == {"jobs": 3, "objectsLabeled": 7, "framesReviewed": 10}  # an unfinished review adds no frames


def test_opening_a_job_records_it_and_moves_it_to_the_front(env):
    client, container = env
    seed(container, "job-r1", created_at="2026-01-01T00:00:00+00:00")
    seed(container, "job-r2", created_at="2026-01-02T00:00:00+00:00")
    assert ids(client.get("/api/v1/jobs")) == ["job-r2", "job-r1"]
    assert client.put("/api/v1/me/recent-jobs/job-r1").status_code == 204
    assert container.job_repo.get("job-r1")["lastAccessedAt"]
    assert ids(client.get("/api/v1/jobs")) == ["job-r1", "job-r2"]
    assert client.put("/api/v1/me/recent-jobs/nope").status_code == 404


def test_the_list_sorts_by_last_access_then_creation(env):
    client, container = env
    seed(container, "job-old", created_at="2026-01-01T00:00:00+00:00", last_accessed_at="2026-02-03T00:00:00+00:00")
    seed(container, "job-new", created_at="2026-02-01T00:00:00+00:00")
    seed(container, "job-mid", created_at="2026-01-15T00:00:00+00:00", last_accessed_at="2026-01-20T00:00:00+00:00")
    assert ids(client.get("/api/v1/jobs")) == ["job-old", "job-new", "job-mid"]


def test_the_card_live_percent_comes_from_the_run_record(env):
    """Q27: the card's live bar is the run's overall weighted percent, not the
    worker's stage-local number. A tracking run at stage-local 50% (band 5-90)
    is 47.5% overall, whatever the job row's own progress says."""
    from cvf_core.domain.state_machine import RunState
    from cvf_core.queue.messages import JobKind
    from occiplab_api.auth.service import USER_ID_BASE
    from occiplab_api.dispatch.runs import RunRecord

    client, container = env
    seed(container, "job-live", status=TrackingJobStatus.TRACKING, progress=50.0)
    run = RunRecord(
        job_id="job-live", attempt_id="01HZZZZZZZZZZZZZZZZZZZZZZZ", kind=JobKind.TRACKING_RUN,
        user_id=USER_ID_BASE, state=RunState.RUNNING, stage="tracking", progress=50.0,
    )
    assert container.run_repo.create(run.to_entity())
    entry = next(i for i in client.get("/api/v1/jobs").json()["items"] if i["jobId"] == "job-live")
    assert entry["live"]["percent"] == 47.5  # 5 + 85 * 0.5, not the raw 50.0
    assert entry["live"]["stage"] == "tracking"


def test_a_waiting_run_shows_the_stage_as_queued(env):
    """A tracking run that is still waiting (QUEUED or RETRYING) has no
    stage yet, so the card says "queued", not "tracking"."""
    from cvf_core.domain.state_machine import RunState
    from cvf_core.queue.messages import JobKind
    from occiplab_api.auth.service import USER_ID_BASE
    from occiplab_api.dispatch.runs import RunRecord

    client, container = env
    for state, job_id in ((RunState.QUEUED, "job-wait-q"), (RunState.RETRYING, "job-wait-r")):
        seed(container, job_id, status=TrackingJobStatus.TRACKING)
        run = RunRecord(
            job_id=job_id, attempt_id="01HZZZZZZZZZZZZZZZZZZZZZZZ", kind=JobKind.TRACKING_RUN,
            user_id=USER_ID_BASE, state=state,
        )
        assert container.run_repo.create(run.to_entity())
    entries = {i["jobId"]: i for i in client.get("/api/v1/jobs").json()["items"]}
    assert entries["job-wait-q"]["live"]["stage"] == "queued"
    assert entries["job-wait-r"]["live"]["stage"] == "queued"


def test_a_job_created_with_a_name_keeps_it_cleaned(env):
    client, container = env
    res = client.post("/api/v1/jobs", json={"name": "  Night   shift  ", "classes": []})
    assert res.status_code == 201 and res.json()["name"] == "Night shift"
    assert container.job_repo.get(res.json()["jobId"])["name"] == "Night shift"
    assert client.get("/api/v1/jobs").json()["items"][0]["name"] == "Night shift"


def test_a_name_longer_than_the_limit_is_cut_to_80_characters(env):
    client, _ = env
    res = client.post("/api/v1/jobs", json={"name": "x" * 120})
    assert res.status_code == 201 and res.json()["name"] == "x" * 80


@pytest.mark.parametrize("name", ["", "   ", "\t\n"])
def test_an_empty_name_is_refused_and_creates_no_job(env, name):
    client, container = env
    before = client.get("/api/v1/jobs").json()["total"]
    res = client.post("/api/v1/jobs", json={"name": name})
    assert res.status_code == 422
    assert client.get("/api/v1/jobs").json()["total"] == before


def test_omitting_the_name_keeps_the_default(env):
    client, container = env
    res = client.post("/api/v1/jobs", json={"classes": []})
    assert res.status_code == 201 and res.json()["name"] == "Untitled job"
    assert not container.job_repo.get(res.json()["jobId"]).get("name")


# -- the step filter and the count of every step -------------------------------------------------------------------------------


def test_every_job_is_at_exactly_one_step_and_the_counts_add_up(env):
    client, container = env
    seed(container, "job-st-a", video_file="", draft=True)
    seed_tracking(container, "job-st-b")
    seed(container, "job-st-c", status=TrackingJobStatus.COMPLETED)
    body = client.get("/api/v1/jobs").json()
    counts = body["stepCounts"]
    assert set(counts) == {"needs_video", "needs_boxes", "ready_to_track", "tracking", "to_review", "ready_to_publish", "published"}
    assert sum(counts.values()) == body["total"] == 3
    assert counts["needs_video"] == 1 and counts["tracking"] == 1
    seen = []
    for step, count in counts.items():
        found = client.get(f"/api/v1/jobs?step={step}").json()
        assert found["total"] == count and found["stepCounts"] == counts  # the counts do not depend on the filter
        assert all(item["step"] == step for item in found["items"])
        seen += ids(client.get(f"/api/v1/jobs?step={step}"))
    assert sorted(seen) == ["job-st-a", "job-st-b", "job-st-c"]  # none twice, none missing


def test_the_step_counts_follow_the_search_and_a_step_joins_a_status(env):
    client, container = env
    seed(container, "job-find-1", video_file="", draft=True)
    seed_tracking(container, "job-find-2")
    seed(container, "job-other", video_file="", draft=True)
    body = client.get("/api/v1/jobs?search=find").json()
    assert body["total"] == 2 and sum(body["stepCounts"].values()) == 2
    assert client.get("/api/v1/jobs?search=find&step=needs_video").json()["total"] == 1
    assert ids(client.get("/api/v1/jobs?step=needs_video&status=draft")) == ["job-other", "job-find-1"] or set(
        ids(client.get("/api/v1/jobs?step=needs_video&status=draft"))
    ) == {"job-find-1", "job-other"}
    assert client.get("/api/v1/jobs?step=needs_video&status=failed").json()["total"] == 0


def test_an_unknown_step_is_refused_and_a_job_running_counts_as_tracking(env):
    client, container = env
    seed_tracking(container, "job-run")
    assert client.get("/api/v1/jobs?step=nonsense").status_code == 422
    assert client.get("/api/v1/jobs?step=").status_code == 422
    assert ids(client.get("/api/v1/jobs?step=tracking")) == ["job-run"]
