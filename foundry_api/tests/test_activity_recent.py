"""The Activity center's data: running work, what ended in the last week, and the seen mark that works across devices."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from foundry_api.dispatch.messages import JobKind
from foundry_api.dispatch.runs import RunRecord
from foundry_api.dispatch.state_machine import RunState
from foundry_api.models import TrackingJob, TrackingJobStatus
from foundry_api.storage import entities

JOB = "job-act"


@pytest.fixture()
def env(fake_container):
    from foundry_api.auth.service import USER_ID_BASE
    from foundry_api.main import app

    job = TrackingJob(
        job_id=JOB, video_file="clip.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00", user_id=USER_ID_BASE,
    )
    fake_container.job_repo.upsert(entities.job_to_entity(job))
    with TestClient(app) as client:
        yield client, fake_container, USER_ID_BASE


def _put_run(container, user_id, attempt, state, *, kind=JobKind.TRACKING_RUN, finished_ago=None, job=JOB):
    now = datetime.now(timezone.utc)
    run = RunRecord(job_id=job, attempt_id=attempt, kind=kind, user_id=user_id, state=state, queued_at=now - timedelta(hours=1))
    if finished_ago is not None:
        run.finished_at = now - finished_ago
    container.run_repo.create(run.to_entity())


def test_recent_lists_what_ended_in_the_last_week_newest_first_and_leaves_out_older_work(env):
    client, container, uid = env
    _put_run(container, uid, "A1", RunState.COMPLETED, finished_ago=timedelta(hours=3))
    _put_run(container, uid, "A2", RunState.FAILED, kind=JobKind.TRAINING_RUN, finished_ago=timedelta(hours=1))
    _put_run(container, uid, "A3", RunState.COMPLETED, finished_ago=timedelta(days=9))
    _put_run(container, uid, "A4", RunState.COMPLETED, kind=JobKind.MEDIA_PROBE, finished_ago=timedelta(hours=1))  # never user-visible
    body = client.get("/api/v1/me/activity", params={"include": "recent"}).json()
    assert [(r["runId"], r["kind"], r["state"]) for r in body["recent"]] == [("A2", "training", "FAILED"), ("A1", "tracking", "COMPLETED")]
    assert all(r["ended"] for r in body["recent"]) and body["items"] == []


def test_running_work_is_listed_apart_from_what_ended(env):
    client, container, uid = env
    _put_run(container, uid, "B1", RunState.RUNNING)
    body = client.get("/api/v1/me/activity", params={"include": "recent"}).json()
    assert [(r["runId"], r["state"]) for r in body["items"]] == [("B1", "RUNNING")]
    assert body["recent"] == []


def test_without_include_the_list_is_only_the_running_work(env):
    client, container, uid = env
    _put_run(container, uid, "C1", RunState.COMPLETED, finished_ago=timedelta(hours=1))
    body = client.get("/api/v1/me/activity").json()
    assert body["items"] == [] and body["recent"] == [] and body["activitySeenAt"] is None
    assert client.get("/api/v1/me/activity", params={"include": "nonsense"}).status_code == 400


def test_other_users_work_is_never_listed(env):
    client, container, uid = env
    from foundry_api.auth.service import USER_ID_BASE

    other = TrackingJob(
        job_id="job-else", video_file="x.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00", user_id=USER_ID_BASE + 5,
    )
    container.job_repo.upsert(entities.job_to_entity(other))
    _put_run(container, USER_ID_BASE + 5, "D1", RunState.COMPLETED, finished_ago=timedelta(hours=1), job="job-else")
    assert client.get("/api/v1/me/activity", params={"include": "recent"}).json()["recent"] == []


def test_marking_activity_seen_stores_the_time_on_the_server_and_shows_it_next_time(env):
    client, _, _ = env
    assert client.get("/api/v1/me/activity", params={"include": "recent"}).json()["activitySeenAt"] is None
    before = datetime.now(timezone.utc)
    assert client.post("/api/v1/me/activity/seen").status_code == 200
    seen = client.get("/api/v1/me/activity", params={"include": "recent"}).json()["activitySeenAt"]
    assert before <= datetime.fromisoformat(seen) <= datetime.now(timezone.utc)
    # It sits with the other preferences, so it follows the person to another browser and does not disturb them.
    assert client.patch("/api/v1/me/preferences", json={"theme": "dark"}).json()["activitySeenAt"] == seen
