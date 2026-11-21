"""Q30: GET /api/v1/jobs/{jobId}/runs — one view of every background run of a job.

The run record is the truth; this endpoint lists the user-visible kinds
(tracking, training, quality, reanchor) newest first, with the same percent
and ETA the job card shows. The per-kind endpoints are untouched.
"""

import asyncio
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from foundry_api.auth.service import USER_ID_BASE
from foundry_api.dispatch.messages import JobKind
from foundry_api.dispatch.runs import RunRecord, utcnow
from foundry_api.dispatch.state_machine import RunState
from foundry_api.models import TrackingJob, TrackingJobStatus
from foundry_api.storage import entities

# Attempt ids are ULID-shaped (time-ordered): these sort "old, newer, newest".
OLD = "01HZZZZZZZZZZZZZZZZZZZZZ01"
MID = "01HZZZZZZZZZZZZZZZZZZZZZ02"
NEW = "01HZZZZZZZZZZZZZZZZZZZZZ03"


def _job(job_id: str, user_id: int = USER_ID_BASE, status=TrackingJobStatus.COMPLETED) -> TrackingJob:
    return TrackingJob(
        job_id=job_id, video_file="clip.mp4", output_dir="x", objects=[], status=status,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00",
        user_id=user_id,
    )


def _run(kind: JobKind, job_id: str, attempt_id: str, state: RunState = RunState.COMPLETED,
         stage: str = "", progress: float = 0.0, **extra) -> RunRecord:
    rec = RunRecord(
        job_id=job_id, attempt_id=attempt_id, kind=kind, user_id=USER_ID_BASE,
        state=state, stage=stage, progress=progress,
        queued_at=utcnow() - timedelta(hours=1),
    )
    for name, value in extra.items():
        setattr(rec, name, value)
    return rec


@pytest.fixture()
def client(fake_container):
    from foundry_api.main import app

    with TestClient(app) as test_client:
        yield test_client, fake_container


def _seed_job(container, job_id: str, **extra) -> None:
    container.job_repo.upsert(entities.job_to_entity(_job(job_id, **extra)))


def _seed_run(container, record: RunRecord) -> None:
    assert container.run_repo.create(record.to_entity())


def test_it_lists_every_user_visible_kind_of_the_job_newest_first(client):
    test_client, container = client
    _seed_job(container, "1001")
    _seed_run(container, _run(JobKind.TRACKING_RUN, "1001", OLD, stage="tracking", progress=100.0))
    _seed_run(container, _run(JobKind.QUALITY_RUN, "1001", MID, stage="quality", progress=100.0))
    _seed_run(container, _run(JobKind.TRAINING_RUN, "1001", NEW, state=RunState.RUNNING, stage="training", progress=50.0))
    # Another job's run must not leak in.
    _seed_job(container, "1002")
    _seed_run(container, _run(JobKind.TRACKING_RUN, "1002", "01HZZZZZZZZZZZZZZZZZZZZZ99"))

    res = test_client.get("/api/v1/jobs/1001/runs")
    assert res.status_code == 200
    items = res.json()["items"]
    assert [(i["kind"], i["runId"]) for i in items] == [
        ("training", NEW), ("quality", MID), ("tracking", OLD),
    ]
    # The fields the brief names, in camelCase.
    first = items[0]
    assert set(first) == {
        "runId", "jobId", "kind", "state", "percent", "stage", "currentFrame", "totalFrames",
        "etaSeconds", "queuePosition", "queuedAt", "startedAt", "finishedAt", "error",
        "ended", "cancellable",
    }
    assert first["jobId"] == "1001" and first["state"] == "RUNNING"
    assert first["ended"] is False and first["cancellable"] is True
    assert items[1]["ended"] is True and items[1]["cancellable"] is False


def test_an_internal_kind_is_never_listed(client):
    test_client, container = client
    _seed_job(container, "1001")
    _seed_run(container, _run(JobKind.MEDIA_PROBE, "1001", OLD))
    _seed_run(container, _run(JobKind.DATASET_PREPARE, "1001", MID))
    res = test_client.get("/api/v1/jobs/1001/runs")
    assert res.status_code == 200
    assert res.json() == {"items": []}


def test_the_kind_and_active_filters_narrow_the_list(client):
    test_client, container = client
    _seed_job(container, "1001")
    _seed_run(container, _run(JobKind.TRACKING_RUN, "1001", OLD))
    _seed_run(container, _run(JobKind.TRACKING_RUN, "1001", MID, state=RunState.RUNNING, stage="tracking", progress=40.0))
    _seed_run(container, _run(JobKind.TRAINING_RUN, "1001", NEW, state=RunState.RUNNING, stage="training", progress=10.0))

    kinds = test_client.get("/api/v1/jobs/1001/runs", params={"kind": "tracking"}).json()["items"]
    assert [i["runId"] for i in kinds] == [MID, OLD]

    active = test_client.get("/api/v1/jobs/1001/runs", params={"active": "true"}).json()["items"]
    assert [i["runId"] for i in active] == [NEW, MID]

    both = test_client.get("/api/v1/jobs/1001/runs", params={"kind": "tracking", "active": "true"}).json()["items"]
    assert [i["runId"] for i in both] == [MID]

    # An unknown kind is a validation error, not an empty list.
    assert test_client.get("/api/v1/jobs/1001/runs", params={"kind": "nope"}).status_code == 422


def test_another_users_job_is_a_404_like_a_missing_one(client):
    test_client, container = client
    _seed_job(container, "1001", user_id=USER_ID_BASE + 8)
    _seed_run(container, _run(JobKind.TRACKING_RUN, "1001", OLD))
    assert test_client.get("/api/v1/jobs/1001/runs").status_code == 404
    assert test_client.get("/api/v1/jobs/9999/runs").status_code == 404


def test_percent_comes_from_progress_and_eta_is_hidden_without_live_data(client):
    test_client, container = client
    _seed_job(container, "1001")
    # Stage "tracking" is the 5-90 band: stage-local 50% is 47.5 overall.
    _seed_run(container, _run(JobKind.TRACKING_RUN, "1001", OLD,
                              state=RunState.RUNNING, stage="tracking", progress=50.0,
                              started_at=utcnow() - timedelta(minutes=10)))
    item = test_client.get("/api/v1/jobs/1001/runs").json()["items"][0]
    assert item["percent"] == 47.5
    # No live progress snapshot (no worker heartbeating): the ETA is hidden.
    assert item["etaSeconds"] is None


def test_eta_is_the_worker_rate_from_the_live_snapshot_when_it_is_trustworthy(client):
    test_client, container = client
    _seed_job(container, "1001")
    _seed_run(container, _run(JobKind.TRACKING_RUN, "1001", OLD,
                              state=RunState.RUNNING, stage="tracking", progress=50.0,
                              started_at=utcnow() - timedelta(minutes=10)))
    # The worker's own recent-rate estimate, as the live progress snapshot holds it.
    from foundry_api.realtime.publisher import EventPublisher
    from foundry_api.realtime.streams import InMemoryStreams

    backend = InMemoryStreams()
    container.events = EventPublisher(backend)
    asyncio.run(backend.set_hash(
        f"{container.events.key_prefix}job:1001:progress",
        {"etaSeconds": "120", "percent": "47.5", "updatedAt": "2026-11-18T00:00:00+00:00"},
    ))
    item = test_client.get("/api/v1/jobs/1001/runs").json()["items"][0]
    assert item["etaSeconds"] == 120.0


def test_queue_position_is_reported_for_a_waiting_run(client):
    test_client, container = client
    _seed_job(container, "1001")
    first = _run(JobKind.TRACKING_RUN, "1001", OLD, state=RunState.QUEUED,
                 queued_at=utcnow() - timedelta(minutes=2))
    second = _run(JobKind.TRACKING_RUN, "1001", NEW, state=RunState.QUEUED,
                  queued_at=utcnow() - timedelta(minutes=1))
    _seed_run(container, first)
    _seed_run(container, second)
    items = test_client.get("/api/v1/jobs/1001/runs").json()["items"]
    by_id = {i["runId"]: i for i in items}
    assert by_id[OLD]["queuePosition"] == 1
    assert by_id[NEW]["queuePosition"] == 2
    assert by_id[OLD]["cancellable"] is True


def test_the_error_is_the_already_safe_message_from_the_run_row(client):
    test_client, container = client
    _seed_job(container, "1001")
    _seed_run(container, _run(JobKind.TRACKING_RUN, "1001", OLD, state=RunState.FAILED,
                              error="Tracking failed."))
    item = test_client.get("/api/v1/jobs/1001/runs").json()["items"][0]
    assert item["error"] == "Tracking failed."
    assert item["state"] == "FAILED" and item["ended"] is True
