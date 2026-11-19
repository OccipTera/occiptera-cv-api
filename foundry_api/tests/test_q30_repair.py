"""Q30: repair of jobs left behind by a restart, and one ended event per run.

A run that finished while the API was down (or whose in-process listener never
ran) must not keep its job in an in-flight status forever. ``repair_jobs`` is
called at start-up and on every reconciler pass; these tests drive it directly
against the fake container and count the events a fake bus receives.
"""

import asyncio
from datetime import datetime, timedelta

import pytest

from foundry_api.auth.service import USER_ID_BASE
from foundry_api.dispatch.messages import JobKind
from foundry_api.dispatch.runs import RunRecord, utcnow
from foundry_api.dispatch.state_machine import RunState
from foundry_api.models import TrackingJob, TrackingJobStatus
from foundry_api.storage import entities
from foundry_api.blob import keys as blob_keys


class _Bus:
    """A fake events publisher that records every published event."""

    def __init__(self) -> None:
        self.events: list[dict] = []

    async def publish(self, user_id, event):
        self.events.append(event)
        return "1-0"


def _job(job_id: str, status: TrackingJobStatus, **extra) -> TrackingJob:
    return TrackingJob(
        job_id=job_id, video_file="clip.mp4", output_dir="x", objects=[], status=status,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00",
        user_id=USER_ID_BASE, **extra,
    )


def _seed_job(container, job: TrackingJob) -> None:
    container.job_repo.upsert(entities.job_to_entity(job))


def _seed_run(container, kind: JobKind, job_id: str, attempt_id: str, state: RunState,
              finished: bool = True, **extra) -> RunRecord:
    rec = RunRecord(
        job_id=job_id, attempt_id=attempt_id, kind=kind, user_id=USER_ID_BASE,
        state=state, queued_at=utcnow() - timedelta(hours=1),
        finished_at=utcnow() - timedelta(minutes=30) if finished else None,
        **extra,
    )
    assert container.run_repo.create(rec.to_entity())
    return rec


@pytest.fixture()
def env(fake_container):
    bus = _Bus()
    fake_container.events = bus
    yield fake_container, bus
    fake_container.events = None


def _ended(bus: _Bus, job_id: str, scope: str) -> list[dict]:
    """The run-ended events: scope = the kind name, event name
    ``<kind>.completed|failed|cancelled``, type status, data.status terminal.
    (The log-derived ``job.*`` events are a different catalogue and are not
    counted here.)"""
    suffixes = ("completed", "failed", "cancelled")
    return [
        e for e in bus.events
        if e.get("jobId") == job_id and e.get("scope") == scope and e.get("type") == "status"
        and e.get("event") == f"{scope}.{e.get('data', {}).get('status', '').lower()}"
        and e.get("event", "").rsplit(".", 1)[-1] in suffixes
        and e.get("data", {}).get("status") in ("COMPLETED", "FAILED", "CANCELLED")
    ]


def test_a_job_stuck_in_tracking_with_a_completed_run_becomes_completed_and_ends(env):
    container, bus = env
    _seed_job(container, _job("1001", TrackingJobStatus.TRACKING, progress=90.0))
    _seed_run(container, JobKind.TRACKING_RUN, "1001", "01HZZZZZZZZZZZZZZZZZZZZZ01", RunState.COMPLETED)

    repaired = asyncio.run(container.services["tracking"].repair_jobs())

    assert repaired == 1
    job = entities.job_from_entity(container.job_repo.get("1001"))
    assert job.status == TrackingJobStatus.COMPLETED
    ended = _ended(bus, "1001", "tracking")
    assert len(ended) == 1
    assert ended[0]["event"] == "tracking.completed"
    assert ended[0]["data"]["status"] == "COMPLETED"


def test_a_failed_run_fails_the_job_and_publishes_the_ended_event(env):
    container, bus = env
    _seed_job(container, _job("1001", TrackingJobStatus.TRACKING))
    _seed_run(container, JobKind.TRACKING_RUN, "1001", "01HZZZZZZZZZZZZZZZZZZZZZ01",
              RunState.FAILED, error="Tracking failed.")

    repaired = asyncio.run(container.services["tracking"].repair_jobs())

    assert repaired == 1
    job = entities.job_from_entity(container.job_repo.get("1001"))
    assert job.status == TrackingJobStatus.FAILED
    ended = _ended(bus, "1001", "tracking")
    assert len(ended) == 1 and ended[0]["event"] == "tracking.failed"
    assert ended[0]["data"]["status"] == "FAILED"


def test_a_cancelled_run_cancels_the_job_and_removes_its_dataset(env):
    container, bus = env
    _seed_job(container, _job("1001", TrackingJobStatus.TRACKING))
    _seed_run(container, JobKind.TRACKING_RUN, "1001", "01HZZZZZZZZZZZZZZZZZZZZZ01", RunState.CANCELLED)
    # A half-built dataset from the stopped run.
    container.blob_client.upload_bytes(b"labels", container.settings.blob.dataset_container,
                                       blob_keys.dataset_key("1001", "labels/0.txt"))

    repaired = asyncio.run(container.services["tracking"].repair_jobs())

    assert repaired == 1
    job = entities.job_from_entity(container.job_repo.get("1001"))
    assert job.status == TrackingJobStatus.CANCELLED
    blobs = container.blob_client.list_blobs(
        container.settings.blob.dataset_container, blob_keys.dataset_prefix("1001"))
    assert blobs == []
    ended = _ended(bus, "1001", "tracking")
    assert len(ended) == 1 and ended[0]["event"] == "tracking.cancelled"
    assert ended[0]["data"]["status"] == "CANCELLED"


def test_a_job_with_a_still_active_run_is_left_alone(env):
    container, bus = env
    _seed_job(container, _job("1001", TrackingJobStatus.TRACKING))
    _seed_run(container, JobKind.TRACKING_RUN, "1001", "01HZZZZZZZZZZZZZZZZZZZZZ01",
              RunState.RUNNING, finished=False, stage="tracking", progress=40.0)

    repaired = asyncio.run(container.services["tracking"].repair_jobs())

    assert repaired == 0
    job = entities.job_from_entity(container.job_repo.get("1001"))
    assert job.status == TrackingJobStatus.TRACKING
    assert bus.events == []


def test_a_second_pass_changes_nothing(env):
    container, bus = env
    _seed_job(container, _job("1001", TrackingJobStatus.TRACKING))
    _seed_run(container, JobKind.TRACKING_RUN, "1001", "01HZZZZZZZZZZZZZZZZZZZZZ01", RunState.COMPLETED)

    assert asyncio.run(container.services["tracking"].repair_jobs()) == 1
    bus.events.clear()

    assert asyncio.run(container.services["tracking"].repair_jobs()) == 0
    assert _ended(bus, "1001", "tracking") == []
    job = entities.job_from_entity(container.job_repo.get("1001"))
    assert job.status == TrackingJobStatus.COMPLETED


def test_a_job_with_no_tracking_run_at_all_is_failed(env):
    container, bus = env
    _seed_job(container, _job("1001", TrackingJobStatus.TRACKING))

    repaired = asyncio.run(container.services["tracking"].repair_jobs())

    assert repaired == 1
    job = entities.job_from_entity(container.job_repo.get("1001"))
    assert job.status == TrackingJobStatus.FAILED
    assert len(_ended(bus, "1001", "tracking")) == 1


def test_a_terminal_run_row_is_repaired_no_matter_how_long_ago_it_ended(env):
    """A terminal row is the truth even when it ended long ago: the job must
    end in the status the run ended in, never a blanket FAILED."""
    container, _bus = env
    _seed_job(container, _job("1001", TrackingJobStatus.TRACKING))
    rec = _seed_run(container, JobKind.TRACKING_RUN, "1001", "01HZZZZZZZZZZZZZZZZZZZZZ01",
                    RunState.COMPLETED, finished=False)
    rec.finished_at = utcnow() - timedelta(hours=2)
    container.run_repo.update_if_match(rec.to_entity(), rec.etag)

    repaired = asyncio.run(container.services["tracking"].repair_jobs())

    assert repaired == 1
    job = entities.job_from_entity(container.job_repo.get("1001"))
    assert job.status == TrackingJobStatus.COMPLETED


def test_a_job_with_no_run_row_is_failed_once_the_margin_has_passed(env):
    """No tracking run row at all: nothing is running and nothing finished.
    A job whose own stamp is still young (the run was just started and the
    row is about to appear) is left alone; an older job is failed."""
    container, _bus = env
    _seed_job(container, _job("1001", TrackingJobStatus.TRACKING))
    stamp = datetime.fromisoformat("2026-11-14T00:00:00+00:00")

    # Young job (stamp 2 minutes before "now"): within the margin, untouched.
    assert asyncio.run(container.services["tracking"].repair_jobs(now=stamp + timedelta(minutes=2))) == 0
    assert entities.job_from_entity(container.job_repo.get("1001")).status == TrackingJobStatus.TRACKING

    # Old job (stamp 2 h before "now"): the margin has passed, the job fails.
    assert asyncio.run(container.services["tracking"].repair_jobs(now=stamp + timedelta(hours=2))) == 1
    assert entities.job_from_entity(container.job_repo.get("1001")).status == TrackingJobStatus.FAILED
    assert len(_ended(_bus, "1001", "tracking")) == 1


def test_a_stuck_training_row_is_repaired_from_its_terminal_record(env):
    container, bus = env
    _seed_job(container, _job("1001", TrackingJobStatus.COMPLETED))
    run_id = "train-abc123"
    _seed_run(container, JobKind.TRAINING_RUN, "1001", run_id, RunState.COMPLETED,
              result={"modelPath": "models/best.pt", "metrics_final": {"map50": 0.9}})
    # The training row never heard about it: still TRAINING.
    container.training_repo.upsert_run(entities.training_run_to_entity(run_id, {
        "status": "TRAINING", "percent": 60.0, "annotationJobId": "1001",
        "modelId": "yolo26n", "startedAt": "2026-11-14T00:00:00+00:00",
    }))

    repaired = asyncio.run(container.services["tracking"].repair_jobs())

    assert repaired == 1
    row = entities.training_run_from_entity(container.training_repo.get_run(run_id))
    assert row["status"] == "COMPLETED"
    assert row["modelPath"] == "models/best.pt"
    assert row["finishedAt"]
    ended = _ended(bus, "1001", "training")
    assert len(ended) == 1 and ended[0]["event"] == "training.completed"
    assert ended[0]["data"]["status"] == "COMPLETED"


def test_a_stuck_cancelling_training_row_becomes_cancelled(env):
    container, bus = env
    _seed_job(container, _job("1001", TrackingJobStatus.COMPLETED))
    run_id = "train-def456"
    _seed_run(container, JobKind.TRAINING_RUN, "1001", run_id, RunState.CANCELLED)
    container.training_repo.upsert_run(entities.training_run_to_entity(run_id, {
        "status": "CANCELLING", "percent": 30.0, "annotationJobId": "1001",
        "modelId": "yolo26n", "startedAt": "2026-11-14T00:00:00+00:00",
    }))

    repaired = asyncio.run(container.services["tracking"].repair_jobs())

    assert repaired == 1
    row = entities.training_run_from_entity(container.training_repo.get_run(run_id))
    assert row["status"] == "CANCELLED"
    ended = _ended(bus, "1001", "training")
    assert len(ended) == 1 and ended[0]["event"] == "training.cancelled"


def test_a_training_row_whose_record_is_still_active_is_left_alone(env):
    container, _bus = env
    _seed_job(container, _job("1001", TrackingJobStatus.COMPLETED))
    run_id = "train-ghi789"
    _seed_run(container, JobKind.TRAINING_RUN, "1001", run_id, RunState.RUNNING, finished=False)
    container.training_repo.upsert_run(entities.training_run_to_entity(run_id, {
        "status": "TRAINING", "percent": 30.0, "annotationJobId": "1001",
        "modelId": "yolo26n", "startedAt": "2026-11-14T00:00:00+00:00",
    }))

    repaired = asyncio.run(container.services["tracking"].repair_jobs())

    assert repaired == 0
    row = entities.training_run_from_entity(container.training_repo.get_run(run_id))
    assert row["status"] == "TRAINING"


def test_a_completed_tracking_run_repair_does_not_start_the_auto_quality_check(env):
    container, bus = env
    _seed_job(container, _job("1001", TrackingJobStatus.TRACKING))
    _seed_run(container, JobKind.TRACKING_RUN, "1001", "01HZZZZZZZZZZZZZZZZZZZZZ01", RunState.COMPLETED)
    # No dataset: the auto check would raise LookupError if it were started.

    repaired = asyncio.run(container.services["tracking"].repair_jobs())

    assert repaired == 1
    job = entities.job_from_entity(container.job_repo.get("1001"))
    assert job.status == TrackingJobStatus.COMPLETED
    # Nothing of the quality scope was published: the check was not started.
    assert [e for e in bus.events if e.get("scope") == "quality"] == []


def test_one_ended_event_per_run_across_the_whole_pass(env):
    """Each finished run of the job publishes exactly one ended event; the
    pass over the same job twice publishes none on the second pass."""
    container, bus = env
    _seed_job(container, _job("1001", TrackingJobStatus.TRACKING))
    _seed_run(container, JobKind.TRACKING_RUN, "1001", "01HZZZZZZZZZZZZZZZZZZZZZ01", RunState.COMPLETED)
    run_id = "train-jkl012"
    _seed_run(container, JobKind.TRAINING_RUN, "1001", run_id, RunState.FAILED, error="boom")
    container.training_repo.upsert_run(entities.training_run_to_entity(run_id, {
        "status": "TRAINING", "percent": 10.0, "annotationJobId": "1001",
        "modelId": "yolo26n", "startedAt": "2026-11-14T00:00:00+00:00",
    }))

    repaired = asyncio.run(container.services["tracking"].repair_jobs())

    assert repaired == 2
    tracking_ends = _ended(bus, "1001", "tracking")
    training_ends = _ended(bus, "1001", "training")
    assert len(tracking_ends) == 1 and tracking_ends[0]["event"] == "tracking.completed"
    assert len(training_ends) == 1 and training_ends[0]["event"] == "training.failed"
    # And the pass is quiet on the second run.
    bus.events.clear()
    assert asyncio.run(container.services["tracking"].repair_jobs()) == 0
    assert bus.events == []


def test_a_restart_does_not_fail_a_job_whose_run_is_still_active():
    """The API restarting must not touch a run a worker still owns: no blanket "interrupted" sweep at start-up (main.py)."""
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / "main.py").read_text(encoding="utf-8")
    assert "mark_interrupted(" not in source
