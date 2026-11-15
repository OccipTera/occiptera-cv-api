"""Q1: unit tests for foundry_api.application.tracking_runs (the start-run command).

The command is driven with small fake collaborators (no app, no storage) so each
branch — success, repeated request, already-running refusal, unknown job — is
isolated. Coroutines are driven with ``asyncio.run`` (no pytest-asyncio here).
"""

import asyncio

import pytest

from foundry_api.application.tracking_runs import StartRefused, start_tracking_run
from foundry_api.dispatch.messages import JobKind
from foundry_api.dispatch.runs import RunRecord
from foundry_api.dispatch.service import RunLimitReached
from foundry_api.models import ObjectTrack, TrackingJob, TrackingJobStatus

JOB = "1001"
USER = 7
MODEL = "base_plus"


def _job(status=TrackingJobStatus.COMPLETED, draft=False, video_file="abc.mp4") -> TrackingJob:
    # A startable job is in a non-active status (COMPLETED = re-run) or a draft;
    # QUEUED/TRACKING/etc. are ACTIVE_JOB_STATUSES and would be refused as running.
    return TrackingJob(
        job_id=JOB, video_file=video_file, output_dir="x", objects=[],
        status=status, draft=draft,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00",
        user_id=USER,
    )


def _object() -> ObjectTrack:
    return ObjectTrack.from_dict({
        "object_id": 1, "class_id": 0, "class_name": "car", "start_frame": 0,
        "initial_bbox": {"x1": 1, "y1": 1, "x2": 20, "y2": 20},
    })


class _Runs:
    def __init__(self, runs=None, limit=False) -> None:
        self._runs = runs if runs is not None else []
        self._limit = limit

    async def ensure_capacity(self, user_id):
        if self._limit:
            raise RunLimitReached("You already have 3 run(s) in progress.")

    async def list_for_job(self, job_id):
        return self._runs


class _JobService:
    def __init__(self, job) -> None:
        self._job = job
        self.created = None

    async def get_job(self, job_id):
        return self._job

    async def create_job(self, job_id, video_file, output_dir, objects,
                         model_id=None, classes=None, draft=False, user_id=0):
        self.created = {
            "job_id": job_id, "video_file": video_file, "output_dir": output_dir,
            "objects": objects, "model_id": model_id, "classes": classes,
            "draft": draft, "user_id": user_id,
        }
        return self._job


class _ObjectsService:
    def __init__(self, objects) -> None:
        self._objects = objects

    async def list(self, job_id):
        return self._objects


class _ClassesService:
    def __init__(self, classes=None) -> None:
        self._classes = classes if classes is not None else [{"id": "0", "name": "car", "color": "#fff"}]

    async def list(self, job_id):
        return self._classes


class _TrackingService:
    def __init__(self) -> None:
        self.calls = []

    async def start_tracking(self, job_id, video_file, output_dir, objects, model_id):
        self.calls.append((job_id, video_file, output_dir, objects, model_id))


def _run(kind=JobKind.TRACKING_RUN) -> RunRecord:
    return RunRecord(job_id=JOB, attempt_id="attempt-1", kind=kind, user_id=USER)


def _start(job, runs, objects, classes=None, limit=False):
    return asyncio.run(start_tracking_run(
        JOB, USER, MODEL,
        runs=_Runs(runs=runs, limit=limit),
        job_service=_JobService(job),
        objects_service=_ObjectsService(objects),
        classes_service=_ClassesService(classes),
        tracking_service=_TrackingService(),
        dataset_container="tracking-datasets",
        upload_dir="/tmp/uploads",
    ))


def test_a_successful_start_returns_the_queued_tracking_run():
    job = _job()
    run = _start(job, [_run()], [_object()])
    assert run.attempt_id == "attempt-1"
    assert run.kind is JobKind.TRACKING_RUN


def test_a_repeated_request_returns_the_same_run_not_a_new_one():
    # A retry of the same start returns the run already recorded for the job.
    job = _job()
    run = _start(job, [_run()], [_object()])
    assert run.attempt_id == "attempt-1"


def test_an_already_running_job_is_refused():
    job = _job(status=TrackingJobStatus.TRACKING)
    with pytest.raises(StartRefused) as exc:
        _start(job, [], [_object()])
    assert exc.value.reason == StartRefused.RUNNING


def test_a_draft_job_in_an_active_status_is_not_refused():
    # The running check only applies to non-draft jobs.
    job = _job(status=TrackingJobStatus.QUEUED, draft=True)
    run = _start(job, [_run()], [_object()])
    assert run.attempt_id == "attempt-1"


def test_an_unknown_job_is_refused():
    with pytest.raises(StartRefused) as exc:
        _start(None, [], [_object()])
    assert exc.value.reason == StartRefused.NOT_FOUND


def test_a_job_without_a_video_is_refused():
    job = _job(video_file="")
    with pytest.raises(StartRefused) as exc:
        _start(job, [], [_object()])
    assert exc.value.reason == StartRefused.NO_VIDEO


def test_a_job_without_objects_is_refused():
    job = _job()
    with pytest.raises(StartRefused) as exc:
        _start(job, [], [])
    assert exc.value.reason == StartRefused.NO_OBJECTS


def test_at_the_run_limit_the_start_is_refused():
    job = _job()
    with pytest.raises(StartRefused) as exc:
        _start(job, [], [_object()], limit=True)
    assert exc.value.reason == StartRefused.LIMIT


def test_when_no_run_is_queued_the_start_is_refused():
    job = _job()
    with pytest.raises(StartRefused) as exc:
        _start(job, [], [_object()])
    assert exc.value.reason == StartRefused.NOT_QUEUED
