"""Q1: unit tests for occiplab_api.application.tracking_runs (the start-run command).

The command is driven with small fake collaborators (no app, no storage) so each
branch — success, repeated request, already-running refusal, unknown job — is
isolated. Coroutines are driven with ``asyncio.run`` (no pytest-asyncio here).
"""

import asyncio

import pytest

from cvf_core.domain.models import ObjectTrack, TrackingJob, TrackingJobStatus
from cvf_core.queue.messages import JobKind
from occiplab_api.application.tracking_runs import StartRefused, start_tracking_run
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.dispatch.service import RunLimitReached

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

    async def start_tracking(self, job_id, video_file, output_dir, objects, model_id, object_ids=None):
        self.calls.append((job_id, video_file, output_dir, objects, model_id, object_ids))


def _run(kind=JobKind.TRACKING_RUN) -> RunRecord:
    return RunRecord(job_id=JOB, attempt_id="attempt-1", kind=kind, user_id=USER)


def _start(job, runs, objects, classes=None, limit=False, scope="changed", tracking=None, **extra):
    return asyncio.run(start_tracking_run(
        JOB, USER, MODEL,
        runs=_Runs(runs=runs, limit=limit),
        job_service=_JobService(job),
        objects_service=_ObjectsService(objects),
        classes_service=_ClassesService(classes),
        tracking_service=tracking or _TrackingService(),
        dataset_container="tracking-datasets",
        upload_dir="/tmp/uploads",
        scope=scope,
        **extra,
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


def _tracked_object(object_id=1, state="tracked"):
    obj = _object()
    obj.object_id, obj.track_state = object_id, state
    return obj


def test_the_changed_scope_tracks_only_the_new_and_stale_objects():
    tracking = _TrackingService()
    objects = [_tracked_object(1), _tracked_object(2, "new"), _tracked_object(3, "stale")]
    _start(_job(), [_run()], objects, tracking=tracking)
    assert tracking.calls[0][-1] == [2, 3]


def test_the_all_scope_tracks_every_object():
    tracking = _TrackingService()
    objects = [_tracked_object(1), _tracked_object(2, "new")]
    _start(_job(), [_run()], objects, scope="all", tracking=tracking)
    assert tracking.calls[0][-1] == [1, 2]


def test_nothing_to_track_is_refused_with_its_own_reason():
    with pytest.raises(StartRefused) as exc:
        _start(_job(), [_run()], [_tracked_object(1), _tracked_object(2)])
    assert exc.value.reason == StartRefused.NOTHING_TO_TRACK


def test_a_stale_objects_corrections_are_dropped_and_others_are_not(monkeypatch):
    dropped = []
    from occiplab_api import corrections

    monkeypatch.setattr(corrections, "apply_drop", lambda blob, container, job_id, ids, frm=None, **kw: dropped.append((list(ids), frm)) or 3)
    objects = [_tracked_object(1), _tracked_object(2, "stale"), _tracked_object(3, "new")]
    _start(_job(), [_run()], objects, blob_client=object())
    assert dropped == [([2], None)]
    dropped.clear()
    _start(_job(), [_run()], objects, scope="all", blob_client=object())
    assert dropped == [([1, 2, 3], None)]
