"""The live progress the tracking service publishes: no repeats, and never a percent lower than the last one."""

import asyncio
from types import SimpleNamespace

from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from cvf_core.domain.state_machine import RunState
from cvf_core.queue.messages import JobKind
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.services.tracking_service import TrackingService


class _Events:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def publish(self, user_id, event):
        self.sent.append(event)
        return "1-0"


def _service():
    job = TrackingJob(
        job_id="7", video_file="v.mp4", output_dir="blob://d/7/", objects=[], status=TrackingJobStatus.TRACKING,
        created_at="2026-12-01T00:00:00+00:00", updated_at="2026-12-01T00:00:00+00:00", user_id=1,
    )
    events = _Events()

    async def persist(_job):
        return None

    service = object.__new__(TrackingService)
    service.job = job
    service._jobs = SimpleNamespace(get_live=lambda _id: job, persist=persist)
    service._c = SimpleNamespace(events=events)
    service._last_progress_persist = {}
    service._last_progress_event = {}
    return service, events


def _run(progress, frame, attempt="a1", state=RunState.RUNNING):
    return RunRecord(job_id="7", attempt_id=attempt, kind=JobKind.TRACKING_RUN, user_id=1, state=state,
                     stage="tracking", progress=progress, current_frame=frame, total_frames=492)


def test_the_same_heartbeat_is_published_once():
    service, events = _service()
    for _ in range(5):
        asyncio.run(service._on_run_progress(_run(34.0, 170)))
    assert len(events.sent) == 1


def test_a_lower_percent_is_not_published_after_a_higher_one():
    service, events = _service()
    for progress, frame in ((50.0, 250), (20.0, 100), (60.0, 300)):
        asyncio.run(service._on_run_progress(_run(progress, frame)))
    percents = [e["data"]["percent"] for e in events.sent]
    assert percents == sorted(percents) and len(percents) == 2


def test_a_new_attempt_starts_again_from_its_own_percent():
    service, events = _service()
    asyncio.run(service._on_run_progress(_run(50.0, 250, attempt="a1")))
    asyncio.run(service._on_run_progress(_run(5.0, 20, attempt="a2")))
    assert len(events.sent) == 2


def test_the_job_row_does_not_go_backwards_either():
    service, _ = _service()
    asyncio.run(service._on_run_progress(_run(50.0, 250)))
    asyncio.run(service._on_run_progress(_run(20.0, 100)))
    assert service.job.current_frame == 250
