"""One percent scale per training attempt: the API's own heartbeat progress
event must carry the overall percent, like the worker's events, so the
publisher's rising-percent guard never drops a worker event (and its time left)."""

import asyncio
from types import SimpleNamespace

from cvf_core.domain.state_machine import RunState
from occiplab_api.progress import overall_percent
from occiplab_api.realtime.publisher import EventPublisher
from occiplab_api.realtime.streams import InMemoryStreams
from occiplab_api.services.training_service import TrainingService

ATTEMPT = "train-x"
JOB = "j1"


def _service(publisher):
    service = object.__new__(TrainingService)
    service._c = SimpleNamespace(events=publisher)
    service._run_tenant = {ATTEMPT: "1"}
    service._runs = {ATTEMPT: {"annotationJobId": JOB}}
    return service


def _worker_event(local, eta):
    return {
        "jobId": JOB, "attemptId": ATTEMPT, "scope": "training", "type": "progress",
        "event": "training.progress", "message": "",
        "data": {"percent": overall_percent(RunState.RUNNING, "training", float(local)),
                 "stage": "training", "etaSeconds": eta, "elapsedSeconds": 10},
    }


def test_heartbeat_progress_event_carries_the_overall_percent():
    async def go():
        publisher = EventPublisher(InMemoryStreams())
        service = _service(publisher)
        await service._publish_realtime(ATTEMPT, service._runs[ATTEMPT], "", "info", False, True, 80.0, "TRAINING")
        snapshot = (await publisher.progress_snapshots([JOB]))[JOB]
        assert float(snapshot["percent"]) == overall_percent(RunState.RUNNING, "training", 80.0) == 73.0

    asyncio.run(go())


def test_worker_eta_keeps_updating_while_heartbeats_rise():
    async def go():
        publisher = EventPublisher(InMemoryStreams())
        service = _service(publisher)
        run = service._runs[ATTEMPT]
        for local, eta in ((40, 120), (60, 90), (80, 40)):
            await publisher.publish(1, _worker_event(local, eta))
            await service._publish_realtime(ATTEMPT, run, "", "info", False, True, float(local), "TRAINING")
            snapshot = (await publisher.progress_snapshots([JOB]))[JOB]
            assert snapshot["etaSeconds"] == str(eta)
            assert float(snapshot["percent"]) == overall_percent(RunState.RUNNING, "training", float(local))
        assert float(snapshot["percent"]) == 73.0

    asyncio.run(go())


def test_heartbeat_uses_the_runs_own_stage_for_the_overall_percent():
    async def go():
        publisher = EventPublisher(InMemoryStreams())
        service = _service(publisher)
        stage = "downloading"
        await service._publish_realtime(
            ATTEMPT, service._runs[ATTEMPT], "", "info", False, True, 50.0, "PREPARING", {"stage": stage})
        snapshot = (await publisher.progress_snapshots([JOB]))[JOB]
        assert float(snapshot["percent"]) == overall_percent(RunState.RUNNING, stage, 50.0)

    asyncio.run(go())
