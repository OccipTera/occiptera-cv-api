"""The API forwards its own log events to the common pipeline (NATS).
Worker-originated lines are skipped (the worker poller already publishes
them — the API's poll loop no longer re-forwards them, plan Phase 6). These
tests exercise the mapping + forward logic with a fake publisher — no NATS,
no app, no event loop."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[2]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from foundry_api.services import training_service as ts  # noqa: E402
from foundry_api.services import tracking_service as trs  # noqa: E402


# -- catalogue event-name mapping (pure) ------------------------------------

@pytest.mark.parametrize(
    "level,message,extra,want",
    [
        ("info", "Using video file: a.mp4", {}, "job.started"),
        ("info", "Queued tracking worker with model 'base_plus'", {}, "job.started"),
        ("success", "Tracking completed successfully.", {}, "job.completed"),
        ("error", "Tracking failed: boom", {}, "job.failed"),
        ("warning", "Tracking job was manually stopped.", {}, "job.stopped"),
        ("info", "x", {"quality_check_started": True}, "quality.started"),
        ("info", "x", {"quality": {"status": "completed"}}, "quality.completed"),
        ("warn", "Quality check complete: 3 of 10 frame(s) need attention.", {}, "quality.completed"),
        ("error", "Quality check failed: boom", {}, "quality.failed"),
    ],
)
def test_tracking_event_name_mapping(level, message, extra, want):
    assert trs._nats_event_name(level, message, extra) == want


@pytest.mark.parametrize(
    "level,message,want",
    [
        ("error", "Training failed: boom", "training.failed"),
        ("warning", "Stop requested; terminating the training worker.", "training.failed"),
        ("success", "Worker finished successfully", "training.completed"),
        ("info", "Preparing local dataset for job 1001…", "training.started"),
        ("info", "Creating the train/validation split…", "training.started"),
        ("info", "Epoch 3/10 completed", "training.progress"),
    ],
)
def test_training_event_name_mapping(level, message, want):
    assert ts._training_nats_event_name(level, message, {}) == want


# -- tracking forward: API-originated enqueues, worker-originated skipped ----

class _FakePublisher:
    def __init__(self) -> None:
        self.enqueued: list = []

    def enqueue(self, event) -> bool:
        self.enqueued.append(event)
        return True


def test_forward_enqueues_api_event(monkeypatch):
    fake = _FakePublisher()
    monkeypatch.setattr(trs, "get_publisher", lambda: fake)
    trs._forward_to_nats(
        "1001", "info", "Using video file: a.mp4", "tracking-api",
        tenant_id="1001", extra={},
    )
    assert len(fake.enqueued) == 1
    ev = fake.enqueued[0]
    assert ev.event == "job.started"
    assert ev.job_id == "1001"
    assert ev.tenant_id == "1001"
    assert ev.service == "tracking-api"


def test_forward_skips_worker_originated(monkeypatch):
    fake = _FakePublisher()
    monkeypatch.setattr(trs, "get_publisher", lambda: fake)
    trs._forward_to_nats(
        "1001", "info", "Frame 5: done", "tracking-worker",
        tenant_id="1001", extra={},
    )
    assert fake.enqueued == []


def test_forward_noop_when_no_publisher(monkeypatch):
    monkeypatch.setattr(trs, "get_publisher", lambda: None)
    # Must not raise even with no publisher running.
    trs._forward_to_nats(
        "1001", "info", "Using video file: a.mp4", "tracking-api",
        tenant_id="1001", extra={},
    )


def test_forward_never_raises_on_bad_event(monkeypatch):
    # A publisher that raises must not propagate (logging must not take the
    # API down).
    class _Boom:
        def enqueue(self, event) -> bool:
            raise RuntimeError("boom")

    monkeypatch.setattr(trs, "get_publisher", lambda: _Boom())
    trs._forward_to_nats(
        "1001", "info", "Using video file: a.mp4", "tracking-api",
        tenant_id="1001", extra={},
    )


# -- training forward (async): resolves tenant, enqueues, skips worker -------

class _FakeJob:
    def __init__(self, user_id: int) -> None:
        self.user_id = user_id


class _FakeJobService:
    def __init__(self, user_id: int) -> None:
        self._job = _FakeJob(user_id)

    async def get_job(self, job_id: str):
        return self._job


def _make_training_service(user_id: int):
    """A bare TrainingService with just the attributes the forward touches."""
    svc = ts.TrainingService.__new__(ts.TrainingService)
    svc._runs = {"train-1": {"annotationJobId": "1001"}}
    svc._run_tenant = {}
    svc._jobs = _FakeJobService(user_id)
    return svc


def test_training_forward_resolves_tenant_and_enqueues(monkeypatch):
    import asyncio

    fake = _FakePublisher()
    monkeypatch.setattr(ts, "get_publisher", lambda: fake)
    svc = _make_training_service(1001)

    async def scenario():
        await svc._forward_training_to_nats(
            "train-1", "info", "Preparing local dataset for job 1001…",
            "tracking-api", {},
        )

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(asyncio.wait_for(scenario(), timeout=5.0))
    finally:
        loop.close()

    assert len(fake.enqueued) == 1
    ev = fake.enqueued[0]
    assert ev.event == "training.started"
    assert ev.job_id == "train-1"
    assert ev.tenant_id == "1001"
    # Tenant is cached after the first resolution.
    assert svc._run_tenant.get("train-1") == "1001"


def test_training_forward_skips_worker_originated(monkeypatch):
    import asyncio

    fake = _FakePublisher()
    monkeypatch.setattr(ts, "get_publisher", lambda: fake)
    svc = _make_training_service(1001)

    async def scenario():
        await svc._forward_training_to_nats(
            "train-1", "info", "Epoch 3/10 completed", "training-worker", {},
        )

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(asyncio.wait_for(scenario(), timeout=5.0))
    finally:
        loop.close()

    assert fake.enqueued == []

