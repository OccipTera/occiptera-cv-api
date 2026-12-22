"""An in-process stand-in for the media worker, for API tests.

Runs the real :class:`cvf_core.worker.runner.Runner` on a background thread against the test's in-memory
queue, talking to the run service directly instead of over HTTP. Its quality handler follows the contract the
real media worker keeps (stage the dataset, run the shared checks, leave the result next to the dataset and
return its key), so API tests get a finished quality run without importing a worker service.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import threading
import uuid
from pathlib import Path

from cvf_core.blob import StagingArea, keys
from cvf_core.domain.quality_check import perform_quality_check
from cvf_core.queue.job_queue import InMemoryJobQueue, ReceivedMessage
from cvf_core.queue.messages import JobKind, JobMessage
from occiplab_api.dispatch.service import RunConflict, RunNotFound


class KindFilterQueue(InMemoryJobQueue):
    """The in-memory queue, plus a receive that can be limited to some kinds of job.

    ``jobs-media`` carries probe, quality and export runs. The inline worker handles only quality runs, so it must
    leave the others alone: a test drives those runs itself, and a worker that claimed one first would race it.
    """

    __test__ = False  # not a test class, whatever pytest makes of the name

    def receive(self, queue, visibility_timeout, kinds=None):
        if kinds is None:
            return super().receive(queue, visibility_timeout)
        now = self._clock()
        for stored in self._queues[queue]:
            if stored.visible_at <= now and JobMessage.from_wire(stored.wire).kind in kinds:
                stored.visible_at = now + visibility_timeout
                stored.dequeue_count += 1
                stored.pop_receipt = uuid.uuid4().hex
                return ReceivedMessage(
                    message=JobMessage.from_wire(stored.wire), message_id=stored.message_id,
                    pop_receipt=stored.pop_receipt, dequeue_count=stored.dequeue_count, queue=queue,
                )
        return None


class _OnlyKinds:
    """What the worker's runner sees of the queue: only messages of the kinds it handles."""

    def __init__(self, queue: KindFilterQueue, kinds) -> None:
        self._queue = queue
        self._kinds = frozenset(kinds)

    def receive(self, queue, visibility_timeout):
        return self._queue.receive(queue, visibility_timeout, self._kinds)

    def __getattr__(self, name):
        return getattr(self._queue, name)


class DirectWorkerApi:
    def __init__(self, service) -> None:
        self._service = service

    @staticmethod
    def _call(coro):
        from cvf_core.worker.runner import ApiConflict

        try:
            return asyncio.run(coro)
        except RunNotFound as exc:
            raise LookupError(str(exc)) from exc
        except RunConflict as exc:
            raise ApiConflict(str(exc)) from exc

    def claim(self, job_id, attempt_id, worker_id, dequeue_count):
        run = self._call(self._service.claim(job_id, attempt_id, worker_id, dequeue_count))
        return {"request": self._call(self._service.read_request(run))}

    def heartbeat(self, job_id, attempt_id, worker_id, **progress):
        run = self._call(self._service.heartbeat(
            job_id, attempt_id, worker_id,
            stage=progress.get("stage") or "", progress=progress.get("progress"),
            current_frame=progress.get("current_frame"), total_frames=progress.get("total_frames"),
            details=progress.get("details"),
        ))
        return {"cancelRequested": run.cancel_requested_at is not None}

    def complete(self, job_id, attempt_id, worker_id, result):
        return self._call(self._service.complete(job_id, attempt_id, worker_id, result)) and {}

    def fail(self, job_id, attempt_id, worker_id, *, safe_message, retryable, cancelled=False):
        self._call(self._service.fail(
            job_id, attempt_id, worker_id, safe_message=safe_message, retryable=retryable, cancelled=cancelled,
        ))
        return {}

    def events(self, job_id, attempt_id, worker_id, events):
        return {}


def _quality_handler(fake_blob, settings):
    from cvf_core.worker.runner import NonRetryable

    def run_quality(ctx) -> dict:
        request = dict(ctx.request)
        job_id = str(request["job_id"])
        container = request.get("dataset_container") or settings.blob.dataset_container
        with tempfile.TemporaryDirectory(prefix=f"qc-{job_id}-") as scratch:
            dataset_dir = Path(scratch) / "dataset"
            dataset_dir.mkdir()
            staged = StagingArea(fake_blob, settings).stage_prefix(container, keys.dataset_prefix(job_id), dataset_dir)
            if staged == 0:
                raise NonRetryable("No annotated dataset found. Run tracking first.")
            result = perform_quality_check(dataset_dir, request.get("objects") or [], lambda done, total: None)
            key = keys.dataset_key(job_id, f"review/.quality-result-{ctx.attempt_id}.json")
            fake_blob.upload_bytes(json.dumps(result).encode("utf-8"), container, key, "application/json")
            return {"resultKey": key, "total": result.get("total", 0), "good": result.get("good", 0),
                    "bad": result.get("bad", 0)}

    return run_quality


class InlineWorker:
    def __init__(self, container, fake_blob, monkeypatch) -> None:
        from cvf_core.worker.runner import Runner, RunnerConfig

        config = RunnerConfig(heartbeat_seconds=1, poll_min_seconds=0.05, poll_max_seconds=0.05)
        handlers = {JobKind.QUALITY_RUN: _quality_handler(fake_blob, container.settings)}
        self._runner = Runner(
            _OnlyKinds(container.job_queue, handlers), DirectWorkerApi(container.services["runs"]),
            handlers, ["jobs-media"], config,
        )
        self._thread = threading.Thread(target=self._runner.run_forever, daemon=True, name="inline-worker")

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._runner.stop()
        self._thread.join(5)
