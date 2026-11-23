"""An in-process media worker for tests.

Runs the real :class:`cvf_core.worker.runner.Runner` and the real quality-check handler on
a background thread against the test's in-memory queue, talking to the run service
directly instead of over HTTP. Tests that start a quality check get a finished
run without a separate worker process.
"""

from __future__ import annotations

import asyncio
import threading

from cvf_core.queue.messages import JobKind
from foundry_api.dispatch.service import RunConflict, RunNotFound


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


class InlineWorker:
    def __init__(self, container, fake_blob, monkeypatch) -> None:
        from cvf_core.worker import job_io as legacy
        from cvf_core.worker.runner import Runner, RunnerConfig
        from media_worker.handlers.quality import run_quality

        monkeypatch.setattr(legacy, "_blob_client", lambda: fake_blob)
        config = RunnerConfig(heartbeat_seconds=1, poll_min_seconds=0.05, poll_max_seconds=0.05)
        self._runner = Runner(
            container.job_queue, DirectWorkerApi(container.services["runs"]),
            {JobKind.QUALITY_RUN: run_quality}, ["jobs-media"], config,
        )
        self._thread = threading.Thread(target=self._runner.run_forever, daemon=True, name="inline-worker")

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._runner.stop()
        self._thread.join(5)
