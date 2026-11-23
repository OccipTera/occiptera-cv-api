"""RunService: the application layer of durable dispatch (plan 03 §4.4, §4.6).

Every state change is ``load -> state_machine.apply -> conditional write``. A
lost ETag race re-reads and retries a few times, so concurrent heartbeats,
cancels and reconciler passes cannot both win a transition.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any

from foundry_api.config.tunables import get_tunables
from foundry_api.dispatch.job_queue import JobQueue
from foundry_api.dispatch.messages import (
    QUEUE_FOR_KIND,
    JobKind,
    JobMessage,
    new_attempt_id,
    poison_queue_for,
    request_blob_key,
)
from foundry_api.dispatch.reconciler import Action, ActionKind, RunSnapshot, plan
from foundry_api.dispatch.runs import RunRecord, utcnow
from foundry_api.dispatch.state_machine import (
    ACTIVE,
    TERMINAL,
    Event,
    InvalidTransition,
    RunState,
    apply,
)

logger = logging.getLogger(__name__)

_WRITE_RETRIES = 4
# Table cell limit headroom for the run result / heartbeat details document.
MAX_DETAILS_BYTES = 24_000


class RunNotFound(LookupError):
    pass


# Runs that use GPU time and count against a user's limit (the media check
# that follows an upload does not).
USER_LIMITED_KINDS = (JobKind.TRACKING_RUN, JobKind.REANCHOR_RUN, JobKind.TRAINING_RUN)
USER_LIMITED_VALUES = frozenset(k.value for k in USER_LIMITED_KINDS)


class RunConflict(Exception):
    """The requested change conflicts with the run's current state (HTTP 409)."""


class RunLimitReached(RunConflict):
    """The user already has as many active runs as they are allowed."""


class LeaseLost(RunConflict):
    """The caller no longer owns the run's lease."""


class RunService:
    def __init__(self, run_repo, queue: JobQueue, blob_client, container: str) -> None:
        self._repo = run_repo
        self._queue = queue
        self._blob = blob_client
        self._container = container
        # kind -> listener with optional async hooks: on_progress(run),
        # on_completed(run), on_failed(run), on_cancelled(run). Lets the owning
        # service (e.g. tracking) react to run lifecycle without the worker
        # API knowing about it.
        self._listeners: dict[JobKind, Any] = {}
        # Called with the run record for every run that ends, whatever its kind (the notification service).
        self._observers: list[Any] = []

    def add_listener(self, kind: JobKind, listener: Any) -> None:
        self._listeners[kind] = listener

    def add_observer(self, observer: Any) -> None:
        self._observers.append(observer)

    async def _notify(self, hook: str, run: RunRecord) -> None:
        listener = self._listeners.get(run.kind)
        callback = getattr(listener, hook, None) if listener is not None else None
        if callback is None:
            return
        try:
            await callback(run)
        except Exception:  # noqa: BLE001 - a listener bug must not break dispatch
            logger.exception("Run listener %s failed for %s/%s", hook, run.job_id, run.attempt_id)

    async def _notify_terminal(self, run: RunRecord) -> None:
        if run.state is RunState.COMPLETED:
            await self._notify("on_completed", run)
        elif run.state is RunState.FAILED:
            await self._notify("on_failed", run)
        elif run.state is RunState.CANCELLED:
            await self._notify("on_cancelled", run)
        for observer in self._observers:
            try:
                await observer(run)
            except Exception:  # noqa: BLE001 - an observer bug must not break dispatch
                logger.exception("Run observer failed for %s/%s", run.job_id, run.attempt_id)

    # -- queries ------------------------------------------------------------

    async def get(self, job_id: str, attempt_id: str) -> RunRecord:
        row = await asyncio.to_thread(self._repo.get, job_id, attempt_id)
        if row is None:
            raise RunNotFound(f"{job_id}/{attempt_id}")
        return RunRecord.from_entity(row)

    async def list_for_job(self, job_id: str) -> list[RunRecord]:
        rows = await asyncio.to_thread(self._repo.list_for_job, job_id)
        return sorted((RunRecord.from_entity(r) for r in rows), key=lambda r: r.attempt_id)

    async def list_active_runs(self, user_id: int | None = None) -> list[RunRecord]:
        """Runs that are waiting or working right now (every job; the active set is small), newest last.

        With ``user_id`` only that user's runs. This is what "what is running in the background" shows.
        """
        rows = await asyncio.to_thread(self._repo.list_active)
        runs = [RunRecord.from_entity(r) for r in rows]
        if user_id is not None:
            runs = [r for r in runs if r.user_id == user_id]
        return sorted(runs, key=lambda r: r.attempt_id)

    async def read_request(self, run: RunRecord) -> dict[str, Any]:
        data = await asyncio.to_thread(self._blob.download_bytes, self._container, run.request_ref)
        return json.loads(data)

    async def queue_position(self, run: RunRecord) -> int | None:
        """1-based place in line among queued runs of the same kind (1 = next),
        or None when the run is not waiting."""
        if run.state is not RunState.QUEUED:
            return None
        rows = await asyncio.to_thread(self._repo.list_active)
        ahead = 0
        for row in rows:
            other = RunRecord.from_entity(row)
            if other.kind is run.kind and other.state is RunState.QUEUED and other.attempt_id != run.attempt_id:
                if (other.queued_at, other.attempt_id) < (run.queued_at, run.attempt_id):
                    ahead += 1
        return ahead + 1

    async def ensure_capacity(self, user_id: int) -> None:
        """Raise RunLimitReached when the user is at their active-run limit."""
        limit = get_tunables().dispatch_max_active_runs_per_user
        if limit <= 0:
            return
        rows = await asyncio.to_thread(self._repo.list_active)
        active = sum(
            1 for r in rows
            if int(r.get("userId", 0)) == int(user_id) and r.get("kind") in USER_LIMITED_VALUES
        )
        if active >= limit:
            raise RunLimitReached(
                f"You already have {active} run(s) in progress. Wait for one to finish or cancel it."
            )

    # -- commands: API side ---------------------------------------------------

    async def start_run(
        self, job_id: str, kind: JobKind, user_id: int, request: dict[str, Any], trace_id: str = "",
        attempt_id: str | None = None,
    ) -> RunRecord:
        """Persist the request, record the QUEUED run, then enqueue the pointer.

        Ordering matters: the row exists before the message, so a worker that
        receives the message can always claim it. If the send fails the run
        stays QUEUED and the reconciler re-sends it.
        """
        if kind in USER_LIMITED_KINDS:
            await self.ensure_capacity(user_id)
        for existing in await self.list_for_job(job_id):
            if existing.kind is kind and existing.state not in TERMINAL:
                raise RunConflict(f"A {kind.value} run is already in progress for this job.")

        # Training reuses its own run id so the two records share one key.
        attempt_id = attempt_id or new_attempt_id()
        key = request_blob_key(job_id, attempt_id)
        await asyncio.to_thread(
            self._blob.upload_bytes, json.dumps(request).encode("utf-8"), self._container, key, "application/json"
        )
        now = utcnow()
        run = RunRecord(
            job_id=job_id, attempt_id=attempt_id, kind=kind, user_id=user_id,
            state=apply(RunState.DRAFT, Event.START), request_ref=key, queued_at=now,
        )
        created = await asyncio.to_thread(self._repo.create, run.to_entity())
        if not created:  # astronomically unlikely, but never overwrite
            raise RunConflict("Attempt id collision; retry.")
        await self._send(run, trace_id)
        return await self.get(job_id, attempt_id)

    async def request_cancel(self, job_id: str, attempt_id: str, *, force: bool = False) -> RunRecord:
        """Ask a run to stop.

        By default the stop is cooperative: a queued run never starts, a
        running one becomes CANCELLING and the worker confirms it at its next
        checkpoint. With ``force=True`` (the user stopped the job, which is
        already marked CANCELLED) a running run is made terminal CANCELLED
        immediately, so the run table agrees with the job within seconds even
        when the worker is gone and will never ack.
        """
        def change(run: RunRecord) -> RunRecord:
            if force and run.state in (RunState.STARTING, RunState.RUNNING, RunState.FINALIZING, RunState.CANCELLING):
                run.state = RunState.CANCELLED
                run.finished_at = utcnow()
                run.lease_owner = None
                run.lease_expires_at = None
                return run
            target = apply(run.state, Event.CANCEL)
            run.state = target
            if target is RunState.CANCELLING:
                run.cancel_requested_at = run.cancel_requested_at or utcnow()
            elif target in TERMINAL:
                run.finished_at = utcnow()
            return run

        updated = await self._mutate(job_id, attempt_id, change)
        if updated.state is RunState.CANCELLED:
            await self._notify_terminal(updated)
        return updated

    # -- commands: worker side --------------------------------------------------

    async def claim(self, job_id: str, attempt_id: str, worker_id: str, dequeue_count: int) -> RunRecord:
        lease = timedelta(seconds=get_tunables().dispatch_lease_seconds)

        def change(run: RunRecord) -> RunRecord:
            run.state = apply(run.state, Event.CLAIM)
            now = utcnow()
            run.lease_owner = worker_id
            run.lease_expires_at = now + lease
            run.started_at = run.started_at or now
            run.dequeue_count = max(run.dequeue_count, dequeue_count)
            run.error = None
            return run

        return await self._mutate(job_id, attempt_id, change)

    async def heartbeat(
        self, job_id: str, attempt_id: str, worker_id: str, *, stage: str = "", progress: float | None = None,
        current_frame: int | None = None, total_frames: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> RunRecord:
        lease = timedelta(seconds=get_tunables().dispatch_lease_seconds)

        def change(run: RunRecord) -> RunRecord:
            _require_lease(run, worker_id)
            run.state = apply(run.state, Event.HEARTBEAT)
            if details:
                # Small, handler-defined live data (e.g. training epoch metrics).
                merged = {**run.result, **details}
                if len(json.dumps(merged)) <= MAX_DETAILS_BYTES:
                    run.result = merged
            run.lease_expires_at = utcnow() + lease
            if stage:
                run.stage = stage
            if progress is not None:
                run.progress = max(0.0, min(100.0, float(progress)))
            if current_frame is not None:
                run.current_frame = current_frame
            if total_frames is not None:
                run.total_frames = total_frames
            return run

        updated = await self._mutate(job_id, attempt_id, change)
        await self._notify("on_progress", updated)
        return updated

    async def complete(self, job_id: str, attempt_id: str, worker_id: str, result: dict[str, Any]) -> RunRecord:
        def change(run: RunRecord) -> RunRecord:
            _require_lease(run, worker_id)
            run.state = apply(run.state, Event.COMPLETE)
            run.finished_at = utcnow()
            run.progress = 100.0
            run.result = result
            run.lease_owner = None
            run.lease_expires_at = None
            return run

        updated = await self._mutate(job_id, attempt_id, change)
        await self._notify_terminal(updated)
        return updated

    async def fail(
        self, job_id: str, attempt_id: str, worker_id: str, *, safe_message: str, retryable: bool,
        cancelled: bool = False,
    ) -> RunRecord:
        max_dequeue = get_tunables().dispatch_max_dequeue

        def change(run: RunRecord) -> RunRecord:
            _require_lease(run, worker_id)
            if cancelled:
                # Route through the state machine so an invalid transition (e.g. a
                # run that is not CANCELLING) surfaces as a 409 like any other.
                run.state = apply(run.state, Event.CANCEL_ACK)
            else:
                run.state = apply(
                    run.state, Event.FAIL, dequeue_count=run.dequeue_count,
                    max_dequeue=max_dequeue, retryable=retryable,
                )
            run.error = safe_message
            run.lease_owner = None
            run.lease_expires_at = None
            if run.state in TERMINAL:
                run.finished_at = utcnow()
            return run

        updated = await self._mutate(job_id, attempt_id, change)
        await self._notify_terminal(updated)
        return updated

    # -- reconciler -------------------------------------------------------------

    async def reconcile(self, now: datetime | None = None) -> list[Action]:
        """One repair pass. Safe to run on a schedule from a single replica."""
        t = get_tunables()
        now = now or utcnow()
        rows = await asyncio.to_thread(self._repo.list_active)
        runs = [RunRecord.from_entity(r) for r in rows]
        actions = plan(
            [
                RunSnapshot(
                    r.job_id, r.attempt_id, r.state, r.dequeue_count, r.lease_expires_at,
                    r.queued_at, r.cancel_requested_at,
                )
                for r in runs
            ],
            now,
            requeue_after=timedelta(seconds=t.dispatch_requeue_after_seconds),
            cancel_timeout=timedelta(seconds=t.dispatch_cancel_timeout_seconds),
            max_dequeue=t.dispatch_max_dequeue,
        )
        by_key = {(r.job_id, r.attempt_id): r for r in runs}
        applied: list[Action] = []
        for action in actions:
            try:
                await self._execute(action, by_key[(action.job_id, action.attempt_id)], now)
                applied.append(action)
            except (RunConflict, RunNotFound):
                continue  # someone else moved it first; the next pass re-evaluates
        return applied

    async def _execute(self, action: Action, snapshot: RunRecord, now: datetime) -> None:
        if action.kind is ActionKind.EXPIRE_LEASE:
            def change(run: RunRecord) -> RunRecord:
                if run.state not in ACTIVE:
                    raise RunConflict("no longer active")
                run.state = action.to_state
                run.lease_owner = None
                run.lease_expires_at = None
                run.error = "The worker stopped responding."
                if run.state in TERMINAL:
                    run.finished_at = now
                return run

            await self._notify_terminal(await self._mutate(action.job_id, action.attempt_id, change))
        elif action.kind is ActionKind.FORCE_CANCEL:
            def force(run: RunRecord) -> RunRecord:
                if run.state is not RunState.CANCELLING:
                    raise RunConflict("no longer cancelling")
                run.state = RunState.CANCELLED
                run.finished_at = now
                run.lease_owner = None
                run.lease_expires_at = None
                return run

            await self._notify_terminal(await self._mutate(action.job_id, action.attempt_id, force))
        elif action.kind is ActionKind.REQUEUE:
            if snapshot.state is RunState.RETRYING:
                # The unacknowledged queue message becomes visible again on its
                # own; only the state needs to follow.
                def back(run: RunRecord) -> RunRecord:
                    run.state = apply(run.state, Event.REQUEUE)
                    run.queued_at = now
                    return run

                await self._mutate(action.job_id, action.attempt_id, back)
            else:
                def resend(run: RunRecord) -> RunRecord:
                    if run.state is not RunState.QUEUED:
                        raise RunConflict("no longer queued")
                    run.queued_at = now
                    return run

                run = await self._mutate(action.job_id, action.attempt_id, resend)
                await self._send(run, "")

    # -- internals ---------------------------------------------------------------

    async def _send(self, run: RunRecord, trace_id: str) -> None:
        message = JobMessage(
            kind=run.kind, job_id=run.job_id, attempt_id=run.attempt_id,
            request_ref=run.request_ref, trace_id=trace_id,
        )
        await asyncio.to_thread(self._queue.send, message)

    async def _mutate(self, job_id: str, attempt_id: str, change) -> RunRecord:
        """Load, apply ``change`` (which may raise), write conditionally; retry on a lost race."""
        for _ in range(_WRITE_RETRIES):
            row = await asyncio.to_thread(self._repo.get, job_id, attempt_id)
            if row is None:
                raise RunNotFound(f"{job_id}/{attempt_id}")
            run = RunRecord.from_entity(row)
            try:
                updated = change(replace(run))
            except InvalidTransition as exc:
                raise RunConflict(str(exc)) from exc
            written = await asyncio.to_thread(self._repo.update_if_match, updated.to_entity(), run.etag)
            if written:
                return await self.get(job_id, attempt_id)
        raise RunConflict("The run is being changed concurrently; retry.")


def _require_lease(run: RunRecord, worker_id: str) -> None:
    if run.lease_owner != worker_id:
        raise LeaseLost("This worker does not own the run's lease.")


__all__ = [
    "RunService", "RunNotFound", "RunConflict", "RunLimitReached", "LeaseLost", "QUEUE_FOR_KIND", "poison_queue_for",
]
