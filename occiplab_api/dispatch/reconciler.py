"""Reconciler decision logic — pure, no I/O.

The periodic task (run by the replica holding the reconciler blob lease) loads
run snapshots, calls :func:`plan`, then executes the returned actions with
ETag-guarded updates. Keeping the decisions pure makes every recovery rule
unit-testable without queues or tables.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum

from cvf_core.domain.state_machine import Event, InvalidTransition, RunState, apply

# How long an unclaimed cloud run keeps being re-sent.
RESEND_LIMIT = timedelta(hours=48)


@dataclass(frozen=True)
class RunSnapshot:
    job_id: str
    attempt_id: str
    state: RunState
    dequeue_count: int = 0
    lease_expires_at: datetime | None = None
    queued_at: datetime | None = None
    cancel_requested_at: datetime | None = None
    placement_type: str = "cloud"
    waiting_since: datetime | None = None


class ActionKind(str, Enum):
    EXPIRE_LEASE = "expire_lease"   # move to RETRYING / FAILED / CANCELLED
    REQUEUE = "requeue"             # send the message again (RETRYING -> QUEUED)
    FORCE_CANCEL = "force_cancel"   # CANCELLING for too long -> CANCELLED


@dataclass(frozen=True)
class Action:
    kind: ActionKind
    job_id: str
    attempt_id: str
    to_state: RunState
    reason: str


def plan(
    runs: list[RunSnapshot],
    now: datetime,
    *,
    lease_grace: timedelta = timedelta(seconds=30),
    requeue_after: timedelta = timedelta(minutes=15),
    cancel_timeout: timedelta = timedelta(minutes=2),
    max_dequeue: int = 3,
    resend_limit: timedelta = RESEND_LIMIT,
) -> list[Action]:
    """Decide what to repair. Idempotent: a second pass over the repaired
    state produces no further actions."""
    actions: list[Action] = []
    for run in runs:
        if run.state in (RunState.STARTING, RunState.RUNNING, RunState.FINALIZING, RunState.CANCELLING):
            if run.lease_expires_at is not None and run.lease_expires_at + lease_grace < now:
                try:
                    target = apply(
                        run.state, Event.LEASE_EXPIRED,
                        dequeue_count=run.dequeue_count, max_dequeue=max_dequeue,
                    )
                except InvalidTransition:
                    continue
                actions.append(Action(
                    ActionKind.EXPIRE_LEASE, run.job_id, run.attempt_id, target,
                    "lease expired without a heartbeat",
                ))
                continue
            if (
                run.state is RunState.CANCELLING
                and run.cancel_requested_at is not None
                and run.cancel_requested_at + cancel_timeout < now
            ):
                actions.append(Action(
                    ActionKind.FORCE_CANCEL, run.job_id, run.attempt_id, RunState.CANCELLED,
                    "worker did not acknowledge the cancel in time",
                ))
        elif run.state is RunState.RETRYING:
            actions.append(Action(
                ActionKind.REQUEUE, run.job_id, run.attempt_id, RunState.QUEUED,
                "retry after a failed or expired attempt",
            ))
        elif run.state is RunState.QUEUED:
            # A cloud run whose re-sends already span RESEND_LIMIT gets no more of them. It stays QUEUED until the
            # user cancels it: failing it here would run the failure clean-up, which removes earlier results, for a
            # run no worker ever touched. Measured between the first wait and the last send, not against ``now``, so
            # a run that waited while this API was down still gets one more message. A machine run is never limited:
            # it waits for the user's machine by design.
            if (
                run.placement_type != "machine"
                and run.waiting_since is not None
                and run.queued_at is not None
                and run.queued_at - run.waiting_since >= resend_limit
            ):
                continue
            # A lost enqueue (API died between the state write and the send).
            # Re-sending is safe: a second message for the same attempt fails
            # its claim with 409 once the first has been claimed.
            if run.queued_at is not None and run.queued_at + requeue_after < now:
                # A machine run waits for the user's machine by design; only its line row can have been lost.
                reason = (
                    "queued on a machine: make sure its line row exists"
                    if run.placement_type == "machine"
                    else "queued for too long without being claimed"
                )
                actions.append(Action(ActionKind.REQUEUE, run.job_id, run.attempt_id, RunState.QUEUED, reason))
    return actions
