"""Run state machine (plan 03 §4.3) — the single place transition rules live.

Pure functions: no I/O. Callers (routes, the worker API, the reconciler) load a
run's state, call :func:`apply`, then persist the result with an ETag-guarded
update so two writers cannot both win a transition.

::

    DRAFT ─start→ QUEUED ─claim→ STARTING ─heartbeat→ RUNNING ─→ FINALIZING ─→ COMPLETED
                    │              │                    │
                    │              └── lease expired / retryable failure ──→ RETRYING → QUEUED
                    │                                                      └→ FAILED (attempts exhausted)
                    └─cancel→ CANCELLED     RUNNING ─cancel→ CANCELLING ─ack→ CANCELLED
"""

from __future__ import annotations

from enum import Enum


class RunState(str, Enum):
    DRAFT = "DRAFT"
    QUEUED = "QUEUED"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    FINALIZING = "FINALIZING"
    COMPLETED = "COMPLETED"
    RETRYING = "RETRYING"
    FAILED = "FAILED"
    CANCELLING = "CANCELLING"
    CANCELLED = "CANCELLED"


class Event(str, Enum):
    START = "start"              # user starts a run
    CLAIM = "claim"              # a worker took the lease
    HEARTBEAT = "heartbeat"      # first heartbeat after claim, or any later one
    FINALIZE = "finalize"        # worker finished computing, publishing outputs
    COMPLETE = "complete"        # outputs verified and promoted
    FAIL = "fail"                # worker reported failure
    LEASE_EXPIRED = "lease_expired"
    REQUEUE = "requeue"          # retry: put the run back on the queue
    CANCEL = "cancel"            # user asked to cancel
    CANCEL_ACK = "cancel_ack"    # worker confirmed it stopped


TERMINAL = frozenset({RunState.COMPLETED, RunState.FAILED, RunState.CANCELLED})
ACTIVE = frozenset({RunState.STARTING, RunState.RUNNING, RunState.FINALIZING, RunState.CANCELLING})
# States in which a worker owns the lease.
LEASED = ACTIVE


class InvalidTransition(Exception):
    """The event is not allowed in the current state (HTTP 409)."""

    def __init__(self, state: RunState, event: Event) -> None:
        super().__init__(f"Cannot apply '{event.value}' while the run is {state.value}")
        self.state = state
        self.event = event


def apply(
    state: RunState,
    event: Event,
    *,
    dequeue_count: int = 0,
    max_dequeue: int = 3,
    retryable: bool = True,
) -> RunState:
    """Return the next state, or raise :class:`InvalidTransition`."""
    S, E = RunState, Event

    if event is E.START:
        if state in (S.DRAFT, S.COMPLETED, S.FAILED, S.CANCELLED):
            return S.QUEUED
    elif event is E.CLAIM:
        # RETRYING too: the redelivered message can reach a worker before the
        # reconciler has moved the run back to QUEUED.
        if state in (S.QUEUED, S.RETRYING):
            return S.STARTING
    elif event is E.HEARTBEAT:
        if state is S.STARTING:
            return S.RUNNING
        if state in (S.RUNNING, S.FINALIZING, S.CANCELLING):
            return state
    elif event is E.FINALIZE:
        if state is S.RUNNING:
            return S.FINALIZING
    elif event is E.COMPLETE:
        if state in (S.RUNNING, S.FINALIZING):
            return S.COMPLETED
    elif event in (E.FAIL, E.LEASE_EXPIRED):
        if state in (S.STARTING, S.RUNNING, S.FINALIZING):
            exhausted = dequeue_count >= max_dequeue
            if event is E.FAIL and not retryable:
                return S.FAILED
            return S.FAILED if exhausted else S.RETRYING
        if state is S.CANCELLING:
            # A dying worker cannot ack; treat the expired lease as the ack.
            return S.CANCELLED
    elif event is E.REQUEUE:
        if state is S.RETRYING:
            return S.QUEUED
    elif event is E.CANCEL:
        if state in (S.QUEUED, S.RETRYING):
            return S.CANCELLED
        if state in (S.STARTING, S.RUNNING, S.FINALIZING):
            return S.CANCELLING
        if state is S.CANCELLING:
            return S.CANCELLING
    elif event is E.CANCEL_ACK:
        if state is S.CANCELLING:
            return S.CANCELLED

    raise InvalidTransition(state, event)


def is_terminal(state: RunState) -> bool:
    return state in TERMINAL
