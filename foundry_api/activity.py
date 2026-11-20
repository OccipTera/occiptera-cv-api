"""What is running in the background for a job, shown on its card and in the top bar.

One entry per active run. ``kind`` is a short name for the work ("tracking", "training", "quality", "reanchor"), so a
new kind of background work appears everywhere by adding one line to ``KIND_NAMES`` (and a label in the web app);
kinds that are not user-visible work (a video check, dataset preparation) are left out on purpose.

``run_view`` is the ONE definition of a run on the wire (Q30): ``GET /jobs/{id}/runs``
and ``/me/activity`` both serialize through it, so a run can never look different
in the two places.
"""

from __future__ import annotations

from typing import Any

from foundry_api.dispatch.messages import JobKind
from foundry_api.dispatch.runs import RunRecord
from foundry_api.dispatch.state_machine import TERMINAL, RunState
from foundry_api.progress import overall_percent

KIND_NAMES: dict[JobKind, str] = {
    JobKind.TRACKING_RUN: "tracking",
    JobKind.REANCHOR_RUN: "reanchor",
    JobKind.TRAINING_RUN: "training",
    JobKind.QUALITY_RUN: "quality",
    JobKind.DATASET_EXPORT: "export",
}


def run_view(run: RunRecord, queue_position: int | None = None) -> dict[str, Any] | None:
    """One run as the API sends it, or ``None`` for a kind the user never sees
    (a video check, dataset preparation). ``queue_position`` is the run's place
    in line (1 = next) while it waits, else ``None``."""
    kind = KIND_NAMES.get(run.kind)
    if kind is None:
        return None
    return {
        "jobId": run.job_id,
        "kind": kind,
        "state": run.state.value,
        # The one overall percent for the run (Q27), so the top bar, the cards
        # and the runs list agree with the Track page.
        "percent": overall_percent(run.state, run.stage, run.progress),
        "stage": run.stage or None,
        "currentFrame": run.current_frame,
        "totalFrames": run.total_frames,
        "queuePosition": queue_position,
        "queuedAt": run.queued_at.isoformat() if run.queued_at else None,
        "startedAt": run.started_at.isoformat() if run.started_at else None,
        "finishedAt": run.finished_at.isoformat() if run.finished_at else None,
        "error": run.error or None,
        "ended": run.state in TERMINAL,
        "cancellable": run.state not in TERMINAL and run.state is not RunState.CANCELLING,
    }


def activity_entry(run: RunRecord) -> dict[str, Any] | None:
    return run_view(run)


def activity_for(runs: list[RunRecord]) -> list[dict[str, Any]]:
    return [entry for entry in (activity_entry(run) for run in runs) if entry is not None]


# The terminal status -> the event-name suffix (``tracking.completed``,
# ``training.failed``, ``quality.cancelled``). One ended event per run (Q30):
# open pages (cards, tray) switch on ``type == "status"`` + ``data.status``.
_END_SUFFIX = {"COMPLETED": "completed", "FAILED": "failed", "CANCELLED": "cancelled"}


async def publish_run_end(events, user_id: int | str | None, job_id: str, run: RunRecord) -> None:
    """Publish the ONE ended event for a finished run of any kind (Q30).

    ``scope`` is the kind's short name, the event name ends in the terminal
    status, ``type`` is ``status`` and ``data.status`` is the terminal status.
    ``events`` is the container's publisher (``None`` when realtime is off:
    the call is a no-op, like every other publish in the API).
    """
    if events is None:
        return
    kind = KIND_NAMES.get(run.kind)
    if kind is None:
        return
    status = run.state.value
    suffix = _END_SUFFIX.get(status)
    if suffix is None:
        return  # not terminal: the ended event is published exactly once, at the end
    await events.publish(user_id, {
        "jobId": job_id,
        "attemptId": run.attempt_id,
        "scope": kind,
        "type": "status",
        "event": f"{kind}.{suffix}",
        "message": "",
        "data": {"status": status, "percent": 100.0 if status == "COMPLETED" else 0.0},
    })
