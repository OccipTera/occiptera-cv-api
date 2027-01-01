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

from cvf_core.domain.state_machine import TERMINAL, RunState
from cvf_core.queue.messages import JobKind
from occiplab_api import model_evaluations, model_exports, model_predictions
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.progress import overall_percent

KIND_NAMES: dict[JobKind, str] = {
    JobKind.TRACKING_RUN: "tracking",
    JobKind.REANCHOR_RUN: "reanchor",
    JobKind.TRAINING_RUN: "training",
    JobKind.QUALITY_RUN: "quality",
    JobKind.DATASET_EXPORT: "export",
    JobKind.MODEL_EXPORT: "model-export",
    JobKind.MODEL_EVALUATE: "evaluation",
    JobKind.MODEL_PREDICT: "prediction",
}


def run_view(run: RunRecord, queue_position: int | None = None) -> dict[str, Any] | None:
    """One run as the API sends it, or ``None`` for a kind the user never sees
    (a video check, dataset preparation). ``queue_position`` is the run's place
    in line (1 = next) while it waits, else ``None``."""
    kind = KIND_NAMES.get(run.kind)
    if kind is None:
        return None
    state, error = run.state.value, run.error or None
    if run.kind is JobKind.MODEL_EXPORT:
        # A worker's text and result are untrusted: only the closed reasons are shown.
        state, error = model_exports.run_outcome(run)
    elif run.kind is JobKind.MODEL_EVALUATE:
        state, error = model_evaluations.run_outcome(run)
    elif run.kind is JobKind.MODEL_PREDICT:
        state, error = model_predictions.run_outcome(run)
    stage = run.stage or None
    if run.kind is JobKind.MODEL_EXPORT and stage not in model_exports.STAGES:
        stage = None
    if run.kind is JobKind.MODEL_EVALUATE and stage not in model_evaluations.STAGES:
        stage = None
    if run.kind is JobKind.MODEL_PREDICT and stage not in model_predictions.STAGES:
        stage = None
    return {
        "jobId": run.job_id,
        "kind": kind,
        "state": state,
        # The one overall percent for the run (Q27), so the top bar, the cards
        # and the runs list agree with the Track page.
        "percent": overall_percent(run.state, run.stage, run.progress),
        "stage": stage,
        "currentFrame": run.current_frame,
        "totalFrames": run.total_frames,
        "queuePosition": queue_position,
        "queuedAt": run.queued_at.isoformat() if run.queued_at else None,
        "startedAt": run.started_at.isoformat() if run.started_at else None,
        "finishedAt": run.finished_at.isoformat() if run.finished_at else None,
        "error": error,
        "ended": run.state in TERMINAL,
        "cancellable": run.state not in TERMINAL and run.state is not RunState.CANCELLING,
    }


MAX_EPOCHS = 100_000


def _whole_number(value: Any) -> int | None:
    """``value`` as a whole number from 1 to ``MAX_EPOCHS``, else ``None`` (a string, a bool, a fraction, NaN, too large)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")) or value != int(value):
            return None
        value = int(value)
    return value if 1 <= value <= MAX_EPOCHS else None


def epoch_progress(run: RunRecord, total_epochs: Any = None) -> tuple[int | None, int | None]:
    """``(epoch, totalEpochs)`` of a training run, each ``None`` when unknown.

    The epoch is the last point of the worker's ``result["metrics"]``; that is untrusted, so anything that is not a whole number
    in range is left out, and an epoch beyond the total (the API's own figure) is left out too. Never raises.
    """
    total = _whole_number(total_epochs)
    metrics = run.result.get("metrics") if isinstance(run.result, dict) else None
    epoch = None
    if isinstance(metrics, list) and metrics and isinstance(metrics[-1], dict):
        epoch = _whole_number(metrics[-1].get("epoch"))
    if epoch is not None and total is not None and epoch > total:
        epoch = None
    return epoch, total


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
    if run.kind is JobKind.MODEL_EXPORT:
        status = model_exports.run_outcome(run)[0]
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
