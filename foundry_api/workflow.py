"""Which workflow steps are done, open or locked, worked out from the job's own state.

The browser used to report its progress through the steps and the server stored it,
so a stale tab could unlock a step the data did not justify. Now the answer is
derived on every read from what actually exists: a video and objects, a finished
tracking run, the quality check, the review, a trained model.

Pure functions, no I/O, so every rule is unit-tested without a database.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

STEPS = ("annotate", "track", "fix", "review", "train")

DONE, OPEN, RUNNING, LOCKED, FAILED, ATTENTION = "done", "available", "running", "locked", "failed", "attention"

_ACTIVE_JOB = {"QUEUED", "INITIALIZING", "PROMPTING", "TRACKING", "QUALITY_CHECK", "EXPORTING"}
_ACTIVE_RUN = {"PREPARING", "TRAINING", "CANCELLING"}


@dataclass(frozen=True)
class WorkflowFacts:
    """What the derivation looks at. Build it from the job, its quality state and its runs."""

    has_video: bool
    object_count: int
    job_status: str            # TrackingJobStatus value
    is_draft: bool
    annotations_changed_since_tracking: bool
    quality_checked: bool
    flagged_pending: int       # flagged frames the reviewer has not dealt with
    review_completed: bool
    training_statuses: tuple[str, ...]  # statuses of the job's training runs


def derive_workflow(f: WorkflowFacts) -> dict[str, Any]:
    states: dict[str, str] = {}

    states["annotate"] = DONE if (f.has_video and f.object_count > 0) else OPEN

    tracking_done = (not f.is_draft) and f.job_status == "COMPLETED"
    if states["annotate"] != DONE:
        states["track"] = LOCKED
    elif not f.is_draft and f.job_status in _ACTIVE_JOB:
        states["track"] = RUNNING
    elif not f.is_draft and f.job_status == "FAILED":
        states["track"] = FAILED
    elif tracking_done:
        states["track"] = DONE
    else:
        states["track"] = OPEN

    # Fixing flagged frames: only meaningful once tracking finished.
    if not tracking_done:
        states["fix"] = LOCKED
    elif f.flagged_pending > 0:
        states["fix"] = ATTENTION
    elif f.quality_checked:
        states["fix"] = DONE
    else:
        states["fix"] = OPEN

    # Review needs tracking finished and no flagged frames left undecided.
    if not tracking_done or f.flagged_pending > 0:
        states["review"] = LOCKED
    elif f.review_completed:
        states["review"] = DONE
    else:
        states["review"] = OPEN

    trained = any(s == "COMPLETED" for s in f.training_statuses)
    if states["review"] != DONE:
        states["train"] = LOCKED
    elif any(s in _ACTIVE_RUN for s in f.training_statuses):
        states["train"] = RUNNING
    elif trained:
        states["train"] = DONE
    else:
        states["train"] = OPEN

    completed = [name for name in STEPS if states[name] == DONE]
    unlocked = [name for name in STEPS if states[name] != LOCKED]
    return {
        "steps": states,
        "completedSteps": completed,
        "unlockedUpTo": unlocked[-1] if unlocked else STEPS[0],
        "next": next((name for name in STEPS if states[name] in (OPEN, ATTENTION, FAILED)), None),
        "trackingOutOfDate": bool(tracking_done and f.annotations_changed_since_tracking),
    }
