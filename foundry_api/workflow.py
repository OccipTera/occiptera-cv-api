"""Which workflow steps are done, open or locked, worked out from the job's own state.

Nothing is stored for this: the answer is derived on every read from what exists (the video, each object's
tracking state, the quality check, the published versions). The steps are the five in the design contract
(``docs/design/core-flow/README.md`` section 3): Annotate, Track, Review, Publish, Dataset.

Pure functions, no I/O, so every rule is unit-tested without a database.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from foundry_api.draft_state import PublishFacts, TrackState, parse_state, publish_blockers

STEPS = ("annotate", "track", "review", "publish", "dataset")

DONE, OPEN, RUNNING, LOCKED, FAILED, ATTENTION = "done", "available", "running", "locked", "failed", "attention"

_ACTIVE_JOB = {"QUEUED", "INITIALIZING", "PROMPTING", "TRACKING", "QUALITY_CHECK", "EXPORTING"}
_ACTIVE_RUN = {"PREPARING", "TRAINING", "CANCELLING"}


@dataclass(frozen=True)
class WorkflowFacts:
    """What the derivation looks at. Build it from the job, its objects, its quality state, its versions and its runs."""

    has_video: bool
    object_states: tuple[str, ...]      # one TrackState value per object
    job_status: str                     # TrackingJobStatus value
    is_draft: bool
    quality_checked: bool
    flagged_pending: int                # flagged frames the reviewer has not dealt with
    version_count: int = 0
    draft_changed_since_version: bool = False
    training_statuses: tuple[str, ...] = ()  # statuses of the job's training runs


def derive_workflow(f: WorkflowFacts) -> dict[str, Any]:
    states = tuple(parse_state(s) for s in f.object_states)
    total = len(states)
    tracked = sum(1 for s in states if s in (TrackState.TRACKED, TrackState.STALE))
    to_track = sum(1 for s in states if s in (TrackState.NEW, TrackState.STALE))
    run_active = (not f.is_draft and f.job_status in _ACTIVE_JOB) or any(s is TrackState.TRACKING for s in states)
    blockers = publish_blockers(PublishFacts(states, run_active, f.flagged_pending))

    steps: dict[str, str] = {}
    steps["annotate"] = DONE if (f.has_video and total > 0) else OPEN

    if steps["annotate"] != DONE:
        steps["track"] = LOCKED
    elif run_active:
        steps["track"] = RUNNING
    elif not f.is_draft and f.job_status == "FAILED" and to_track:
        steps["track"] = FAILED
    elif to_track == 0:
        steps["track"] = DONE
    else:
        steps["track"] = OPEN

    if tracked == 0:
        steps["review"] = LOCKED
    elif f.flagged_pending > 0:
        steps["review"] = ATTENTION
    elif f.quality_checked and not run_active:
        steps["review"] = DONE
    else:
        steps["review"] = OPEN

    if tracked == 0:
        steps["publish"] = LOCKED
    elif f.version_count > 0 and not f.draft_changed_since_version and not blockers:
        steps["publish"] = DONE
    elif blockers:
        steps["publish"] = ATTENTION
    else:
        steps["publish"] = OPEN

    if f.version_count == 0:
        steps["dataset"] = LOCKED
    elif any(str(s).upper() in _ACTIVE_RUN for s in f.training_statuses):
        steps["dataset"] = RUNNING
    else:
        steps["dataset"] = OPEN

    # Aliases for the pages written before the redesign; the web app stops reading them with the new step strip.
    steps["fix"] = steps["review"]
    steps["train"] = OPEN if (tracked > 0 and to_track == 0 and f.flagged_pending == 0 and not run_active) else (
        steps["dataset"] if steps["dataset"] != LOCKED else LOCKED
    )

    order = STEPS
    unlocked = [name for name in order if steps[name] != LOCKED]
    return {
        "steps": steps,
        "completedSteps": [name for name in order if steps[name] == DONE],
        "unlockedUpTo": unlocked[-1] if unlocked else order[0],
        "next": next((name for name in order if steps[name] in (OPEN, ATTENTION, FAILED)), None),
        "trackingOutOfDate": any(s is TrackState.STALE for s in states),
        "objectsTotal": total,
        "objectsTracked": tracked,
        "objectsToTrack": to_track,
        "flaggedPending": f.flagged_pending,
        "versions": f.version_count,
        "draftChangedSinceVersion": bool(f.draft_changed_since_version),
        "publishBlockers": [{"code": b.code, "message": b.message, "step": b.step} for b in blockers],
    }
