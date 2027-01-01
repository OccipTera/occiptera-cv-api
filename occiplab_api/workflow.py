"""Which workflow steps are done, open or locked, worked out from the job's own state.

Nothing is stored for this: the answer is derived on every read from what exists (the video, each object's
tracking state, the quality check, the published versions). A job has four steps: Annotate, Track, Review, Publish
(``docs/design/published-datasets/README.md``). Publishing ends the job; what can be done with the data afterwards is
reached from the Datasets and Models pages.

Pure functions, no I/O, so every rule is unit-tested without a database.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from occiplab_api.draft_state import PublishFacts, TrackState, parse_state, publish_blockers

STEPS = ("annotate", "track", "review", "publish")

DONE, OPEN, RUNNING, LOCKED, FAILED, ATTENTION = "done", "available", "running", "locked", "failed", "attention"

_ACTIVE_JOB = {"QUEUED", "INITIALIZING", "PROMPTING", "TRACKING", "QUALITY_CHECK", "EXPORTING"}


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
    training_statuses: tuple[str, ...] = ()  # kept so callers need not change; a job's step state no longer depends on training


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

    # Aliases for pages written before the redesign (the old Fix and Train steps).
    steps["fix"] = steps["review"]
    steps["train"] = steps["publish"]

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


# The one word a job card shows for where the job stands. Closed: a client can switch on it.
JOB_STEPS = ("needs_video", "needs_boxes", "ready_to_track", "tracking", "to_review", "ready_to_publish", "published")

_STEP_OF_NEXT = {"annotate": "needs_boxes", "track": "ready_to_track", "review": "to_review", "publish": "ready_to_publish"}


def derive_step(workflow: dict[str, Any], has_video: bool) -> str:
    """The card's ``step``, from the same derivation the job page shows (``derive_workflow``'s answer), so the two cannot disagree.

    No video (still uploading or being checked) is ``needs_video``; a queued, tracking or checking job is ``tracking``. Otherwise it
    is the step the page says comes next; a failed or stopped job is therefore at the step it has to repeat, and a job changed
    after publishing is at the step it needs next. Nothing left to do is ``published``.
    """
    if not has_video:
        return "needs_video"
    steps = workflow["steps"]
    if steps["track"] == RUNNING:
        return "tracking"
    following = workflow["next"]
    if following is None:
        return "published" if steps["publish"] == DONE else "needs_boxes"
    return _STEP_OF_NEXT[following]
