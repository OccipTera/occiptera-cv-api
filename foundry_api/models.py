from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

# Workflow step names in order. The index of a step in this tuple is its
# position in the five-step workflow (Annotate -> Tracking -> Re-annotate ->
# Review -> Train) and MUST match ``WORKFLOW_STEPS`` in
# ``client/src/state/stepper.ts`` — the client and backend both key off these
# indexes for the persisted ``steps`` state. Legacy jobs persisted with the
# old layouts load fine: a missing ``review`` key reads as "pending".
WORKFLOW_STEP_NAMES: tuple[str, ...] = (
    "annotate", "tracking", "reannotate", "review", "train",
)
WORKFLOW_STEP_INDEX: dict[str, int] = {
    name: index for index, name in enumerate(WORKFLOW_STEP_NAMES)
}


@dataclass
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float

    def to_dict(self) -> dict[str, float]:
        return {"x1": self.x1, "y1": self.y1, "x2": self.x2, "y2": self.y2}

    def to_list(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "BoundingBox":
        if payload is None:
            raise ValueError("BoundingBox payload is required")
        return cls(
            x1=float(payload.get("x1", 0.0)),
            y1=float(payload.get("y1", 0.0)),
            x2=float(payload.get("x2", 0.0)),
            y2=float(payload.get("y2", 0.0)),
        )

    @classmethod
    def from_list(cls, payload: list[float] | tuple[float, float, float, float]) -> "BoundingBox":
        if len(payload) != 4:
            raise ValueError("BoundingBox list must contain exactly four values: [x1, y1, x2, y2]")
        return cls(x1=float(payload[0]), y1=float(payload[1]), x2=float(payload[2]), y2=float(payload[3]))


@dataclass
class Reanchor:
    frame: int
    bbox: BoundingBox

    def to_dict(self) -> dict[str, Any]:
        return {"frame": self.frame, "bbox": self.bbox.to_dict()}

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "Reanchor":
        if payload is None:
            raise ValueError("Reanchor payload is required")
        return cls(frame=int(payload["frame"]), bbox=BoundingBox.from_dict(payload.get("bbox")))


@dataclass
class ObjectTrack:
    # Unique SAM 2 instance identity; many object tracks may share a class_id.
    object_id: int
    # Zero-based category index into TrackingJob.classes, not an instance ID.
    class_id: int
    class_name: str
    start_frame: int
    initial_bbox: BoundingBox
    start_time: float | None = None
    end_frame: int | None = None
    reanchors: list[Reanchor] = field(default_factory=list)
    # Where this object is in tracking: "new", "tracking", "tracked" or "stale" (``draft_state.TrackState``). Kept
    # out of ``to_dict`` on purpose: that payload feeds the annotations ETag and the worker request, and a run
    # ending must not make a client's saved ETag go stale.
    track_state: str = "new"
    tracked_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "start_frame": self.start_frame,
            "start_time": self.start_time,
            "initial_bbox": self.initial_bbox.to_dict(),
            "end_frame": self.end_frame,
            "reanchors": [reanchor.to_dict() for reanchor in self.reanchors],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "ObjectTrack":
        if payload is None:
            raise ValueError("ObjectTrack payload is required")
        return cls(
            object_id=int(payload.get("object_id", 0)),
            class_id=int(payload.get("class_id", 0)),
            class_name=str(payload.get("class_name", "")),
            start_frame=int(payload.get("start_frame", 0)),
            initial_bbox=BoundingBox.from_dict(payload.get("initial_bbox")),
            start_time=float(payload["start_time"]) if payload.get("start_time") is not None else None,
            end_frame=int(payload["end_frame"]) if payload.get("end_frame") is not None else None,
            reanchors=[Reanchor.from_dict(item) for item in payload.get("reanchors", [])],
        )


def _parse_job_classes(payload: Any) -> list[dict[str, Any]]:
    """Defensively parse a persisted/POSTed per-job class list.

    Keeps only entries that are dicts with a string ``name`` (the worker and
    the frontend both key off the name; ``id``/``color`` are optional extras
    the frontend uses for rendering). Missing or malformed input yields ``[]``
    so a corrupt persisted entry never breaks job loading.
    """
    if not isinstance(payload, list):
        return []
    classes: list[dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name:
            continue
        classes.append({
            "id": str(item.get("id", "")),
            "name": name,
            "color": str(item.get("color", "")),
        })
    return classes


class TrackingJobStatus(str, Enum):
    QUEUED = "QUEUED"
    INITIALIZING = "INITIALIZING"
    PROMPTING = "PROMPTING"
    TRACKING = "TRACKING"
    QUALITY_CHECK = "QUALITY_CHECK"
    EXPORTING = "EXPORTING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


@dataclass
class TrackingJob:
    job_id: str
    # The job's active video file (a guid filename, e.g. ``a1b2…c.mp4``). The
    # blob lives at ``videos/{job_id}/{video_file}`` (see ``blob.keys``). Empty
    # for a draft job that has no video yet. The original upload filename is
    # display metadata on the ``videos`` table row, never part of the key.
    video_file: str
    output_dir: str
    objects: list[ObjectTrack] = field(default_factory=list)
    status: TrackingJobStatus = TrackingJobStatus.QUEUED
    progress: float = 0.0
    current_frame: int | None = None
    total_frames: int | None = None
    created_at: str | None = None
    updated_at: str | None = None
    # Last time the user opened the job (POST /jobs/{id}/access, Issue 13).
    # The job lists sort by this desc, falling back to created_at desc for
    # legacy rows (column absent) — no data migration.
    last_accessed_at: str | None = None
    # SAM 2 model used for the original tracking run. Re-anchoring must use
    # the same model, so it is recorded on the job at creation time.
    model_id: str | None = None
    # Re-annotation review state (flagged frames + per-frame status) so it
    # survives an API restart. Shape: {"issues": [...], "summary": {...} | None,
    # "updatedAt": iso}. Written by the quality-check routes, read back by the
    # issues endpoint when the in-memory result is gone.
    reannotation: dict[str, Any] | None = None
    # In-app review progress for the dataset (the Review step between
    # Re-annotate and Train). Shape: {"completed": bool, "framesReviewed": int,
    # "totalFrames": int, "updatedAt": iso}. Written by the /review/complete
    # route when the user finishes the review. Legacy jobs (field absent)
    # load as None — no data migration.
    review: dict[str, Any] | None = None
    # Per-job annotation class list: [{"id": str, "name": str, "color": str}].
    # class_id on each ObjectTrack is the zero-based index into THIS array, in
    # array order — the mapping contract for drawing, rendering and the worker.
    # Legacy jobs (created before this field existed) load with an empty list;
    # the frontend then falls back to the Settings classes seed.
    classes: list[dict[str, Any]] = field(default_factory=list)
    # True while the job is a half-completed create-dialog draft (classes and/or
    # video not yet provided). Cleared by the API once the job is complete.
    # Defaults to False so every construction site (POST /track, POST /start,
    # POST /jobs) creates a non-draft job; only the PUT /jobs/{id} new-job
    # branch creates drafts and sets draft=True explicitly. Legacy jobs
    # (field absent) load as False — no data migration.
    draft: bool = False
    # True when the user edited a job that already has tracking results
    # (status COMPLETED) after the last tracking run. The Annotate page seeds
    # its "re-run tracking" warning from this flag on load so the warning
    # survives a page refresh (the in-memory client flag does not). Cleared by
    # a fresh tracking run, which regenerates the dataset from the latest boxes.
    # Absent (legacy jobs) loads as False — no data migration.
    modified: bool = False
    # Transient live-run metric: the smoothed frames/second estimate while a
    # tracking run is in flight (fed by the log curator). In-memory only —
    # deliberately NOT part of to_dict/from_dict, so it is never persisted and
    # never restored; a restarted API simply has no live rate until the next run.
    frames_per_second: float | None = None
    # Maintained summary of the JobObjects row count (jobs-endpoint
    # decomposition): the objects service rewrites the slim job row after
    # every object create/update/delete so the job list can show the count
    # without a table query. In-memory only mirror of the ``objectsCount``
    # column — NOT part of to_dict persistence (the column is written by
    # job_to_entity from this value).
    objects_count: int = 0
    # Persisted workflow step state (see plan/JOB-STEP-STATE-PERSISTENCE-PLAN.md
    # and plan/STEPPER-STATE-MANAGEMENT-PLAN.md).
    # Shape: {
    #   "maxReached": int,
    #   "completed": {step: {"at": iso}},
    #   "status": {step: "completed" | "pending"},   # NEW — per-step authoritative status
    #   "updatedAt": iso,
    # }.
    # A *cache* of derived state — the authoritative signals remain status /
    # reannotation / review / the training linkage. Written by the record_step
    # / invalidate_steps_from helpers below; the client reads it back on job
    # open to restore the stepper's unlocked range. Legacy jobs (field absent)
    # load as None — no data migration. The `status` map is optional (legacy
    # jobs have no `status` key); it is derived from `completed` at read time
    # when absent, so no data migration is needed.
    steps: dict[str, Any] | None = None
    # Owning user (plan AUTH-FULL-PIPELINE-AND-USER-SCOPING-PLAN.md): the
    # internal user_id stamped at creation from the pipeline-resolved caller.
    # The ONLY ownership column in the data model — every other table is
    # reached through the job (partition key or jobId reference). Legacy rows
    # (field absent) load as 0 and are invisible to every user.
    user_id: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Slim job payload (jobs-endpoint decomposition).

        ``objects`` / ``classes`` / ``steps`` are NOT embedded — they live in
        their own tables and are served by the dedicated endpoints
        (``/jobs/{id}/objects``, ``/jobs/{id}/classes``, ``/jobs/{id}/steps``).
        ``modified``, ``draft``, ``status``, ``progress`` and the live-run
        frame counters stay on the slim payload. Drawn seed boxes are NOT
        embedded either — they are fully derivable from the job's objects
        (``initial_bbox`` at ``start_frame`` and each ``reanchor``), so the
        client reconstructs them from ``/jobs/{id}/objects`` on load.
        """
        return {
            "job_id": self.job_id,
            "user_id": self.user_id,
            "video_file": self.video_file,
            "thumbnail_url": None,  # filled in by list endpoints with a signed link
            "output_dir": self.output_dir,
            "status": self.status.value,
            "progress": self.progress,
            "current_frame": self.current_frame,
            "total_frames": self.total_frames,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "model_id": self.model_id,
            "reannotation": self.reannotation,
            "review": self.review,
            "draft": self.draft,
            "modified": self.modified,
            "objects_count": self.objects_count,
        }

    def to_summary_dict(self) -> dict[str, Any]:
        """Slim card payload for the job list pages (Home / All jobs).

        Only the fields the job cards and Home stats consume: identity,
        thumbnail, status, creation date, draft flag, object count and the
        review summary. The object count comes from the maintained
        ``objectsCount`` column (``self.objects_count``), never from a table
        query. The per-job details (objects, classes, steps) are
        fetched via ``GET /jobs/{id}`` + the object/class/steps endpoints.
        """
        return {
            "job_id": self.job_id,
            "video_file": self.video_file,
            "thumbnail_url": None,  # filled in by list endpoints with a signed link
            "status": self.status.value,
            "created_at": self.created_at,
            "last_accessed_at": self.last_accessed_at,
            "draft": self.draft,
            "objects_count": self.objects_count if self.objects_count else len(self.objects),
            "review": self.review,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "TrackingJob":
        if payload is None:
            raise ValueError("TrackingJob payload is required")
        status_value = payload.get("status", TrackingJobStatus.QUEUED.value)
        if isinstance(status_value, TrackingJobStatus):
            status = status_value
        else:
            status = TrackingJobStatus(status_value)
        # Prefer the job-anchored ``video_file`` (guid). Fall back to the bare
        # filename of a legacy ``video_path`` so pre-migration payloads still
        # parse (the boot migration rewrites the stored rows themselves).
        video_file = str(payload.get("video_file", "") or "")
        if not video_file:
            legacy_path = str(payload.get("video_path", "") or "")
            if legacy_path:
                from pathlib import PurePosixPath
                from urllib.parse import urlparse

                value = legacy_path
                if value.startswith(("http://", "https://")):
                    value = urlparse(value).path
                video_file = PurePosixPath(value.replace("\\", "/")).name
        return cls(
            job_id=str(payload.get("job_id", "")),
            user_id=int(payload.get("user_id", 0) or 0),
            video_file=video_file,
            output_dir=str(payload.get("output_dir", "")),
            objects=[ObjectTrack.from_dict(item) for item in payload.get("objects", [])],
            status=status,
            progress=float(payload.get("progress", 0.0)),
            current_frame=int(payload["current_frame"]) if payload.get("current_frame") is not None else None,
            total_frames=int(payload["total_frames"]) if payload.get("total_frames") is not None else None,
            created_at=payload.get("created_at"),
            updated_at=payload.get("updated_at"),
            model_id=payload.get("model_id") if payload.get("model_id") else None,
            reannotation=payload.get("reannotation") if isinstance(payload.get("reannotation"), dict) else None,
            # Legacy rule: a persisted job without the `review` key predates
            # the review step and has no recorded review state.
            review=payload.get("review") if isinstance(payload.get("review"), dict) else None,
            classes=_parse_job_classes(payload.get("classes")),
            # Legacy rule: a persisted job without the `draft` key predates the
            # draft feature and is NOT a draft.
            draft=bool(payload.get("draft", False)),
            # Legacy rule: a persisted job without the `modified` key predates
            # the flag and is not modified.
            modified=bool(payload.get("modified", False)),
            # Legacy rule: a persisted job without the `steps` key predates the
            # step-persistence feature and has no recorded step state.
            steps=payload.get("steps") if isinstance(payload.get("steps"), dict) else None,
        )


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _step_status(steps: dict[str, Any], step: str) -> str:
    """Read a step's authoritative status, deriving it from ``completed``.

    Legacy jobs have no ``status`` key; for them (and for any step missing from
    the map) the status is derived from the ``completed`` map so the client
    renders the same result without a data migration.
    """
    status = steps.get("status")
    if isinstance(status, dict) and step in status:
        return status[step]
    completed = steps.get("completed")
    return "completed" if isinstance(completed, dict) and step in completed else "pending"


def record_step(job: TrackingJob, step: str) -> None:
    """Mark a workflow step completed and grow ``maxReached`` (idempotent).

    Updates ``job.steps["completed"][step]`` with a UTC timestamp, sets
    ``job.steps["status"][step] = "completed"``, sets
    ``maxReached = max(maxReached, index(step))``, and refreshes ``updatedAt``.
    The caller is responsible for persisting via ``JobService``. Unknown step
    names are ignored so a typo can never corrupt the record.
    """
    if step not in WORKFLOW_STEP_INDEX:
        return
    index = WORKFLOW_STEP_INDEX[step]
    steps = job.steps if isinstance(job.steps, dict) else {}
    completed = steps.get("completed")
    if not isinstance(completed, dict):
        completed = {}
        steps["completed"] = completed
    completed[step] = {"at": _now_iso()}
    status = steps.get("status")
    if not isinstance(status, dict):
        status = {}
        steps["status"] = status
    status[step] = "completed"
    try:
        current_max = int(steps.get("maxReached", 0))
    except (TypeError, ValueError):
        current_max = 0
    steps["maxReached"] = max(current_max, index)
    steps["updatedAt"] = _now_iso()
    job.steps = steps


def invalidate_steps_from(job: TrackingJob, step: str) -> None:
    """Drop completed entries at ``step`` and above; clamp ``maxReached``.

    Mirrors the client's ``stepper.clampTo`` semantics: when a step's results
    become stale (a fresh tracking run, or an edit to a COMPLETED job), every
    step at or after it is no longer complete. ``maxReached`` is clamped to
    ``index(step) - 1`` (the last still-valid step), floored at 0. The
    ``status`` map is reset to ``"pending"`` for every step at or after
    ``step`` (mirroring the ``completed`` drop). A no-op when the job has no
    ``steps`` record yet. The caller persists.
    """
    if step not in WORKFLOW_STEP_INDEX or not isinstance(job.steps, dict):
        return
    index = WORKFLOW_STEP_INDEX[step]
    completed = job.steps.get("completed")
    if isinstance(completed, dict):
        for name in [n for n in completed if WORKFLOW_STEP_INDEX.get(n, -1) >= index]:
            del completed[name]
    status = job.steps.get("status")
    if isinstance(status, dict):
        for name in [n for n in status if WORKFLOW_STEP_INDEX.get(n, -1) >= index]:
            status[name] = "pending"
    try:
        current_max = int(job.steps.get("maxReached", 0))
    except (TypeError, ValueError):
        current_max = 0
    job.steps["maxReached"] = max(0, min(current_max, index - 1))
    job.steps["updatedAt"] = _now_iso()


# ---------------------------------------------------------------------------
# Authentication / user identity (plan AUTH-USER-MANAGEMENT-PLAN.md §2.4)
# ---------------------------------------------------------------------------
# The identity types now live in the shared ``auth_core`` package so the Log
# Gateway (and later the Log Archiver) can authenticate with the same types
# without importing foundry_api. Re-exported here for backward compatibility
# with existing imports (``from foundry_api.models import User``).
from auth_core.models import (  # noqa: E402
    USER_STATUS_ACTIVE,
    USER_STATUS_SUSPENDED,
    USER_STATUSES,
    ExternalIdentity,
    User,
)


def job_step_status(job: TrackingJob) -> dict[str, str]:
    """Return the authoritative per-step status map for a job.

    Every workflow step is present, each ``"completed"`` or ``"pending"``.
    Derived from ``job.steps`` (falling back to the ``completed`` map for
    legacy jobs without a ``status`` key). A job with no ``steps`` record at
    all is all ``"pending"``.
    """
    if not isinstance(job.steps, dict):
        return {name: "pending" for name in WORKFLOW_STEP_NAMES}
    return {name: _step_status(job.steps, name) for name in WORKFLOW_STEP_NAMES}


__all__ = [
    "BoundingBox",
    "Reanchor",
    "ObjectTrack",
    "TrackingJobStatus",
    "TrackingJob",
    "WORKFLOW_STEP_NAMES",
    "WORKFLOW_STEP_INDEX",
    "record_step",
    "invalidate_steps_from",
    "job_step_status",
    "ExternalIdentity",
    "User",
    "USER_STATUS_ACTIVE",
    "USER_STATUS_SUSPENDED",
    "USER_STATUSES",
]
