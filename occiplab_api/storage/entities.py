"""Table entity <-> domain model (de)serialization.

This module is the **single choke point** between the flat Azure Table rows
(scalar columns; lists/dicts stored as JSON strings) and the ``models.py``
dataclasses (``TrackingJob``, ``ObjectTrack``, ...). Nothing else in the
codebase knows about ``objectsJson`` / ``boxesJson`` / ... — repositories
call these helpers and routes/services only ever see domain objects.

Azure Table constraints honoured here:
- ``PartitionKey`` + ``RowKey`` are strings.
- Only scalar columns; structured values are JSON-encoded strings.
- A property over ~60 KB raises a clear error (the hard limit is 64 KB).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from cvf_core.blob import keys as blob_keys
from cvf_core.domain.models import (
    BoundingBox,
    ExternalIdentity,
    ObjectTrack,
    Reanchor,
    TrackingJob,
    TrackingJobStatus,
    User,
    _now_iso,
)

# NOTE: ``_parse_job_classes`` moved to the classes service (jobs-endpoint
# decomposition); entities no longer parse the job row's class list.

# Hard Azure limit is 64 KB per property; warn/error well under it so a
# realistic payload never silently truncates.
_MAX_PROPERTY_BYTES = 60 * 1024


class PropertyTooLargeError(ValueError):
    """A JSON-encoded column would exceed the safe Azure property size."""


def _encode(value: Any) -> str:
    """JSON-encode a structured value, enforcing the property size limit."""
    if value is None:
        return ""
    text = json.dumps(value)
    if len(text.encode("utf-8")) > _MAX_PROPERTY_BYTES:
        raise PropertyTooLargeError(
            f"Encoded value is {len(text.encode('utf-8'))} bytes; the safe "
            f"per-property limit is {_MAX_PROPERTY_BYTES} bytes."
        )
    return text


def _decode(text: str | None, default: Any = None) -> Any:
    """JSON-decode a column, returning ``default`` for empty/None input."""
    if not text:
        return default
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return default


# ---------------------------------------------------------------------------
# trackingjobs  (PartitionKey="jobs", RowKey=job_id)
# ---------------------------------------------------------------------------

def job_to_entity(
    job: TrackingJob,
    dataset_path: str | None = None,
    objects_count: int | None = None,
) -> dict[str, Any]:
    """Serialize a (slim) ``TrackingJob`` (+ its dataset-path fork) to a row.

    ``reannotation`` and ``review`` are NOT on this row — they live in their
    own tables (``jobreannotation`` / ``jobreview``) so a QC run or review
    action never rewrites the whole job row. Objects, classes and steps are
    NOT on this row either (jobs-endpoint decomposition): they live in the
    ``JobObjects`` / ``JobClasses`` / ``JobSteps`` tables. Drawn seed boxes
    are NOT on this row either — they are fully derivable from the job's
    objects (``initial_bbox`` at ``start_frame`` and each ``reanchor``), so
    the client reconstructs them from the objects table on load. The legacy
    ``boxesJson`` column is now dead (pre-removal rows may still carry it;
    it is simply never read back).

    ``objectsCount`` is a maintained summary column (so the job list can show
    the count without a table query). When ``objects_count`` is given it wins
    (the objects service passes the authoritative count); otherwise it falls
    back to ``job.objects_count`` (the in-memory mirror), then to
    ``len(job.objects)``.
    """
    if objects_count is None:
        objects_count = int(job.objects_count) if job.objects_count else len(job.objects)
    return {
        "PartitionKey": "jobs",
        "RowKey": str(job.job_id),
        # The single ownership column:
        # every other table resolves its owner through this job row.
        "userId": int(job.user_id),
        "name": job.name or "",
        "videoFile": job.video_file,
        "outputDir": job.output_dir,
        "status": job.status.value,
        "progress": float(job.progress),
        "currentFrame": job.current_frame,
        "totalFrames": job.total_frames,
        "modelId": job.model_id,
        "draft": bool(job.draft),
        "modified": bool(job.modified),
        "createdAt": job.created_at,
        "updatedAt": job.updated_at,
        "lastAccessedAt": job.last_accessed_at,
        "objectsCount": int(objects_count),
        "datasetPath": dataset_path,
    }


def job_from_entity(entity: dict[str, Any]) -> TrackingJob:
    """Rebuild a (slim) ``TrackingJob`` from a table row.

    ``objects`` / ``classes`` / ``steps`` are NOT read back from the row —
    they live in their own tables and are loaded via the objects/classes/
    steps services. Pre-cutover rows may still carry the now-dead
    ``objectsJson`` / ``classesJson`` / ``stepsJson`` / ``boxesJson`` columns;
    they are simply ignored (the table is dropped & recreated manually, never
    auto-dropped).
    """
    # Prefer the job-anchored ``videoFile`` (guid). Legacy rows (pre migration)
    # store ``videoPath``; derive the bare filename so they still load.
    video_file = str(entity.get("videoFile", "") or "")
    if not video_file:
        video_file = blob_keys.normalize_video_id(str(entity.get("videoPath", "") or ""))
    return TrackingJob(
        job_id=str(entity.get("RowKey", "")),
        # Legacy rows (pre user-scoping) have no userId column — they load as
        # 0 and are invisible to every user (no data migration).
        user_id=int(entity.get("userId", 0) or 0),
        name=str(entity.get("name", "") or ""),
        video_file=video_file,
        output_dir=str(entity.get("outputDir", "") or ""),
        status=TrackingJobStatus(str(entity.get("status", TrackingJobStatus.QUEUED.value))),
        progress=float(entity.get("progress", 0.0) or 0.0),
        current_frame=entity.get("currentFrame"),
        total_frames=entity.get("totalFrames"),
        created_at=entity.get("createdAt"),
        updated_at=entity.get("updatedAt"),
        last_accessed_at=entity.get("lastAccessedAt") or None,
        model_id=entity.get("modelId") or None,
        draft=bool(entity.get("draft", False)),
        modified=bool(entity.get("modified", False)),
    )


def job_objects_count_from_entity(entity: dict[str, Any]) -> int:
    """Read the maintained ``objectsCount`` column (0 on legacy rows)."""
    try:
        return int(entity.get("objectsCount", 0) or 0)
    except (TypeError, ValueError):
        return 0


SUMMARY_COLUMNS = (
    "step", "flaggedPending", "latestVersionId", "latestVersionNumber", "latestVersionName", "latestDatasetId", "changedSince", "summaryBasis",
)


def job_summary_to_columns(summary: dict[str, Any]) -> dict[str, Any]:
    """The additive columns of a job row that hold its card summary. An older API ignores them."""
    return {
        "step": str(summary["step"]),
        "flaggedPending": int(summary.get("flaggedPending") or 0),
        "latestVersionId": str(summary.get("latestVersionId") or ""),
        "latestVersionNumber": int(summary.get("latestVersionNumber") or 0),
        "latestVersionName": str(summary.get("latestVersionName") or ""),
        "latestDatasetId": str(summary.get("latestDatasetId") or ""),
        "changedSince": bool(summary.get("changedSince")),
        "summaryBasis": str(summary.get("summaryBasis") or ""),
    }


def job_summary_from_entity(entity: dict[str, Any]) -> dict[str, Any] | None:
    """The card summary a job row holds, or ``None`` for a row without one (or with a step this API does not know)."""
    from occiplab_api.workflow import JOB_STEPS

    step = entity.get("step")
    if step not in JOB_STEPS:
        return None
    try:
        flagged = max(0, int(entity.get("flaggedPending", 0) or 0))
        number = int(entity.get("latestVersionNumber", 0) or 0)
    except (TypeError, ValueError):
        return None
    return {
        "step": step,
        "flaggedPending": flagged,
        "latestVersionId": str(entity.get("latestVersionId", "") or ""),
        "latestVersionNumber": number,
        "latestVersionName": str(entity.get("latestVersionName", "") or ""),
        "latestDatasetId": str(entity.get("latestDatasetId", "") or ""),
        "changedSince": bool(entity.get("changedSince", False)),
        "summaryBasis": str(entity.get("summaryBasis", "") or ""),
    }


def dataset_path_from_entity(entity: dict[str, Any]) -> str | None:
    return entity.get("datasetPath") or None


# ---------------------------------------------------------------------------
# jobobjects  (PartitionKey=job_id, RowKey=str(object_id))
# ---------------------------------------------------------------------------

def object_to_entity(job_id: str, obj: ObjectTrack, now_iso: str | None = None) -> dict[str, Any]:
    """Serialize one object track to a ``JobObjects`` row.

    ``initialBbox`` is a SINGLE JSON string column
    (``{"x1":..,"y1":..,"x2":..,"y2":..}``); ``reanchorsJson`` is a JSON
    array of ``{frame, bbox:{x1,y1,x2,y2}}`` (bounded per object — strictly
    smaller than the old all-objects-in-one-column layout).
    """
    stamp = now_iso or _now_iso()
    return {
        "PartitionKey": str(job_id),
        "RowKey": str(obj.object_id),
        "classId": int(obj.class_id),
        "className": str(obj.class_name),
        "startFrame": int(obj.start_frame),
        "startTime": obj.start_time,
        "initialBbox": _encode(obj.initial_bbox.to_dict()),
        "endFrame": obj.end_frame,
        "reanchorsJson": _encode([r.to_dict() for r in obj.reanchors]),
        "trackState": str(obj.track_state or "new"),
        "trackedAt": obj.tracked_at,
        "createdAt": stamp,
        "updatedAt": stamp,
    }


def object_from_entity(entity: dict[str, Any]) -> ObjectTrack:
    """Rebuild an ``ObjectTrack`` from a ``JobObjects`` row."""
    reanchors_payload = _decode(entity.get("reanchorsJson"), []) or []
    return ObjectTrack(
        object_id=int(entity.get("RowKey", 0) or 0),
        class_id=int(entity.get("classId", 0) or 0),
        class_name=str(entity.get("className", "") or ""),
        start_frame=int(entity.get("startFrame", 0) or 0),
        start_time=entity.get("startTime"),
        initial_bbox=BoundingBox.from_dict(_decode(entity.get("initialBbox"), None)),
        end_frame=entity.get("endFrame"),
        reanchors=[Reanchor.from_dict(item) for item in reanchors_payload],
        # Rows written before per-object states have no value; the objects service fills those in.
        track_state=str(entity.get("trackState") or ""),
        tracked_at=entity.get("trackedAt") or None,
    )


# ---------------------------------------------------------------------------
# jobclasses  (PartitionKey=job_id, RowKey=class id)
# ---------------------------------------------------------------------------

def class_to_entity(job_id: str, class_def: dict[str, Any], now_iso: str | None = None) -> dict[str, Any]:
    """Serialize one job class (``{"id","name","color"}``) to a row.

    The class ``id`` is the zero-based index string into the ordered class
    list — the client contract — and is the RowKey.
    """
    stamp = now_iso or _now_iso()
    return {
        "PartitionKey": str(job_id),
        "RowKey": str(class_def.get("id", "")),
        "name": str(class_def.get("name", "")),
        "color": str(class_def.get("color", "")),
        "createdAt": stamp,
        "updatedAt": stamp,
    }


def class_from_entity(entity: dict[str, Any]) -> dict[str, Any]:
    """Rebuild a class dict from a ``JobClasses`` row."""
    return {
        "id": str(entity.get("RowKey", "")),
        "name": str(entity.get("name", "") or ""),
        "color": str(entity.get("color", "") or ""),
    }


# ---------------------------------------------------------------------------
# datasetversions  (PartitionKey=job_id, RowKey=version id)
# ---------------------------------------------------------------------------

def version_to_entity(job_id: str, version: dict[str, Any]) -> dict[str, Any]:
    """Serialize a dataset version (see ``VersionService``) to a ``DatasetVersions`` row."""
    entity = {
        "PartitionKey": str(job_id),
        "RowKey": str(version["versionId"]),
        "number": int(version.get("number", 0)),
        "name": str(version.get("name", "")),
        "notes": str(version.get("notes", "")),
        "createdAt": str(version.get("createdAt", _now_iso())),
        "createdBy": int(version.get("createdBy", 0) or 0),
        "source": str(version.get("source", "draft")),
        "state": str(version.get("state", "publishing")),
        "error": str(version.get("error", "") or ""),
        "frameCount": int(version.get("frameCount", 0) or 0),
        "classCountsJson": _encode(version.get("classCounts") or {}),
        "splitJson": _encode(version.get("split") or {}),
        "videoEtag": str(version.get("videoEtag", "") or ""),
        "draftFingerprint": str(version.get("draftFingerprint", "") or ""),
        "datasetId": str(version.get("datasetId", "") or ""),
        "videoKey": str(version.get("videoKey", "") or ""),
    }
    # An unknown size stays unknown: the property is left out, never written as 0.
    if version.get("sizeBytes") is not None:
        entity["sizeBytes"] = int(version["sizeBytes"])
    return entity


def version_from_entity(entity: dict[str, Any]) -> dict[str, Any]:
    size = entity.get("sizeBytes")
    return {
        "versionId": str(entity.get("RowKey", "")),
        "jobId": str(entity.get("PartitionKey", "")),
        "number": int(entity.get("number", 0) or 0),
        "name": str(entity.get("name", "") or ""),
        "notes": str(entity.get("notes", "") or ""),
        "createdAt": str(entity.get("createdAt", "") or ""),
        "createdBy": int(entity.get("createdBy", 0) or 0),
        "source": str(entity.get("source", "draft") or "draft"),
        "state": str(entity.get("state", "ready") or "ready"),
        "error": str(entity.get("error", "") or ""),
        "frameCount": int(entity.get("frameCount", 0) or 0),
        "classCounts": _decode(entity.get("classCountsJson"), {}) or {},
        "split": _decode(entity.get("splitJson"), {}) or {},
        "videoEtag": str(entity.get("videoEtag", "") or ""),
        "draftFingerprint": str(entity.get("draftFingerprint", "") or ""),
        "datasetId": str(entity.get("datasetId", "") or ""),
        "videoKey": str(entity.get("videoKey", "") or ""),
        # Always present: an int when the row carries the column, None when it does not.
        "sizeBytes": int(size) if size is not None else None,
    }


# ---------------------------------------------------------------------------
# notifications  (PartitionKey=user id, RowKey=newest-first id)
# ---------------------------------------------------------------------------

def notification_to_entity(user_id: int, notification: dict[str, Any]) -> dict[str, Any]:
    """Serialize a notification (see ``NotificationService``) to a ``Notifications`` row."""
    return {
        "PartitionKey": str(user_id),
        "RowKey": str(notification["id"]),
        "type": str(notification.get("type", "")),
        "level": str(notification.get("level", "info")),
        "title": str(notification.get("title", "")),
        "body": str(notification.get("body", "") or ""),
        "createdAt": str(notification.get("createdAt", _now_iso())),
        "readAt": str(notification.get("readAt", "") or ""),
        "sourceJson": _encode(notification.get("source") or {}),
        "dedupeKey": str(notification.get("dedupeKey", "") or ""),
    }


def notification_from_entity(entity: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(entity.get("RowKey", "")),
        "type": str(entity.get("type", "") or ""),
        "level": str(entity.get("level", "info") or "info"),
        "title": str(entity.get("title", "") or ""),
        "body": str(entity.get("body", "") or ""),
        "createdAt": str(entity.get("createdAt", "") or ""),
        "readAt": str(entity.get("readAt", "") or "") or None,
        "source": _decode(entity.get("sourceJson"), {}) or {},
        "dedupeKey": str(entity.get("dedupeKey", "") or "") or None,
    }


# ---------------------------------------------------------------------------
# datasets  (PartitionKey="datasets", RowKey=dataset id)
# ---------------------------------------------------------------------------

def dataset_to_entity(dataset: dict[str, Any]) -> dict[str, Any]:
    """Serialize a named dataset record to a ``Datasets`` row."""
    return {
        "PartitionKey": "datasets",
        "RowKey": str(dataset["datasetId"]),
        "ownerUserId": int(dataset.get("ownerUserId", 0) or 0),
        "name": str(dataset.get("name", "")),
        "createdAt": str(dataset.get("createdAt", _now_iso())),
        "updatedAt": str(dataset.get("updatedAt", dataset.get("createdAt", _now_iso()))),
        "sourceJobIdsJson": _encode(list(dataset.get("sourceJobIds") or [])),
    }


def dataset_from_entity(entity: dict[str, Any]) -> dict[str, Any]:
    return {
        "datasetId": str(entity.get("RowKey", "")),
        "ownerUserId": int(entity.get("ownerUserId", 0) or 0),
        "name": str(entity.get("name", "") or ""),
        "createdAt": str(entity.get("createdAt", "") or ""),
        "updatedAt": str(entity.get("updatedAt", "") or ""),
        "sourceJobIds": [str(j) for j in (_decode(entity.get("sourceJobIdsJson"), []) or [])],
    }


# ---------------------------------------------------------------------------
# jobsteps  (PartitionKey=job_id, RowKey="steps")
# ---------------------------------------------------------------------------

def steps_to_entity(job_id: str, steps: dict[str, Any] | None, now_iso: str | None = None) -> dict[str, Any]:
    """Serialize the per-job step state to a single ``JobSteps`` row."""
    steps = steps if isinstance(steps, dict) else {}
    try:
        max_reached = int(steps.get("maxReached", 0) or 0)
    except (TypeError, ValueError):
        max_reached = 0
    return {
        "PartitionKey": str(job_id),
        "RowKey": "steps",
        "maxReached": max_reached,
        "completedJson": _encode(steps.get("completed") or {}),
        "statusJson": _encode(steps.get("status") or {}),
        "updatedAt": steps.get("updatedAt") or now_iso or _now_iso(),
    }


def steps_from_entity(entity: dict[str, Any]) -> dict[str, Any]:
    """Rebuild the step-state dict from a ``JobSteps`` row."""
    try:
        max_reached = int(entity.get("maxReached", 0) or 0)
    except (TypeError, ValueError):
        max_reached = 0
    return {
        "maxReached": max_reached,
        "completed": _decode(entity.get("completedJson"), {}) or {},
        "status": _decode(entity.get("statusJson"), {}) or {},
        "updatedAt": entity.get("updatedAt"),
    }


# ---------------------------------------------------------------------------
# jobreannotation  (PartitionKey=job_id, RowKey="reannotation")
# ---------------------------------------------------------------------------

def reannotation_to_entity(job_id: str, reannotation: dict[str, Any] | None) -> dict[str, Any]:
    summary = reannotation.get("summary") if isinstance(reannotation, dict) else None
    issues = reannotation.get("issues") if isinstance(reannotation, dict) else None
    updated_at = reannotation.get("updatedAt") if isinstance(reannotation, dict) else None
    return {
        "PartitionKey": str(job_id),
        "RowKey": "reannotation",
        "summaryJson": _encode(summary),
        "issuesJson": _encode(issues),
        "updatedAt": updated_at,
    }


def reannotation_from_entity(entity: dict[str, Any]) -> dict[str, Any]:
    return {
        "summary": _decode(entity.get("summaryJson"), None),
        "issues": _decode(entity.get("issuesJson"), []),
        "updatedAt": entity.get("updatedAt"),
    }


# ---------------------------------------------------------------------------
# jobreview  (PartitionKey=job_id, RowKey="review")
# ---------------------------------------------------------------------------

def review_to_entity(job_id: str, review: dict[str, Any] | None) -> dict[str, Any]:
    return {
        "PartitionKey": str(job_id),
        "RowKey": "review",
        "completed": bool((review or {}).get("completed", False)),
        "framesReviewed": int((review or {}).get("framesReviewed", 0) or 0),
        "totalFrames": int((review or {}).get("totalFrames", 0) or 0),
        "updatedAt": (review or {}).get("updatedAt"),
    }


def review_from_entity(entity: dict[str, Any]) -> dict[str, Any]:
    return {
        "completed": bool(entity.get("completed", False)),
        "framesReviewed": int(entity.get("framesReviewed", 0) or 0),
        "totalFrames": int(entity.get("totalFrames", 0) or 0),
        "updatedAt": entity.get("updatedAt"),
    }


# ---------------------------------------------------------------------------
# trainingruns  (PartitionKey="runs", RowKey=run_id)
# ---------------------------------------------------------------------------

def training_run_to_entity(run_id: str, run: dict[str, Any]) -> dict[str, Any]:
    """Serialize a training-run record (the dict shape ``runs.json`` used).

    The run record is an open dict (status, percent, modelPath, error,
    metrics, ...); the structured bits (metrics, finalMetrics,
    resultDocuments) are JSON-encoded and the rest are scalar columns.
    """
    return {
        "PartitionKey": "runs",
        "RowKey": str(run_id),
        "jobId": run.get("annotationJobId"),
        "versionId": run.get("versionId"),
        "settingsJson": _encode(run.get("settings")),
        "status": str(run.get("status", "PREPARING")),
        "percent": float(run.get("percent", 0.0) or 0.0),
        "modelId": run.get("modelId"),
        "modelPath": run.get("modelPath"),
        "error": run.get("error"),
        "createdAt": run.get("startedAt"),
        "finishedAt": run.get("finishedAt"),
        "metricsJson": _encode(run.get("metrics")),
        "finalMetricsJson": _encode(run.get("finalMetrics")),
        "resultDocumentsJson": _encode(run.get("resultDocuments")),
        # Absent (None) means published: only a run recorded as unpublished carries a value.
        "published": run.get("published") if isinstance(run.get("published"), bool) else None,
        # The owner's own name ("" once reset to the default) and the person's run number; None is left as stored.
        "name": run.get("name") if isinstance(run.get("name"), str) else None,
        "runNumber": run.get("runNumber") if isinstance(run.get("runNumber"), int) else None,
    }


def training_run_from_entity(entity: dict[str, Any]) -> dict[str, Any]:
    """Rebuild the run dict from a row (the shape the routes expect)."""
    run: dict[str, Any] = {
        "status": str(entity.get("status", "PREPARING")),
        "percent": float(entity.get("percent", 0.0) or 0.0),
        "annotationJobId": entity.get("jobId"),
        "versionId": entity.get("versionId"),
        "settings": _decode(entity.get("settingsJson"), None) or {},
        "modelId": entity.get("modelId"),
        "modelPath": entity.get("modelPath"),
        "error": entity.get("error"),
        "startedAt": entity.get("createdAt"),
        "finishedAt": entity.get("finishedAt"),
    }
    if isinstance(entity.get("published"), bool):
        run["published"] = entity["published"]
    if isinstance(entity.get("name"), str) and entity["name"]:
        run["name"] = entity["name"]
    number = entity.get("runNumber")
    if isinstance(number, int) and not isinstance(number, bool) and number > 0:
        run["runNumber"] = number
    metrics = _decode(entity.get("metricsJson"), None)
    if metrics is not None:
        run["metrics"] = metrics
    final_metrics = _decode(entity.get("finalMetricsJson"), None)
    if final_metrics is not None:
        run["finalMetrics"] = final_metrics
    result_documents = _decode(entity.get("resultDocumentsJson"), None)
    if result_documents is not None:
        run["resultDocuments"] = result_documents
    return run


# ---------------------------------------------------------------------------
# jobtraining  (PartitionKey=job_id, RowKey="training")
# ---------------------------------------------------------------------------

def job_training_to_entity(
    job_id: str, last_run_id: str | None, completed: bool, updated_at: str | None
) -> dict[str, Any]:
    return {
        "PartitionKey": str(job_id),
        "RowKey": "training",
        "lastRunId": last_run_id,
        "completed": bool(completed),
        "updatedAt": updated_at,
    }


def job_training_from_entity(entity: dict[str, Any]) -> dict[str, Any]:
    return {
        "lastRunId": entity.get("lastRunId"),
        "completed": bool(entity.get("completed", False)),
        "updatedAt": entity.get("updatedAt"),
    }


# ---------------------------------------------------------------------------
# videos  (PartitionKey="videos", RowKey=filename)
# ---------------------------------------------------------------------------

def video_to_entity(
    filename: str,
    size_bytes: int | None,
    width: int | None,
    height: int | None,
    fps: float | None,
    frame_count: int | None,
    uploaded_at: str | None,
    job_ids: list[str] | None = None,
    status: str = "ready",
    job_id: str | None = None,
) -> dict[str, Any]:
    return {
        "PartitionKey": "videos",
        "RowKey": str(filename),
        "fileName": str(filename),
        "sizeBytes": size_bytes,
        "width": width,
        "height": height,
        "fps": fps,
        "frameCount": frame_count,
        "uploadedAt": uploaded_at,
        "jobIdsJson": _encode(job_ids or []),
        "status": status,
        # The job this video belongs to (the blob lives at
        # videos/{job_id}/{filename}). Absent on legacy rows.
        "jobId": str(job_id) if job_id else None,
    }


def video_from_entity(entity: dict[str, Any]) -> dict[str, Any]:
    return {
        "fileName": entity.get("fileName") or entity.get("RowKey"),
        "sizeBytes": entity.get("sizeBytes"),
        "width": entity.get("width"),
        "height": entity.get("height"),
        "fps": entity.get("fps"),
        "frameCount": entity.get("frameCount"),
        "uploadedAt": entity.get("uploadedAt"),
        "jobIds": _decode(entity.get("jobIdsJson"), []) or [],
        # Legacy rows have no status — treat as ready.
        "status": entity.get("status") or "ready",
        "jobId": entity.get("jobId") or None,
    }


# ---------------------------------------------------------------------------
# appcounters  (PartitionKey="counters", RowKey=name)
# ---------------------------------------------------------------------------

def counter_to_entity(name: str, value: int) -> dict[str, Any]:
    return {"PartitionKey": "counters", "RowKey": str(name), "next": int(value)}


def counter_from_entity(entity: dict[str, Any]) -> int:
    return int(entity.get("next", 0) or 0)


# ---------------------------------------------------------------------------
# users  (PartitionKey="users", RowKey=str(user_id))
# ---------------------------------------------------------------------------

def user_to_entity(user: "User") -> dict[str, Any]:
    """Serialize a ``User`` to a ``Users`` row."""
    return {
        "PartitionKey": "users",
        "RowKey": str(user.user_id),
        "displayName": str(user.display_name or ""),
        "email": user.email,
        "status": user.status,
        "createdAt": user.created_at,
        "updatedAt": user.updated_at,
        "lastLoginAt": user.last_login_at,
    }


def user_from_entity(entity: dict[str, Any]) -> "User":
    """Rebuild a ``User`` from a ``Users`` row."""
    return User(
        user_id=int(entity.get("RowKey", 0) or 0),
        display_name=str(entity.get("displayName", "") or ""),
        email=entity.get("email") or None,
        status=str(entity.get("status", "active") or "active"),
        created_at=entity.get("createdAt"),
        updated_at=entity.get("updatedAt"),
        last_login_at=entity.get("lastLoginAt"),
    )


# ---------------------------------------------------------------------------
# userIdentities  (PartitionKey=issuer-hash, RowKey=sub)
# ---------------------------------------------------------------------------

def _issuer_partition_key(issuer: str) -> str:
    """Bounded partition key for an issuer (first 8 hex of SHA-256).

    Keeps issuer lookups partition-local and avoids storing the full issuer
    URL in the PartitionKey (which has length/format constraints). The full
    issuer is kept in the ``issuer`` column for display/debugging.
    """
    return hashlib.sha256(issuer.encode("utf-8")).hexdigest()[:8]


def identity_to_entity(identity: "ExternalIdentity", user_id: int) -> dict[str, Any]:
    """Serialize an external-identity -> user mapping to a ``UserIdentities`` row."""
    stamp = _now_iso()
    return {
        "PartitionKey": _issuer_partition_key(identity.issuer),
        "RowKey": str(identity.subject),
        "issuer": str(identity.issuer),
        "provider": str(identity.provider or "entra"),
        "userId": int(user_id),
        "createdAt": stamp,
    }


def identity_from_entity(entity: dict[str, Any]) -> dict[str, Any]:
    """Rebuild the identity-mapping dict from a ``UserIdentities`` row."""
    return {
        "issuer": str(entity.get("issuer", "") or ""),
        "subject": str(entity.get("RowKey", "") or ""),
        "provider": str(entity.get("provider", "entra") or "entra"),
        "user_id": int(entity.get("userId", 0) or 0),
        "created_at": entity.get("createdAt"),
    }


__all__ = [
    "PropertyTooLargeError",
    "job_to_entity",
    "job_from_entity",
    "job_objects_count_from_entity",
    "job_summary_from_entity",
    "job_summary_to_columns",
    "SUMMARY_COLUMNS",
    "dataset_path_from_entity",
    "object_to_entity",
    "object_from_entity",
    "class_to_entity",
    "class_from_entity",
    "steps_to_entity",
    "steps_from_entity",
    "reannotation_to_entity",
    "reannotation_from_entity",
    "review_to_entity",
    "review_from_entity",
    "training_run_to_entity",
    "training_run_from_entity",
    "job_training_to_entity",
    "job_training_from_entity",
    "video_to_entity",
    "video_from_entity",
    "counter_to_entity",
    "counter_from_entity",
    "user_to_entity",
    "user_from_entity",
    "identity_to_entity",
    "identity_from_entity",
]
