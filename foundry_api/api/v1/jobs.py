"""``/api/v1/jobs`` — workspace aggregate read and atomic annotation save.

Both replace chatty flows of the legacy routes (plan 05 §1.3):

* ``GET /api/v1/jobs/{jobId}?include=...`` returns what opening a job used to
  need ~8 calls for: job, classes, objects, workflow steps, stored video
  metadata, a read URL for the media and the quality state.
* ``PUT /api/v1/jobs/{jobId}/annotations`` replaces a job's classes and objects
  in one validated request instead of N sequential per-object/class calls.

The legacy routes stay until the new client ships.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import Field
from pydantic.alias_generators import to_camel

from foundry_api.activity import activity_for
from foundry_api.api.pagination import decode_cursor, encode_cursor
from foundry_api.api.schemas import CamelModel, StrictRequest
from foundry_api.application.annotations import (
    AnnotationsRejected,
    ClassSpec,
    ClassStillInUse,
    ObjectInRun,
    annotations_etag,
)
from foundry_api.application.annotations import (
    replace_annotations as apply_annotations,
)
from foundry_api.application.job_lock import JobBusy, job_write_lock
from foundry_api.audit import audit
from foundry_api.auth.access import require_job_access, require_video_access
from foundry_api.blob import keys as blob_keys
from foundry_api.blob.client import BlobStorageError
from foundry_api.config.tunables import get_tunables
from foundry_api.draft_files import remove_object_masks
from foundry_api.dependencies import (
    get_classes_service,
    get_current_user,
    get_job_service,
    get_objects_service,
    get_quality_service,
    get_tracking_service,
    get_training_service,
)
from foundry_api.dispatch.messages import JobKind
from foundry_api.dispatch.runs import RunRecord, utcnow
from foundry_api.errors import STORAGE_UNAVAILABLE
from foundry_api.models import BoundingBox, ObjectTrack, Reanchor, TrackingJob, User
from foundry_api.naming import clean_name
from foundry_api.progress import eta_seconds, overall_percent
from foundry_api.services import playback_ticket
from foundry_api.services.tracking_service import ACTIVE_JOB_STATUSES
from foundry_api.workflow import WorkflowFacts, derive_workflow

router = APIRouter(prefix="/api/v1/jobs", tags=["Jobs"])

ALLOWED_INCLUDES = frozenset({"classes", "objects", "workflow", "video", "media", "quality"})
MAX_CLASSES = 200
MAX_OBJECTS = 2000


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

class JobWorkspace(CamelModel):
    """Aggregate returned by ``GET /api/v1/jobs/{jobId}``."""

    job: dict[str, Any]
    classes: list[dict[str, Any]] | None = None
    objects: list[dict[str, Any]] | None = None
    workflow: dict[str, Any] | None = None
    video: dict[str, Any] | None = None
    media: dict[str, str] | None = None
    quality: dict[str, Any] | None = None
    # Present when both classes and objects were requested: send it as If-Match on PUT /annotations.
    annotations_etag: str | None = None


class ClassIn(StrictRequest):
    id: str | None = Field(default=None, max_length=32)
    name: str = Field(min_length=1, max_length=100)
    color: str = Field(default="#2563eb", max_length=32)


class BoxIn(StrictRequest):
    x1: float
    y1: float
    x2: float
    y2: float


class ReanchorIn(StrictRequest):
    frame: int = Field(ge=0)
    bbox: BoxIn


class ObjectIn(StrictRequest):
    object_id: int
    class_id: int
    class_name: str = Field(default="", max_length=100)
    start_frame: int = Field(default=0, ge=0)
    start_time: float | None = None
    initial_bbox: BoxIn
    reanchors: list[ReanchorIn] = Field(default_factory=list, max_length=500)


class AnnotationsReplace(StrictRequest):
    """Full desired state. ``classes`` omitted = leave the classes untouched."""

    classes: list[ClassIn] | None = Field(default=None, max_length=MAX_CLASSES)
    objects: list[ObjectIn] = Field(max_length=MAX_OBJECTS)


class AnnotationsResult(CamelModel):
    classes_created: int = 0
    classes_updated: int = 0
    classes_deleted: int = 0
    objects_written: int = 0
    objects_deleted: int = 0


# --------------------------------------------------------------------------
# Queries
# --------------------------------------------------------------------------

def _parse_include(raw: str | None) -> set[str]:
    if not raw:
        return set()
    wanted = {part.strip() for part in raw.split(",") if part.strip()}
    unknown = wanted - ALLOWED_INCLUDES
    if unknown:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown include value(s): {', '.join(sorted(unknown))}. "
            f"Allowed: {', '.join(sorted(ALLOWED_INCLUDES))}.",
        )
    return wanted


# --------------------------------------------------------------------------
# List and create
# --------------------------------------------------------------------------

LIST_STATUSES = frozenset({"all", "draft", "completed", "progress", "failed", "cancelled"})


class JobCard(CamelModel):
    job_id: str
    # What people call the job (made from its video's file name, renamable).
    name: str = ""
    video_file: str | None = None
    thumbnail_url: str | None = None
    status: str
    created_at: str | None = None
    last_accessed_at: str | None = None
    draft: bool = False
    objects_count: int = 0
    review: dict[str, Any] | None = None
    live: dict[str, Any] | None = None
    # What is running in the background for this job (tracking, training, ...); empty when nothing is.
    activity: list[dict[str, Any]] = Field(default_factory=list)


class JobList(CamelModel):
    items: list[JobCard]
    next_cursor: str | None = None
    total: int
    stats: dict[str, int] | None = None


class CreateJob(StrictRequest):
    classes: list[ClassIn] = Field(default_factory=list, max_length=MAX_CLASSES)


@router.get(
    "",
    response_model=JobList,
    response_model_exclude_none=True,
    operation_id="jobs_list",
    summary="List your jobs, most recently opened first",
)
async def list_jobs(
    request: Request,
    status: Annotated[str, Query(description="all, draft, completed, progress, failed or cancelled")] = "all",
    search: Annotated[str, Query(max_length=100)] = "",
    limit: Annotated[int | None, Query(ge=1, le=1000, description="Page size; capped by JOBS_PAGE_MAX")] = None,
    cursor: str | None = None,
    user: User = Depends(get_current_user),
) -> JobList:
    """Cards for the Home and All-jobs lists, with live progress for running
    jobs and the account totals. Pass the returned ``nextCursor`` to continue."""
    if status not in LIST_STATUSES:
        raise HTTPException(status_code=400, detail=f"status must be one of: {', '.join(sorted(LIST_STATUSES))}.")
    t = get_tunables()
    limit = min(limit or t.jobs_page_default, t.jobs_page_max)
    page = decode_cursor(cursor)
    job_service = get_job_service(request)
    jobs, total = await job_service.list_jobs_paged(
        page=page, limit=limit, status=status, search=search, user_id=user.user_id
    )
    await job_service.ensure_names(jobs)
    active = [j.job_id for j in jobs if not j.draft and j.status in ACTIVE_JOB_STATUSES]
    container = request.app.state.container
    events = container.events
    snapshots = await events.progress_snapshots(active) if (active and events is not None) else {}
    runs_service = container.services.get("runs")
    active_runs = await runs_service.list_active_runs(user.user_id) if runs_service is not None else []
    running = activity_for(active_runs)
    # The card's live bar is the tracking bar: derive it from the job's active
    # tracking run record (the single source of truth, Q27), not a stage-local
    # number. A job with no tracking run falls back to the snapshot/job value.
    tracking_runs: dict[str, RunRecord] = {}
    for run in active_runs:
        if run.kind is JobKind.TRACKING_RUN and run.job_id not in tracking_runs:
            tracking_runs[run.job_id] = run
    items = []
    for job in jobs:
        card = {**job.to_summary_dict(), "name": job_service.display_name(job)}
        # Not a storage link: the picture is fetched with the user's sign-in from the thumbnail route below.
        card["thumbnail_url"] = f"/api/v1/jobs/{job.job_id}/thumbnail" if job.video_file else None
        if job.job_id in active:
            snap = snapshots.get(job.job_id, {})
            run = tracking_runs.get(job.job_id)
            if run is not None:
                percent = overall_percent(run.state, run.stage, run.progress)
                stage = run.stage or "tracking"
            else:
                percent = float(snap.get("percent", job.progress))
                stage = snap.get("stage") or ("queued" if job.status.value == "QUEUED" else "tracking")
            # The worker's own recent-rate ETA, gated so it is hidden until the
            # run is RUNNING, past its first seconds, and far enough along for
            # the rate to be trustworthy (Q27).
            eta = None
            if run is not None and snap.get("etaSeconds") is not None:
                try:
                    worker_eta = float(snap["etaSeconds"])
                except (TypeError, ValueError):
                    worker_eta = None
                elapsed = (utcnow() - run.started_at).total_seconds() if run.started_at else 0.0
                eta = eta_seconds(run.state, percent, worker_eta, elapsed)
            card["live"] = {
                "percent": percent,
                "stage": stage,
                "currentFrame": job.current_frame,
                "totalFrames": job.total_frames,
                **({"etaSeconds": eta} if eta is not None else {}),
            }
        card["activity"] = [{k: v for k, v in a.items() if k != "jobId"} for a in running if a["jobId"] == job.job_id]
        items.append(JobCard(**{to_camel(k): v for k, v in card.items()}))
    stats = await job_service.get_stats(user_id=user.user_id) if page == 1 else None
    return JobList(
        items=items, total=total, stats=stats,
        next_cursor=encode_cursor(page + 1) if page * limit < total else None,
    )


@router.get(
    "/{job_id}/thumbnail",
    operation_id="jobs_getThumbnail",
    summary="The job's first-frame picture",
    response_class=Response,
    responses={200: {"content": {"image/jpeg": {}}}, 404: {"description": "No picture for this job."}},
)
async def get_thumbnail(job_id: str, request: Request, job: TrackingJob = Depends(require_job_access)) -> Response:
    """The picture's bytes, for the owner only. It is not a storage link: nobody without a valid sign-in can open it."""
    container = request.app.state.container
    if not job.video_file or container.blob_client is None:
        raise HTTPException(status_code=404, detail="No picture for this job.")
    bucket = container.settings.blob.video_container
    key = blob_keys.thumbnail_key(job_id, job.video_file)
    try:
        if await asyncio.to_thread(container.blob_client.get_size, bucket, key) is None:
            raise HTTPException(status_code=404, detail="No picture for this job.")
        content = await asyncio.to_thread(container.blob_client.download_bytes, bucket, key)
    except BlobStorageError as exc:
        raise HTTPException(status_code=503, detail=STORAGE_UNAVAILABLE) from exc
    return Response(
        content=content,
        media_type="image/jpeg",
        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, max-age=300"},
    )


# --------------------------------------------------------------------------
# Media: the video and its timeline sprite, streamed through the API (Q26)
# --------------------------------------------------------------------------

_MEDIA_CHUNK = 1024 * 1024


def _parse_range(range_header: str | None, total: int) -> tuple[int, int] | None:
    """``(start, end)`` half-open for a satisfiable ``bytes=a-b`` range.

    ``None`` means the whole file. Raises 416 for an unsatisfiable range.
    """
    if not range_header or not range_header.startswith("bytes="):
        return None
    spec = range_header[6:].split(",")[0].strip()
    if "-" not in spec:
        raise HTTPException(status_code=416, headers={"Content-Range": f"bytes */{total}"})
    start_raw, _, end_raw = spec.partition("-")
    if start_raw == "":  # suffix range: the last N bytes
        if not end_raw.isdigit() or int(end_raw) == 0:
            raise HTTPException(status_code=416, headers={"Content-Range": f"bytes */{total}"})
        start, end = max(0, total - int(end_raw)), total
    else:
        if not start_raw.isdigit():
            raise HTTPException(status_code=416, headers={"Content-Range": f"bytes */{total}"})
        start = int(start_raw)
        # HTTP ranges are inclusive: bytes=100-199 is 100 bytes.
        end = int(end_raw) + 1 if end_raw.isdigit() and end_raw != "" else total
        end = min(end, total)
    if start >= total or start >= end:
        raise HTTPException(status_code=416, headers={"Content-Range": f"bytes */{total}"})
    return start, end


def _media_type_for(video_file: str) -> str:
    extension = os.path.splitext(video_file)[1].lower()
    return {
        ".mp4": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime",
        ".m4v": "video/mp4", ".avi": "video/x-msvideo", ".mkv": "video/x-matroska",
    }.get(extension, "application/octet-stream")


@router.get(
    "/{job_id}/video",
    operation_id="jobs_getVideo",
    summary="The job's video (HTTP Range supported)",
    response_class=Response,
    responses={
        200: {"content": {"video/mp4": {}}},
        206: {"description": "A byte range of the video."},
        404: {"description": "No video for this job, or the ticket is invalid."},
        416: {"description": "The requested range is unsatisfiable."},
    },
)
async def get_video(
    job_id: str,
    request: Request,
    ticket: Annotated[str | None, Query(description="A playback ticket from POST /video-ticket")] = None,
    job: TrackingJob = Depends(require_video_access),
) -> Response:
    """The video's bytes, for the owner only. The ``<video>`` element cannot
    send a bearer token, so it presents the short-lived ticket instead; the
    ownership check runs either way, so a ticket for a foreign job is a 404.

    Streams in chunks (200 for the whole file, 206 for a range) — the file is
    never read into memory at once.
    """
    container = request.app.state.container
    if not job.video_file or container.blob_client is None:
        raise HTTPException(status_code=404, detail="No video for this job.")
    if not playback_ticket.verify(
        container.settings.video_ticket_secret, ticket or "", job_id, job.video_file
    ):
        raise HTTPException(status_code=404, detail="No video for this job.")
    bucket = container.settings.blob.video_container
    key = blob_keys.video_key(job_id, job.video_file)
    try:
        size = await asyncio.to_thread(container.blob_client.get_size, bucket, key)
        if size is None:
            raise HTTPException(status_code=404, detail="No video for this job.")
        range_ = _parse_range(request.headers.get("range"), size)
    except BlobStorageError as exc:
        raise HTTPException(status_code=503, detail=STORAGE_UNAVAILABLE) from exc

    media_type = _media_type_for(job.video_file)

    async def stream() -> Any:
        start, end = range_ or (0, size)
        offset = start
        remaining = end - offset
        while remaining > 0:
            length = min(_MEDIA_CHUNK, remaining)
            chunk = await asyncio.to_thread(container.blob_client.download_range, bucket, key, offset, length)
            remaining -= len(chunk)
            offset += len(chunk)
            if not chunk:
                break
            yield chunk

    headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "private, max-age=1800",  # the link carries a session-long ticket: coming back to the page reuses what was fetched
        "X-Content-Type-Options": "nosniff",
    }
    if range_ is None:
        headers["Content-Length"] = str(size)
        return StreamingResponse(stream(), media_type=media_type, status_code=200, headers=headers)
    start, end = range_
    headers["Content-Range"] = f"bytes {start}-{end - 1}/{size}"
    headers["Content-Length"] = str(end - start)
    return StreamingResponse(stream(), media_type=media_type, status_code=206, headers=headers)


class VideoTicket(CamelModel):
    ticket: str
    expires_in: int


@router.post(
    "/{job_id}/video-ticket",
    response_model=VideoTicket,
    operation_id="jobs_createVideoTicket",
    summary="A short-lived ticket for the video route",
)
async def create_video_ticket(
    job_id: str,
    request: Request,
    job: TrackingJob = Depends(require_job_access),
) -> VideoTicket:
    """A ticket that lets the ``<video>`` element (which cannot send a bearer
    token) read this job's video for a few seconds."""
    if not job.video_file:
        raise HTTPException(status_code=404, detail="No video for this job.")
    container = request.app.state.container
    token = playback_ticket.issue(container.settings.video_ticket_secret, job_id, job.video_file)
    return VideoTicket(ticket=token, expires_in=playback_ticket.TICKET_TTL_SECONDS)


@router.get(
    "/{job_id}/scrub",
    operation_id="jobs_getScrub",
    summary="The job's timeline preview sprite",
    response_class=Response,
    responses={200: {"content": {"image/jpeg": {}}}, 404: {"description": "No sprite for this job."}},
)
async def get_scrub(job_id: str, request: Request, job: TrackingJob = Depends(require_job_access)) -> Response:
    """The sprite's bytes, for the owner only (fetched with the sign-in, like
    the thumbnail). It is not a storage link."""
    container = request.app.state.container
    if not job.video_file or container.blob_client is None:
        raise HTTPException(status_code=404, detail="No sprite for this job.")
    bucket = container.settings.blob.video_container
    key = blob_keys.scrub_key(job_id, job.video_file)
    try:
        if await asyncio.to_thread(container.blob_client.get_size, bucket, key) is None:
            raise HTTPException(status_code=404, detail="No sprite for this job.")
        content = await asyncio.to_thread(container.blob_client.download_bytes, bucket, key)
    except BlobStorageError as exc:
        raise HTTPException(status_code=503, detail=STORAGE_UNAVAILABLE) from exc
    return Response(
        content=content,
        media_type="image/jpeg",
        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, max-age=300"},
    )


@router.post(
    "",
    status_code=201,
    response_model=JobCard,
    operation_id="jobs_create",
    summary="Create a draft job",
)
async def create_job(
    body: CreateJob, request: Request, response: Response,
    user: User = Depends(get_current_user),
) -> JobCard:
    """Creates an empty draft owned by you, with the given classes, in one call
    (instead of reserving an id, saving the draft and adding each class)."""
    container = request.app.state.container
    job_id = str(await asyncio.to_thread(container.counter_repo.allocate, "job_id", get_tunables().first_job_id))
    job = await get_job_service(request).upsert_job(job_id, draft=True, user_id=user.user_id)
    classes = get_classes_service(request)
    for item in body.classes:
        await classes.create(job_id, item.model_dump(exclude_none=True))
    response.headers["Location"] = f"/api/v1/jobs/{job_id}"
    card = job.to_summary_dict()
    return JobCard(**{to_camel(k): v for k, v in card.items()})


# --------------------------------------------------------------------------
# Versioning, update and delete
# --------------------------------------------------------------------------

def job_etag(job, dataset_path: str | None) -> str:
    """A weak validator that changes whenever the job (or its dataset choice) does."""
    digest = hashlib.sha256(
        json.dumps([job.to_dict(), dataset_path], sort_keys=True, default=str).encode()
    ).hexdigest()[:20]
    return f'W/"{digest}"'


def _etag_matches(header: str, current: str) -> bool:
    wanted = {part.strip() for part in header.split(",")}
    return "*" in wanted or current in wanted or current.removeprefix("W/") in wanted


class PatchJob(StrictRequest):
    """Fields that can change on an existing job. Omitted fields are left alone."""

    dataset_path: str | None = Field(default=None, max_length=500)
    name: str | None = Field(default=None, description="1 to 80 characters once trimmed.")


@router.patch(
    "/{job_id}",
    response_model=JobCard,
    response_model_exclude_none=True,
    operation_id="jobs_update",
    summary="Update a job",
    responses={412: {"description": "The job changed since it was read."},
               428: {"description": "If-Match is required."}},
)
async def update_job(
    job_id: str, body: PatchJob, request: Request, response: Response,
    if_match: Annotated[str | None, Header(alias="If-Match")] = None,
    job: TrackingJob = Depends(require_job_access),
    user: User = Depends(get_current_user),
) -> JobCard:
    """Send the ``ETag`` from ``GET /api/v1/jobs/{jobId}`` as ``If-Match``; a
    write based on an out-of-date read is refused with ``412``."""
    service = get_job_service(request)
    if if_match is None:
        raise HTTPException(status_code=428, detail="If-Match is required.")
    if not _etag_matches(if_match, job_etag(job, await service.get_dataset_path(job_id))):
        raise HTTPException(status_code=412, detail="The job changed. Reload it and try again.")
    if "name" in body.model_fields_set:
        cleaned = clean_name(body.name)
        if not cleaned:
            raise HTTPException(status_code=422, detail="Job name must be 1 to 80 characters.")
        await service.rename(job_id, cleaned)
    if "dataset_path" in body.model_fields_set:
        await service.set_dataset_path(job_id, body.dataset_path)
    job = await service.get_job(job_id)
    await service.ensure_names([job])
    response.headers["ETag"] = job_etag(job, await service.get_dataset_path(job_id))
    return JobCard(**{to_camel(k): v for k, v in {**job.to_summary_dict(), "name": service.display_name(job)}.items()})


class DeleteResult(CamelModel):
    orphaned_artifacts: list[str] = Field(default_factory=list)


@router.delete(
    "/{job_id}",
    response_model=DeleteResult,
    operation_id="jobs_delete",
    summary="Delete a job and all of its data",
    responses={409: {"description": "A training run is still active."}},
)
async def delete_job(
    job_id: str, request: Request,
    if_match: Annotated[str | None, Header(alias="If-Match")] = None,
    keep_published: Annotated[bool, Query(alias="keepPublished", description="Keep the datasets and models published from this job")] = True,
    job: TrackingJob = Depends(require_job_access),
    user: User = Depends(get_current_user),
) -> DeleteResult:
    """Removes the job, its logs and stored files. Its published datasets, models and exports stay (with a copy of the
    source video) unless ``keepPublished=false``. ``If-Match`` is optional here; when sent it must match."""
    if if_match is not None and not _etag_matches(
        if_match, job_etag(job, await get_job_service(request).get_dataset_path(job_id))
    ):
        raise HTTPException(status_code=412, detail="The job changed. Reload it and try again.")
    try:
        orphaned = await get_tracking_service(request).delete_job(job_id, keep_published)
    except KeyError:
        raise HTTPException(status_code=404, detail="Job not found.")
    except RuntimeError as exc:
        if str(exc) == "training-active":
            raise HTTPException(
                status_code=409, detail="A training run for this job is still active. Stop it first."
            ) from exc
        raise
    audit("job.deleted", user=user.user_id, job=job_id)
    return DeleteResult(orphaned_artifacts=list(orphaned or []))


@router.get(
    "/{job_id}",
    response_model=JobWorkspace,
    response_model_exclude_none=True,
    operation_id="jobs_get",
    summary="Get a job, optionally with its workspace data",
)
async def get_job(
    job_id: str,
    request: Request,
    response: Response,
    include: Annotated[str | None, Query(description="Comma-separated: " + ", ".join(sorted(ALLOWED_INCLUDES)))] = None,
    job: TrackingJob = Depends(require_job_access),
    user: User = Depends(get_current_user),
) -> JobWorkspace:
    """Return the job plus any requested parts in a single round-trip.

    Read-only: unlike the legacy open flow this does not record the access
    (use the dedicated access command) and never decodes or stages the video —
    video metadata is the value stored at upload time.
    """
    wanted = _parse_include(include)
    container = request.app.state.container
    # The name is made before anything hashes the job, so the ETag the page reads is the one a later change compares against.
    await get_job_service(request).ensure_names([job])

    # The objects list is read at most once per request, however many parts
    # (objects, workflow) ask for it.
    objects_rows: dict[str, Any] = {}

    async def objects_list() -> list:
        # Share one read between parts that run at the same time: cache the running read itself, not its result,
        # or a second caller arriving before the first finishes would start another.
        if "task" not in objects_rows:
            objects_rows["task"] = asyncio.ensure_future(get_objects_service(request).list(job_id))
        return await objects_rows["task"]

    async def classes() -> list[dict[str, Any]]:
        return await get_classes_service(request).list(job_id)

    async def objects() -> list[dict[str, Any]]:
        return [o.to_view() for o in await objects_list()]

    async def workflow() -> dict[str, Any]:
        entry = await get_quality_service(request).get_reannotation(job_id)
        issues = (entry or {}).get("issues") or []
        runs = await get_training_service(request).list_runs(job_ids={job_id})
        objects = await objects_list()
        version_service = request.app.state.container.services["versions"]
        versions = await version_service.list(job_id)
        changed = await version_service.draft_changed_since(job_id) if any(v["state"] == "ready" for v in versions) else False
        return derive_workflow(WorkflowFacts(
            has_video=bool(job.video_file),
            object_states=tuple(o.track_state for o in objects),
            job_status=job.status.value,
            is_draft=bool(job.draft),
            quality_checked=entry is not None,
            flagged_pending=sum(1 for i in issues if i.get("status", "pending") == "pending"),
            version_count=sum(1 for v in versions if v["state"] == "ready"),
            draft_changed_since_version=changed,
            training_statuses=tuple(str(r.get("status", "")).upper() for r in runs),
        ))

    video_rows: dict[str, Any] = {}

    def video_row():
        """The video's table row, read once however many parts of the workspace ask for it."""
        if "task" not in video_rows:
            video_rows["task"] = asyncio.ensure_future(asyncio.to_thread(
                container.video_repo.get, blob_keys.normalize_video_id(job.video_file)))
        return video_rows["task"]

    def scrub_layout(row: dict[str, Any] | None) -> dict[str, Any] | None:
        """How the timeline preview sprite is laid out, if the media check made one."""
        try:
            layout = json.loads((row or {}).get("scrub") or "null")
        except (TypeError, ValueError):
            return None
        return layout if isinstance(layout, dict) else None

    async def video() -> dict[str, Any] | None:
        if not job.video_file:
            return None
        row = await video_row()
        if row is None:
            return {"fileName": job.video_file}
        result = {
            "fileName": job.video_file,
            "width": row.get("width"),
            "height": row.get("height"),
            "fps": row.get("fps"),
            "frameCount": row.get("frameCount"),
            "sizeBytes": row.get("sizeBytes"),
        }
        layout = scrub_layout(row)
        if layout:
            result["scrub"] = layout
        return result

    async def media() -> dict[str, str] | None:
        # API paths, not storage links: the bytes are read through the media
        # routes below with the owner's sign-in (or a short-lived ticket for
        # the video), so no storage address or signature reaches the browser.
        if not job.video_file:
            return None
        urls: dict[str, str] = {"videoUrl": f"/api/v1/jobs/{job_id}/video"}
        if scrub_layout(await video_row()):
            urls["scrubUrl"] = f"/api/v1/jobs/{job_id}/scrub"
        return urls

    async def quality() -> dict[str, Any]:
        entry = await get_quality_service(request).get_reannotation(job_id)
        if entry is None:
            return {"summary": None, "issues": []}
        return {"summary": entry.get("summary"), "issues": entry.get("issues", [])}

    parts = {
        name: fn()
        for name, fn in (
            ("classes", classes), ("objects", objects), ("workflow", workflow),
            ("video", video), ("media", media), ("quality", quality),
        )
        if name in wanted
    }
    results: dict[str, Any] = dict(zip(parts.keys(), await asyncio.gather(*parts.values())))
    dataset_path = await get_job_service(request).get_dataset_path(job_id)
    response.headers["ETag"] = job_etag(job, dataset_path)
    if "classes" in results and "objects" in results:
        # From the stored objects, the way the annotations endpoints do: the workspace shows them in the view shape, which hashes differently,
        # and a save sent with that tag would be refused as "someone else changed this job".
        results["annotations_etag"] = annotations_etag(results["classes"], await objects_list())
    job_service = get_job_service(request)
    return JobWorkspace(job={**job.to_dict(), "name": job_service.display_name(job), "datasetPath": dataset_path}, **results)


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------

def _to_track(obj: ObjectIn) -> ObjectTrack:
    return ObjectTrack(
        object_id=obj.object_id,
        class_id=obj.class_id,
        class_name=obj.class_name,
        start_frame=obj.start_frame,
        start_time=obj.start_time,
        initial_bbox=BoundingBox.from_dict(obj.initial_bbox.model_dump()),
        reanchors=[Reanchor.from_dict(r.model_dump()) for r in obj.reanchors],
    )


class AnnotationsView(CamelModel):
    classes: list[dict[str, Any]]
    objects: list[dict[str, Any]]


@router.get(
    "/{job_id}/annotations",
    response_model=AnnotationsView,
    operation_id="annotations_get",
    summary="Get a job's classes and objects",
)
async def get_annotations(
    job_id: str,
    request: Request,
    response: Response,
    job: TrackingJob = Depends(require_job_access),
    user: User = Depends(get_current_user),
) -> AnnotationsView:
    """The classes and objects with an ``ETag``; send it as ``If-Match`` when replacing them."""
    classes = await get_classes_service(request).list(job_id)
    objects = await get_objects_service(request).list(job_id)
    response.headers["ETag"] = annotations_etag(classes, objects)
    return AnnotationsView(classes=classes, objects=[o.to_view() for o in objects])


@router.put(
    "/{job_id}/annotations",
    response_model=AnnotationsResult,
    operation_id="annotations_replace",
    summary="Replace a job's classes and objects",
    responses={412: {"description": "The annotations changed since they were read."},
               428: {"description": "If-Match is required."}},
)
async def replace_annotations(
    job_id: str,
    payload: AnnotationsReplace,
    request: Request,
    response: Response,
    if_match: Annotated[str | None, Header(alias="If-Match")] = None,
    job: TrackingJob = Depends(require_job_access),
    user: User = Depends(get_current_user),
) -> AnnotationsResult:
    """Make the job's objects (and classes, when supplied) match the body.

    The whole body is validated before anything is written, so a bad request
    changes nothing. Objects missing from the body are deleted; classes are
    matched by ``id`` (new ones get the next free id). Returns 409 if a class
    to be removed is still used by a remaining object.

    Send the ``ETag`` from ``GET /api/v1/jobs/{jobId}/annotations`` as ``If-Match``:
    a save based on an out-of-date read (someone else changed the annotations) is
    refused with ``412`` instead of silently overwriting their work. The response
    carries the new ``ETag``.
    """
    classes_service = get_classes_service(request)
    objects_service = get_objects_service(request)

    if if_match is None:
        raise HTTPException(status_code=428, detail="If-Match is required.")
    container = request.app.state.container
    try:
        # The check and the writes happen under one lock, so two saves cannot both pass the check.
        async with job_write_lock(container.blob_client, get_tunables().job_requests_container, job_id):
            current = annotations_etag(await classes_service.list(job_id), await objects_service.list(job_id))
            if not _etag_matches(if_match, current):
                raise HTTPException(status_code=412, detail="The annotations changed. Reload them and try again.")
            try:
                outcome = await apply_annotations(
                    job_id,
                    None if payload.classes is None else [ClassSpec(c.id, c.name, c.color) for c in payload.classes],
                    [_to_track(o) for o in payload.objects],
                    classes_service=classes_service,
                    objects_service=objects_service,
                )
            except (ClassStillInUse, ObjectInRun) as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except AnnotationsRejected as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            for object_id in outcome.deleted_object_ids:
                await asyncio.to_thread(
                    remove_object_masks, container.blob_client, container.settings.blob.dataset_container, job_id, object_id
                )
            response.headers["ETag"] = annotations_etag(
                await classes_service.list(job_id), await objects_service.list(job_id)
            )
    except JobBusy as exc:
        raise HTTPException(status_code=429, detail="Another save of this job is in progress; try again.") from exc
    return AnnotationsResult(
        classes_created=outcome.classes_created, classes_updated=outcome.classes_updated,
        classes_deleted=outcome.classes_deleted, objects_written=outcome.objects_written,
        objects_deleted=outcome.objects_deleted,
    )
