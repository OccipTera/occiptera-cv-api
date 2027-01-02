"""``/api/v1/jobs`` — workspace aggregate read and atomic annotation save.

* ``GET /api/v1/jobs/{jobId}?include=...`` returns what opening a job used to
  need ~8 calls for: job, classes, objects, workflow steps, stored video
  metadata, a read URL for the media and the quality state.
* ``PUT /api/v1/jobs/{jobId}/annotations`` replaces a job's classes and objects
  in one validated request instead of N sequential per-object/class calls.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
from typing import Annotated, Any, Literal
from urllib.parse import quote

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from pydantic import Field
from pydantic.alias_generators import to_camel

from cvf_core.blob import keys as blob_keys
from cvf_core.blob.client import BlobRangeError, BlobStorageError
from cvf_core.domain.frame_table import FrameTable, FrameTableError
from cvf_core.domain.models import BoundingBox, ObjectTrack, Reanchor, TrackingJob, User
from cvf_core.domain.state_machine import RunState
from cvf_core.queue.messages import JobKind
from cvf_core.settings.tunables import get_tunables
from occiplab_api.activity import activity_for
from occiplab_api.api.pagination import decode_cursor, encode_cursor
from occiplab_api.api.schemas import CamelModel, StrictRequest
from occiplab_api.api.video_stream import video_response
from occiplab_api.application.annotations import (
    AnnotationsRejected,
    ClassSpec,
    ClassStillInUse,
    ObjectInRun,
    annotations_etag,
)
from occiplab_api.application.annotations import (
    replace_annotations as apply_annotations,
)
from occiplab_api.application.job_lock import JobBusy, job_write_lock
from occiplab_api.audit import audit
from occiplab_api.auth.access import require_job_access, require_video_access
from occiplab_api.config import MAX_BOX_VALUE
from occiplab_api.dependencies import (
    get_classes_service,
    get_current_user,
    get_job_service,
    get_objects_service,
    get_quality_service,
    get_tracking_service,
    get_training_service,
)
from occiplab_api.dispatch.runs import RunRecord, utcnow
from occiplab_api.draft_files import remove_object_masks
from occiplab_api.errors import STORAGE_UNAVAILABLE
from occiplab_api.naming import clean_name
from occiplab_api.progress import eta_seconds, overall_percent
from occiplab_api.services import playback_ticket
from occiplab_api.services.frame_table_service import FrameTableService, FrameTableState
from occiplab_api.services.job_summary import workflow_facts
from occiplab_api.services.playback_service import PlaybackCopyState, PlaybackService
from occiplab_api.services.tracking_service import ACTIVE_JOB_STATUSES
from occiplab_api.workflow import JOB_STEPS, derive_workflow

router = APIRouter(prefix="/api/v1/jobs", tags=["Jobs"])
logger = logging.getLogger(__name__)

ALLOWED_INCLUDES = frozenset({"classes", "objects", "workflow", "video", "media", "quality"})
MAX_CLASSES = 200
MAX_OBJECTS = 2000
# Far above the gzip table of the longest accepted video (about 0.2 MB for 105,000 uneven frames).
_FRAME_TABLE_MAX_BYTES = 16 * 1024 * 1024


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

class WorkspacePlayback(CamelModel):
    """The playback copy of the job's video: its state, and what the player needs to know about it."""

    state: PlaybackCopyState
    reason: str | None = None  # a stable code when the copy failed or was skipped
    height: int | None = None  # the copy's height, when one is planned or exists


class WorkspaceMedia(CamelModel):
    """Where the workspace reads the job's video and what it needs to map time to frames. API paths, not storage links."""

    video_url: str
    scrub_url: str | None = None
    # Present once the table is ready. Use it as given: its query changes with the video, so a cached table is not reused.
    frame_table_url: str | None = None
    # The size the video is shown at (rotation applied), which boxes are measured in.
    display_width: int | None = None
    display_height: int | None = None
    vfr: bool | None = None  # the frames do not all last the same time
    # ready: read frameTableUrl. pending: being built, read the workspace again. failed: there is none for this video.
    frame_table_state: FrameTableState
    # Whether the video has a playback copy: none not decided yet, pending being made, ready read it,
    # failed/skipped there is none for this video. Present whenever the job has a video.
    playback: WorkspacePlayback | None = None


class JobWorkspace(CamelModel):
    """Aggregate returned by ``GET /api/v1/jobs/{jobId}``."""

    job: dict[str, Any]
    classes: list[dict[str, Any]] | None = None
    objects: list[dict[str, Any]] | None = None
    workflow: dict[str, Any] | None = None
    video: dict[str, Any] | None = None
    media: WorkspaceMedia | None = None
    quality: dict[str, Any] | None = None
    # Present when both classes and objects were requested: send it as If-Match on PUT /annotations.
    annotations_etag: str | None = None


class ClassIn(StrictRequest):
    id: str | None = Field(default=None, max_length=32)
    name: str = Field(min_length=1, max_length=100)
    color: str = Field(default="#2563eb", max_length=32)


BoxValue = Annotated[float, Field(allow_inf_nan=False, ge=-MAX_BOX_VALUE, le=MAX_BOX_VALUE)]


class BoxIn(StrictRequest):
    x1: BoxValue
    y1: BoxValue
    x2: BoxValue
    y2: BoxValue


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


class CardPublished(CamelModel):
    """The newest version a job published, with the caller's own dataset it went to."""

    dataset_id: str
    dataset_name: str
    version_id: str
    version_number: int
    version_name: str | None = None
    # The job's draft differs from this version: it needs publishing again.
    changed_since: bool = False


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
    # Where the job stands, from the same rules as the job page's workflow: needs_video, needs_boxes, ready_to_track, tracking,
    # to_review, ready_to_publish or published. Missing while the job's summary has not been made yet.
    step: str | None = None
    flagged_pending: int | None = None
    published: CardPublished | None = None
    live: dict[str, Any] | None = None
    # What is running in the background for this job (tracking, training, ...); empty when nothing is.
    activity: list[dict[str, Any]] = Field(default_factory=list)


class JobList(CamelModel):
    items: list[JobCard]
    next_cursor: str | None = None
    total: int
    stats: dict[str, int] | None = None
    # How many of the jobs the search finds are at each step (every step is there, 0 included); they add up to the jobs the search finds.
    step_counts: dict[str, int] | None = None


class CreateJob(StrictRequest):
    classes: list[ClassIn] = Field(default_factory=list, max_length=MAX_CLASSES)
    name: str | None = Field(default=None, description="Optional job name, 1 to 80 characters once trimmed.")


def _summary_fields(summary: dict[str, Any] | None, datasets: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The card's step and newest version from the job row's summary. The dataset is shown only when it is one of the caller's own."""
    if summary is None:
        return {}
    fields: dict[str, Any] = {"step": summary["step"], "flagged_pending": summary["flaggedPending"]}
    dataset = datasets.get(summary["latestDatasetId"]) if summary["latestVersionId"] else None
    if dataset is not None:
        fields["published"] = {
            "dataset_id": dataset["datasetId"], "dataset_name": dataset["name"], "version_id": summary["latestVersionId"],
            "version_number": summary["latestVersionNumber"], "version_name": summary["latestVersionName"] or None,
            "changed_since": summary["changedSince"],
        }
    return fields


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
    step: Annotated[
        str | None,
        Query(description="Only the jobs at this step: needs_video, needs_boxes, ready_to_track, tracking, to_review, ready_to_publish or published"),
    ] = None,
    limit: Annotated[int | None, Query(ge=1, le=1000, description="Page size; capped by JOBS_PAGE_MAX")] = None,
    cursor: str | None = None,
    user: User = Depends(get_current_user),
) -> JobList:
    """Cards for the Home and All-jobs lists, with live progress for running
    jobs and the account totals. Pass the returned ``nextCursor`` to continue."""
    if status not in LIST_STATUSES:
        raise HTTPException(status_code=400, detail=f"status must be one of: {', '.join(sorted(LIST_STATUSES))}.")
    if step is not None and step not in JOB_STEPS:
        raise HTTPException(status_code=422, detail=f"step must be one of: {', '.join(JOB_STEPS)}.")
    t = get_tunables()
    limit = min(limit or t.jobs_page_default, t.jobs_page_max)
    page = decode_cursor(cursor)
    job_service = get_job_service(request)
    jobs, total, step_counts = await job_service.list_jobs_paged(
        page=page, limit=limit, status=status, search=search, user_id=user.user_id, step=step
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
    owned_datasets = {d["datasetId"]: d for d in await container.services["datasets"].list_for_user(user)} if jobs else {}
    items = []
    for job in jobs:
        card = {**job.to_summary_dict(), "name": job_service.display_name(job), "step": job_service.step_of(job), **_summary_fields(job_service.summary(job.job_id), owned_datasets)}
        # Not a storage link: the picture is fetched with the user's sign-in from the thumbnail route below.
        card["thumbnail_url"] = f"/api/v1/jobs/{job.job_id}/thumbnail" if job.video_file else None
        if job.job_id in active:
            snap = snapshots.get(job.job_id, {})
            run = tracking_runs.get(job.job_id)
            if run is not None:
                percent = overall_percent(run.state, run.stage, run.progress)
                stage = "queued" if run.state in (RunState.QUEUED, RunState.RETRYING) else run.stage or "tracking"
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
        items=items, total=total, stats=stats, step_counts=step_counts,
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
        200: {"content": {"video/mp4": {}}, "description": "The whole file, when it is no larger than one answer's cap."},
        206: {"description": "A byte range of the video, never more than the cap."},
        404: {"description": "No video for this job, or the ticket is invalid."},
        416: {"description": "The requested range is unsatisfiable."},
    },
)
async def get_video(
    job_id: str,
    request: Request,
    ticket: Annotated[str | None, Query(max_length=2048, description="A playback ticket from POST /video-ticket")] = None,
    range_header: Annotated[str | None, Header(alias="Range")] = None,
    if_range: Annotated[str | None, Header(alias="If-Range")] = None,
    job: TrackingJob = Depends(require_video_access),
) -> Response:
    """The video's bytes, for the owner only. The ``<video>`` element cannot
    send a bearer token, so it presents the short-lived ticket instead; the
    ticket names its user, whose ownership of the job is checked on every read.

    One request answers at most ``video_range_max_bytes`` (8 MiB by default): a missing or longer range
    (``bytes=N-``) is a 206 with the exact ``Content-Range``, and the player asks again as it goes. A 200 is sent
    only when the file fits. ``ETag``, ``Last-Modified`` and ``If-Range`` are supported.
    """
    container = request.app.state.container
    granted = getattr(request.state, "playback_ticket", None)  # set by require_video_access once verified
    if granted is None or not job.video_file or container.blob_client is None:
        raise HTTPException(status_code=404, detail="No video for this job.")
    key, media_type = blob_keys.video_key(job_id, job.video_file), _media_type_for(job.video_file)
    if granted.rendition == playback_ticket.RENDITION_PLAYBACK:
        # The copy's own key, re-checked on every read: the row must still say the copy is ready,
        # and the job's video must still be the ticket's video (require_video_access checked that).
        video_id = blob_keys.normalize_video_id(job.video_file)
        row = await asyncio.to_thread(container.video_repo.get, video_id)
        if (
            row is None
            or row.get("playbackState") != "ready"
            or row.get("playbackKey") != blob_keys.playback_copy_key(job_id, video_id)
        ):
            raise HTTPException(status_code=404, detail="No video for this job.")
        key, media_type = blob_keys.playback_copy_key(job_id, video_id), "video/mp4"
    return await video_response(
        container.blob_client, container.settings.blob.video_container, key,
        range_header=range_header, if_range=if_range, cap=get_tunables().video_range_max_bytes,
        media_type=media_type, max_age=granted.seconds_left(),
    )


@router.get(
    "/{job_id}/video/frames",
    operation_id="jobs_getFrameTable",
    summary="The video's frame table",
    response_class=Response,
    responses={
        200: {"content": {"application/json": {}}, "description": "The frame table, sent with Content-Encoding: gzip."},
        404: {"description": "No frame table for this video (code video.frame_table_missing)."},
    },
)
async def get_frame_table(
    job_id: str,
    request: Request,
    v: Annotated[str | None, Query(max_length=300, description="Cache key of the video, as in media.frameTableUrl")] = None,
    job: TrackingJob = Depends(require_job_access),
) -> Response:
    """The time of every frame of the job's video, for the owner only: gzip JSON
    ``{"v":1,"timescale","firstPts","count","runs":[[frames,ticks]],"keyframes","rotation"}``."""
    container = request.app.state.container
    missing = HTTPException(status_code=404, detail="No frame table for this video.")
    if not job.video_file or container.blob_client is None:
        raise missing
    blob = container.blob_client
    bucket = container.settings.blob.video_container
    key = blob_keys.frame_table_key(job_id, blob_keys.normalize_video_id(job.video_file))
    max_frames = get_tunables().media_max_frames

    def read() -> tuple[bytes, str] | None:
        # One storage read, bounded, and the table is checked before it is served.
        stream = blob.open_range_stream(bucket, key, 0, _FRAME_TABLE_MAX_BYTES)
        if stream.size > stream.length:
            return None
        data = b"".join(stream.chunks)
        FrameTable.from_bytes(data, max_frames=max_frames)
        return data, stream.etag

    try:
        found = await asyncio.to_thread(read)
    except (FileNotFoundError, BlobRangeError) as exc:
        raise missing from exc
    except FrameTableError as exc:
        logger.warning("The frame table of job %s is invalid: %s", job_id, exc)
        raise missing from exc
    except BlobStorageError as exc:
        raise HTTPException(status_code=503, detail=STORAGE_UNAVAILABLE) from exc
    if found is None:
        raise missing
    data, etag = found
    return Response(
        content=data,
        media_type="application/json",
        headers={
            "Content-Encoding": "gzip",
            "ETag": f'"{etag}"',
            "Cache-Control": "private, max-age=86400",
            "X-Content-Type-Options": "nosniff",
        },
    )


class VideoTicket(CamelModel):
    ticket: str
    expires_in: int
    rendition: str


class VideoTicketRequest(StrictRequest):
    """The optional body of POST /video-ticket: which rendition of the video the ticket reads."""

    rendition: Literal["source", "playback"] | None = None


@router.post(
    "/{job_id}/video-ticket",
    response_model=VideoTicket,
    operation_id="jobs_createVideoTicket",
    summary="A short-lived ticket for the video route",
)
async def create_video_ticket(
    job_id: str,
    request: Request,
    body: VideoTicketRequest | None = None,
    job: TrackingJob = Depends(require_job_access),
    user: User = Depends(get_current_user),
) -> VideoTicket:
    """A ticket that lets the ``<video>`` element (which cannot send a bearer
    token) read this job's video, as you, until it expires.

    ``{"rendition": "playback"}`` asks for the smaller playback copy; it is
    issued only while the copy is ready (409 ``video.playback_not_ready``
    otherwise). No body, or ``source``, reads the uploaded video as today.
    """
    if not job.video_file:
        raise HTTPException(status_code=404, detail="No video for this job.")
    rendition = (body.rendition if body is not None else None) or playback_ticket.RENDITION_SOURCE
    container = request.app.state.container
    if rendition == playback_ticket.RENDITION_PLAYBACK:
        video_id = blob_keys.normalize_video_id(job.video_file)
        row = await asyncio.to_thread(container.video_repo.get, video_id)
        if (
            row is None
            or row.get("playbackState") != "ready"
            or row.get("playbackKey") != blob_keys.playback_copy_key(job_id, video_id)
        ):
            raise HTTPException(status_code=409, detail="The playback copy of this video is not ready yet.")
    token = playback_ticket.issue(
        container.settings.video_ticket_secret, job_id, job.video_file, user.user_id, rendition=rendition
    )
    return VideoTicket(ticket=token, expires_in=playback_ticket.TICKET_TTL_SECONDS, rendition=rendition)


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
    name = None
    if "name" in body.model_fields_set and body.name is not None:
        name = clean_name(body.name)
        if not name:
            raise HTTPException(status_code=422, detail="Job name must be 1 to 80 characters.")
    container = request.app.state.container
    job_id = str(await asyncio.to_thread(container.counter_repo.allocate, "job_id", get_tunables().first_job_id))
    service = get_job_service(request)
    job = await service.upsert_job(job_id, draft=True, user_id=user.user_id)
    if name:
        job = await service.rename(job_id, name)
    classes = get_classes_service(request)
    for item in body.classes:
        await classes.create(job_id, item.model_dump(exclude_none=True))
    response.headers["Location"] = f"/api/v1/jobs/{job_id}"
    card = {**job.to_summary_dict(), "name": service.display_name(job)}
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
        runs = await get_training_service(request).list_runs(job_ids={job_id})
        objects = await objects_list()
        version_service = request.app.state.container.services["versions"]
        versions = await version_service.list(job_id)
        changed = await version_service.draft_changed_since(job_id) if any(v["state"] == "ready" for v in versions) else False
        facts = workflow_facts(job, objects, entry, versions, changed, tuple(str(r.get("status", "")).upper() for r in runs))
        result = derive_workflow(facts)
        summaries = container.services.get("job_summary")
        if summaries is not None:
            # The card's step comes from this same derivation: keep the job row's summary in step with what the page shows.
            await summaries.remember(job, facts, result, versions, changed)
        return result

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

    def playback_view(state: PlaybackCopyState, row: dict[str, Any] | None) -> WorkspacePlayback:
        """The playback copy's view: the copy's height only when one is planned or exists."""
        height: int | None = None
        display_height = (row or {}).get("displayHeight")
        if state in ("pending", "ready") and display_height is not None:
            height = min(get_tunables().playback_copy_max_height, int(display_height))
        return WorkspacePlayback(state=state, reason=(row or {}).get("playbackReason") or None, height=height)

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

    async def media() -> WorkspaceMedia | None:
        # API paths, not storage links: the bytes are read through the media
        # routes below with the owner's sign-in (or a short-lived ticket for
        # the video), so no storage address or signature reaches the browser.
        if not job.video_file:
            return None
        row = await video_row()
        state: FrameTableState
        try:
            # Queues the refresh that builds an older video's table, once.
            state = await FrameTableService(container).state_for(job, row)
            if row is not None and state != "pending":
                row = await asyncio.to_thread(container.video_repo.get, str(row["RowKey"])) or row
        except Exception:  # noqa: BLE001 - the workspace opens without it; the next read tries again
            logger.warning("Could not settle the frame table of job %s", job_id, exc_info=True)
            state = "pending"
        try:
            # Queues the playback copy the video's facts call for, once.
            playback_state = await PlaybackService(container).state_for(job, row)
            playback = playback_view(playback_state, row)
        except Exception:  # noqa: BLE001 - the workspace opens without it; the next read tries again
            logger.warning("Could not settle the playback copy of job %s", job_id, exc_info=True)
            playback = WorkspacePlayback(state="pending")
        facts = row or {}
        video_id = quote(blob_keys.normalize_video_id(job.video_file), safe="")
        return WorkspaceMedia(
            video_url=f"/api/v1/jobs/{job_id}/video",
            scrub_url=f"/api/v1/jobs/{job_id}/scrub" if scrub_layout(row) else None,
            frame_table_url=f"/api/v1/jobs/{job_id}/video/frames?v={video_id}" if state == "ready" else None,
            display_width=facts.get("displayWidth"),
            display_height=facts.get("displayHeight"),
            vfr=facts.get("vfr"),
            frame_table_state=state,
            playback=playback,
        )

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
