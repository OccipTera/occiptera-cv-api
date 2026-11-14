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
import base64
import hashlib
import json
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from pydantic import Field
from pydantic.alias_generators import to_camel

from foundry_api.api.schemas import CamelModel, StrictRequest
from foundry_api.auth.access import require_job_access
from foundry_api.blob import keys as blob_keys
from foundry_api.blob.client import BlobStorageError
from foundry_api.config.tunables import get_tunables
from foundry_api.dependencies import (
    get_classes_service,
    get_current_user,
    get_job_service,
    get_objects_service,
    get_quality_service,
    get_steps_service,
    get_tracking_service,
)
from foundry_api.errors import STORAGE_UNAVAILABLE
from foundry_api.services.tracking_service import ACTIVE_JOB_STATUSES
from foundry_api.media_links import media_links
from foundry_api.models import TrackingJob, BoundingBox, ObjectTrack, Reanchor, User
from foundry_api.services.job_classes_service import ClassInUseError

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
    video_file: str | None = None
    thumbnail_url: str | None = None
    status: str
    created_at: str | None = None
    last_accessed_at: str | None = None
    draft: bool = False
    objects_count: int = 0
    review: dict[str, Any] | None = None
    live: dict[str, Any] | None = None


class JobList(CamelModel):
    items: list[JobCard]
    next_cursor: str | None = None
    total: int
    stats: dict[str, int] | None = None


class CreateJob(StrictRequest):
    classes: list[ClassIn] = Field(default_factory=list, max_length=MAX_CLASSES)


def _encode_cursor(page: int) -> str:
    return base64.urlsafe_b64encode(json.dumps({"p": page}).encode()).decode()


def _decode_cursor(cursor: str | None) -> int:
    if not cursor:
        return 1
    try:
        page = int(json.loads(base64.urlsafe_b64decode(cursor.encode()))["p"])
    except Exception as exc:  # noqa: BLE001 - any malformed cursor is the caller's error
        raise HTTPException(status_code=400, detail="Invalid cursor.") from exc
    if page < 1:
        raise HTTPException(status_code=400, detail="Invalid cursor.")
    return page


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
    limit: Annotated[int | None, Query(ge=1)] = None,
    cursor: str | None = None,
    user: User = Depends(get_current_user),
) -> JobList:
    """Cards for the Home and All-jobs lists, with live progress for running
    jobs and the account totals. Pass the returned ``nextCursor`` to continue."""
    if status not in LIST_STATUSES:
        raise HTTPException(status_code=400, detail=f"status must be one of: {', '.join(sorted(LIST_STATUSES))}.")
    t = get_tunables()
    limit = min(limit or t.jobs_page_default, t.jobs_page_max)
    page = _decode_cursor(cursor)
    job_service = get_job_service(request)
    jobs, total = await job_service.list_jobs_paged(
        page=page, limit=limit, status=status, search=search, user_id=user.user_id
    )
    active = [j.job_id for j in jobs if not j.draft and j.status in ACTIVE_JOB_STATUSES]
    container = request.app.state.container
    events = container.events
    snapshots = await events.progress_snapshots(active) if (active and events is not None) else {}
    items = []
    links = await media_links(container, [(j.job_id, j.video_file) for j in jobs], "thumbnail")
    for job in jobs:
        card = job.to_summary_dict()
        card["thumbnail_url"] = links.get(job.job_id)
        if job.job_id in active:
            snap = snapshots.get(job.job_id, {})
            card["live"] = {
                "percent": float(snap.get("percent", job.progress)),
                "stage": snap.get("stage") or ("queued" if job.status.value == "QUEUED" else "tracking"),
                "currentFrame": job.current_frame,
                "totalFrames": job.total_frames,
            }
        items.append(JobCard(**{to_camel(k): v for k, v in card.items()}))
    stats = await job_service.get_stats(user_id=user.user_id) if page == 1 else None
    return JobList(
        items=items, total=total, stats=stats,
        next_cursor=_encode_cursor(page + 1) if page * limit < total else None,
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
    if "dataset_path" in body.model_fields_set:
        await service.set_dataset_path(job_id, body.dataset_path)
    job = await service.get_job(job_id)
    response.headers["ETag"] = job_etag(job, await service.get_dataset_path(job_id))
    return JobCard(**{to_camel(k): v for k, v in job.to_summary_dict().items()})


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
    job: TrackingJob = Depends(require_job_access),
    user: User = Depends(get_current_user),
) -> DeleteResult:
    """Removes the job, its runs, logs and stored files. ``If-Match`` is
    optional here; when sent it must match."""
    if if_match is not None and not _etag_matches(
        if_match, job_etag(job, await get_job_service(request).get_dataset_path(job_id))
    ):
        raise HTTPException(status_code=412, detail="The job changed. Reload it and try again.")
    try:
        orphaned = await get_tracking_service(request).delete_job(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Job not found.")
    except RuntimeError as exc:
        if str(exc) == "training-active":
            raise HTTPException(
                status_code=409, detail="A training run for this job is still active. Stop it first."
            ) from exc
        raise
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

    async def classes() -> list[dict[str, Any]]:
        return await get_classes_service(request).list(job_id)

    async def objects() -> list[dict[str, Any]]:
        return [o.to_dict() for o in await get_objects_service(request).list(job_id)]

    async def workflow() -> dict[str, Any]:
        return await get_steps_service(request).get_steps(job_id) or {
            "maxReached": 0, "completed": {}, "status": {}, "updatedAt": None,
        }

    async def video() -> dict[str, Any] | None:
        if not job.video_file:
            return None
        row = await asyncio.to_thread(container.video_repo.get, blob_keys.normalize_video_id(job.video_file))
        if row is None:
            return {"fileName": job.video_file}
        return {
            "fileName": job.video_file,
            "width": row.get("width"),
            "height": row.get("height"),
            "fps": row.get("fps"),
            "frameCount": row.get("frameCount"),
            "sizeBytes": row.get("sizeBytes"),
        }

    async def media() -> dict[str, str] | None:
        if not job.video_file or container.blob_client is None:
            return None
        try:
            urls: dict[str, str] = {}
            for kind, key in (
                ("videoUrl", blob_keys.video_key(job_id, job.video_file)),
                ("thumbnailUrl", blob_keys.thumbnail_key(job_id, job.video_file)),
            ):
                urls[kind] = await asyncio.to_thread(
                    container.blob_client.generate_download_sas,
                    container.settings.blob.video_container,
                    key,
                )
            return urls
        except BlobStorageError as exc:
            raise HTTPException(status_code=503, detail=STORAGE_UNAVAILABLE) from exc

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
    results = dict(zip(parts.keys(), await asyncio.gather(*parts.values())))
    dataset_path = await get_job_service(request).get_dataset_path(job_id)
    response.headers["ETag"] = job_etag(job, dataset_path)
    if "classes" in results and "objects" in results:
        results["annotations_etag"] = annotations_etag(results["classes"], results["objects"])
    return JobWorkspace(job={**job.to_dict(), "datasetPath": dataset_path}, **results)


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------

def _validate_annotations(payload: AnnotationsReplace, final_class_ids: set[int] | None) -> None:
    ids = [o.object_id for o in payload.objects]
    if len(ids) != len(set(ids)):
        raise HTTPException(status_code=400, detail="Object ids must be unique.")
    if final_class_ids is not None:
        for obj in payload.objects:
            if obj.class_id not in final_class_ids:
                raise HTTPException(
                    status_code=400,
                    detail=f"Object {obj.object_id} references unknown class_id {obj.class_id}.",
                )
    for obj in payload.objects:
        box = obj.initial_bbox
        if box.x2 <= box.x1 or box.y2 <= box.y1:
            raise HTTPException(status_code=400, detail=f"Object {obj.object_id} has an empty bounding box.")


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


def annotations_etag(classes: list[dict[str, Any]], objects: list[Any]) -> str:
    """A weak validator over a job's classes and objects: it changes when either does."""
    payload = [
        sorted(classes, key=lambda c: str(c.get("id"))),
        sorted((o.to_dict() if hasattr(o, "to_dict") else o for o in objects), key=lambda o: o.get("object_id", 0)),
    ]
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:20]
    return f'W/"a-{digest}"'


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
    return AnnotationsView(classes=classes, objects=[o.to_dict() for o in objects])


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

    existing_classes = await classes_service.list(job_id)
    if if_match is None:
        raise HTTPException(status_code=428, detail="If-Match is required.")
    if not _etag_matches(if_match, annotations_etag(existing_classes, await objects_service.list(job_id))):
        raise HTTPException(status_code=412, detail="The annotations changed. Reload them and try again.")
    existing_ids = {str(c["id"]) for c in existing_classes}

    final_class_ids: set[int] | None = None
    class_updates: list[ClassIn] = []
    class_creates: list[ClassIn] = []
    class_deletes: list[str] = []
    if payload.classes is not None:
        keep: set[str] = set()
        for c in payload.classes:
            if c.id is not None and c.id in existing_ids:
                keep.add(c.id)
                class_updates.append(c)
            else:
                class_creates.append(c)
        class_deletes = sorted(existing_ids - keep)
        # Final ids = kept ids + ids that creation will assign. Newly created
        # classes without an explicit id take max+1, so objects can only
        # reference kept ids or explicit new ids in this request.
        final_class_ids = {int(i) for i in keep if i.lstrip("-").isdigit()}
        final_class_ids |= {int(c.id) for c in class_creates if c.id and c.id.lstrip("-").isdigit()}
    else:
        final_class_ids = {int(i) for i in existing_ids if i.lstrip("-").isdigit()}

    _validate_annotations(payload, final_class_ids)

    result = AnnotationsResult()
    for c in class_creates:
        await classes_service.create(job_id, c.model_dump(exclude_none=True))
        result.classes_created += 1
    for c in class_updates:
        await classes_service.update(job_id, c.id, {"name": c.name, "color": c.color})
        result.classes_updated += 1

    current = await objects_service.list(job_id)
    wanted_ids = {o.object_id for o in payload.objects}
    delete_ids = [o.object_id for o in current if o.object_id not in wanted_ids]
    written, _, deleted, any_mutation = await objects_service.sync(
        job_id, [_to_track(o) for o in payload.objects], [], delete_ids
    )
    result.objects_written = written
    result.objects_deleted = deleted

    for class_id in class_deletes:
        try:
            await classes_service.delete(job_id, class_id)
            result.classes_deleted += 1
        except ClassInUseError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    if any_mutation or result.classes_created or result.classes_updated or result.classes_deleted:
        from foundry_api.routes.tracking import _mark_modified_if_completed

        await _mark_modified_if_completed(job, job_id, request)
    response.headers["ETag"] = annotations_etag(await classes_service.list(job_id), await objects_service.list(job_id))
    return result
