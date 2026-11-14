"""Tracking routes (thin): validate -> service -> response.

All job state lives in the Azure Table ``trackingjobs`` (via ``JobService``).
Run orchestration (worker file, watchdog, log curation, auto quality check)
lives in ``TrackingService``. The ephemeral log stream stays in-memory.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from pydantic import BaseModel

from foundry_api.background import spawn
from foundry_api.media_links import media_links
from foundry_api.idempotency import IdempotencyStore, fingerprint, validate_key
from foundry_api.dispatch.service import RunConflict, RunLimitReached
from foundry_api.config.tunables import get_tunables
from foundry_api.services.tracking_service import ACTIVE_JOB_STATUSES
from foundry_api.errors import STORAGE_UNAVAILABLE, payload_error
from foundry_api.auth.ownership import ensure_job_owner, user_owns_job
from foundry_api.blob import keys as blob_keys
from foundry_api.blob.client import BlobStorageError
from foundry_api.dependencies import (
    get_classes_service,
    get_current_user,
    get_job_service,
    get_objects_service,
    get_steps_service,
    get_tracking_service,
    get_video_service,
)
from foundry_api.models import (
    WORKFLOW_STEP_NAMES,
    BoundingBox,
    ObjectTrack,
    TrackingJob,
    TrackingJobStatus,
    User,
    _parse_job_classes,
)

router = APIRouter()

FIRST_JOB_ID = get_tunables().first_job_id


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class JobMetaUpdate(BaseModel):
    """Slim job autosave (D4): objects/classes/boxes are no longer part of the
    body. Objects and classes have their own endpoints; drawn seed boxes are
    fully derivable from the objects table, so they are never a separate write."""

    video_file: str | None = None
    output_dir: str | None = None
    draft: bool | None = None


class ReanchorRequest(BaseModel):
    objectId: int
    startFrame: int
    bbox: dict[str, float]


class JobStepsUpdate(BaseModel):
    maxReached: int
    completedSteps: list[int] | None = None


class JobObjectCreate(BaseModel):
    """Body for POST /jobs/{id}/objects (one object at a time)."""

    object_id: int
    class_id: int
    class_name: str = ""
    start_frame: int = 0
    start_time: float | None = None
    initial_bbox: dict[str, float]
    reanchors: list[dict[str, Any]] | None = None


class JobObjectUpdate(BaseModel):
    """Partial body for PUT /jobs/{id}/objects/{object_id}."""

    initial_bbox: dict[str, float] | None = None
    start_frame: int | None = None
    start_time: float | None = None
    class_id: int | None = None
    class_name: str | None = None
    reanchors: list[dict[str, Any]] | None = None


class JobObjectSyncUpdate(BaseModel):
    """A single update entry in the bulk sync body: a partial object patch
    keyed by ``object_id`` (the id is in the body, not the URL)."""

    object_id: int
    initial_bbox: dict[str, float] | None = None
    start_frame: int | None = None
    start_time: float | None = None
    class_id: int | None = None
    class_name: str | None = None
    reanchors: list[dict[str, Any]] | None = None


class JobObjectSync(BaseModel):
    """Body for PUT /jobs/{id}/objects/sync — a bulk create/update/delete
    diff applied in one request (replaces the client's per-object calls).

    All three arrays are optional; an empty body is a no-op. ``delete``
    targets missing objects are ignored (a sync is idempotent)."""

    create: list[JobObjectCreate] | None = None
    update: list[JobObjectSyncUpdate] | None = None
    delete: list[int] | None = None


class JobClassCreate(BaseModel):
    """Body for POST /jobs/{id}/classes."""

    id: str | None = None
    name: str
    color: str = ""


class JobClassUpdate(BaseModel):
    """Partial body for PUT /jobs/{id}/classes/{class_id}."""

    name: str | None = None
    color: str | None = None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("/tracking/jobs/allocate-id")
async def allocate_job_id(
    request: Request,
    user: User = Depends(get_current_user),
) -> dict[str, str]:
    """Allocate and persist a draft job (owned by the caller) before any
    video upload begins."""
    job_service = get_job_service(request)
    counter_repo = request.app.state.container.counter_repo
    job_id = str(await asyncio.to_thread(counter_repo.allocate, "job_id", FIRST_JOB_ID))
    await job_service.upsert_job(job_id, draft=True, user_id=user.user_id)
    return {"jobId": job_id}


@router.post("/tracking/jobs")
async def create_tracking_job(
    payload: dict[str, Any],
    request: Request,
    user: User = Depends(get_current_user),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
):
    """Create a tracking job (owned by the caller) and dispatch the SAM 2
    worker.

    Send an ``Idempotency-Key`` to make retries safe: repeating the request
    with the same key and body returns the job already created.
    """
    key = validate_key(idempotency_key)
    blob = request.app.state.container.blob_client
    if key is None or blob is None:
        return await _create_tracking_job(payload, request, user)
    store = IdempotencyStore(blob, get_tunables().job_requests_container)
    body_fp = fingerprint(payload)
    async with store.lock(user.user_id, key):
        existing = await store.lookup(user.user_id, key, body_fp)
        if existing is not None:
            job = await get_job_service(request).get_job(existing)
            if job is not None:
                return job.to_dict()
        result = await _create_tracking_job(payload, request, user)
        await store.remember(user.user_id, key, body_fp, str(result["job_id"]))
        return result


async def _create_tracking_job(payload: dict[str, Any], request: Request, user: User):
    job_service = get_job_service(request)
    tracking_service = get_tracking_service(request)
    counter_repo = request.app.state.container.counter_repo

    supplied = str(payload.get("job_id") or "")
    draft = await job_service.get_job(supplied) if supplied else None
    disabled = request.app.state.container.settings.auth.mode == "disabled"
    if supplied and (draft is None or not user_owns_job(user, draft, disabled)):
        # A foreign (or missing) draft is indistinguishable — 404, not 403,
        # so other users' job ids are not enumerable.
        raise HTTPException(status_code=404, detail="Persistent draft job not found")
    if draft is not None and not draft.draft and draft.status in ACTIVE_JOB_STATUSES:
        # A retried/double-clicked start must not launch a second worker.
        raise HTTPException(status_code=409, detail="This job is already running.")
    runs = request.app.state.container.services.get("runs")
    if runs is not None and request.app.state.container.settings.dispatch_mode == "queue":
        try:
            await runs.ensure_capacity(user.user_id)
        except RunLimitReached as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
    job_id = supplied or str(
        await asyncio.to_thread(counter_repo.allocate, "job_id", FIRST_JOB_ID)
    )

    try:
        objects = [ObjectTrack.from_dict(item) for item in payload.get("objects", [])]
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid objects payload: {payload_error(exc)}") from exc

    model_id = payload.get("modelId", "-1")
    classes_service = get_classes_service(request)
    # Creation is the one place objects + classes are born together: the
    # job's classes come from the draft job's JobClasses rows (or the body,
    # for a fresh non-draft create).
    if supplied:
        classes = await classes_service.list(job_id)
    else:
        classes = _parse_job_classes(payload.get("classes"))

    # Membership, not ``< len(classes)``: stored ids may be non-contiguous
    # after a class was deleted. Classes without a numeric id (a fresh body)
    # keep the positional 0..n-1 contract.
    stored_ids = {
        int(c["id"]) for c in classes if str(c.get("id", "")).lstrip("-").isdigit()
    }
    known_class_ids = stored_ids if len(stored_ids) == len(classes) else set(range(len(classes)))
    for obj in objects:
        if obj.class_id not in known_class_ids:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Object {obj.object_id} references class_id {obj.class_id} "
                    f"which is out of range for this job's {len(classes)} class(es)."
                ),
            )
    video_file = str(payload.get("video_file") or (draft.video_file if draft else "") or "")
    container = request.app.state.container
    worker_output_dir = str(Path(container.settings.upload_dir) / "tracking" / job_id)
    dataset_reference = f"blob://{container.settings.blob.dataset_container}/{job_id}/"

    job = await job_service.create_job(
        job_id,
        video_file=video_file,
        output_dir=dataset_reference,
        objects=objects,
        model_id=model_id,
        classes=classes,
        draft=False,
        user_id=user.user_id,
    )
    spawn(
        tracking_service.start_tracking(
            job_id, job.video_file, worker_output_dir, objects, model_id
        ),
        name=f"tracking-{job_id}",
    )
    return job.to_dict()


@router.put("/tracking/jobs/{job_id}")
async def update_tracking_job_meta(
    job_id: str,
    payload: JobMetaUpdate,
    request: Request,
    user: User = Depends(get_current_user),
):
    """Update a job's slim fields (autosave) without starting tracking.

    Objects, classes and boxes are no longer part of this body (D4) — objects
    and classes have their own endpoints, and drawn seed boxes are fully
    derivable from the objects table. A box/object edit on a COMPLETED job is
    an object edit: the object-mutation endpoints mark it modified and
    invalidate the tracking step onward.
    """
    job_service = get_job_service(request)
    await ensure_job_owner(user, job_id, request)

    job = await job_service.upsert_job(
        job_id,
        video_file=payload.video_file,
        output_dir=payload.output_dir,
        draft=payload.draft,
    )

    # Safety net (R4): a job is not a draft once it has both classes and a
    # video — unless the client explicitly said draft=true.
    if payload.draft is None:
        classes_service = get_classes_service(request)
        if await classes_service.count(job_id) > 0 and job.video_file:
            job.draft = False
            await job_service.persist(job)

    # 204 No Content (Issue 10E): the client never reads the updated job —
    # it re-fetches via GET when it needs the fresh state.
    return Response(status_code=204)


@router.post("/tracking/jobs/{job_id}/stop")
async def stop_tracking_job(
    job_id: str,
    request: Request,
    user: User = Depends(get_current_user),
):
    """Stop a running tracking job (owner only)."""
    await ensure_job_owner(user, job_id, request)
    tracking_service = get_tracking_service(request)
    try:
        await tracking_service.stop_job(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Job not found")
    # 204 No Content (Issue 10E): the client treats stop as fire-and-forget
    # (Promise<void>) and never reads the ack message.
    return Response(status_code=204)


@router.delete("/tracking/jobs/{job_id}")
async def delete_tracking_job(
    job_id: str,
    request: Request,
    user: User = Depends(get_current_user),
):
    """Permanently delete a tracking job and all of its data (owner only)."""
    await ensure_job_owner(user, job_id, request)
    tracking_service = get_tracking_service(request)
    try:
        orphaned = await tracking_service.delete_job(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Job not found")
    except RuntimeError as exc:
        if str(exc) == "training-active":
            raise HTTPException(
                status_code=409,
                detail="A training run for this job is still active. Stop it before deleting the job.",
            )
        raise
    return {
        "message": f"Job {job_id} has been deleted.",
        "orphanedArtifacts": orphaned,
    }


@router.get("/tracking/jobs")
async def list_tracking_jobs(
    request: Request,
    page: int = 1,
    limit: int = get_tunables().jobs_page_default,
    status: str = "all",
    search: str = "",
    user: User = Depends(get_current_user),
):
    """List tracking jobs, most recently accessed first (Issue 13; jobs
    never accessed fall back to created order), paginated.

    Returns an envelope ``{items, total, page, limit}`` where ``items`` are
    the slim card payload (identity, thumbnail, status, created_at, draft,
    objects_count, review) and ``total`` is the count AFTER filtering (Issue
    9). The full-aggregate list mode is retired (D2); per-job details come
    from ``GET /jobs/{id}`` plus the object/class/steps sub-endpoints.

    Query params:
    - ``page`` (1-based, default 1)
    - ``limit`` (default ``JOBS_PAGE_DEFAULT``, capped at ``JOBS_PAGE_MAX``)
    - ``status`` (``all`` / ``draft`` / ``completed`` / ``progress`` /
      ``failed`` / ``cancelled`` — the UI badge variants)
    - ``search`` (case-insensitive substring on video name / job id /
      ``Job#<id>`` display name)
    """
    job_service = get_job_service(request)
    limit = max(1, min(limit, get_tunables().jobs_page_max))
    page = max(1, page)
    jobs, total = await job_service.list_jobs_paged(
        page=page, limit=limit, status=status, search=search, user_id=user.user_id
    )
    items = [job.to_summary_dict() for job in jobs]
    links = await media_links(
        request.app.state.container, [(j.job_id, j.video_file) for j in jobs], "thumbnail"
    )
    for item in items:
        item["thumbnail_url"] = links.get(item["job_id"])
    active = [j.job_id for j in jobs if not j.draft and j.status in ACTIVE_JOB_STATUSES]
    if active:
        # Live progress for running jobs, so cards render correctly before
        # the update stream connects (plan 04). The job row is the baseline;
        # the Redis snapshot adds the stage when live updates are enabled.
        events = request.app.state.container.events
        snapshots = await events.progress_snapshots(active) if events is not None else {}
        by_id = {j.job_id: j for j in jobs}
        for item in items:
            job = by_id[item["job_id"]]
            if job.job_id in active:
                snap = snapshots.get(job.job_id, {})
                item["live"] = {
                    "percent": float(snap.get("percent", job.progress)),
                    "stage": snap.get("stage") or ("queued" if job.status.value == "QUEUED" else "tracking"),
                    "currentFrame": job.current_frame,
                    "totalFrames": job.total_frames,
                }
    return {
        "items": items,
        "total": total,
        "page": page,
        "limit": limit,
    }


@router.get("/tracking/jobs/stats")
async def get_job_stats(
    request: Request,
    user: User = Depends(get_current_user),
):
    """Aggregate Home-page stats over the caller's jobs (Issue 9): ``{jobs,
    objectsLabeled, framesReviewed}``. Declared BEFORE ``/jobs/{job_id}`` so
    the literal ``stats`` segment is not captured as a job id."""
    job_service = get_job_service(request)
    return await job_service.get_stats(user_id=user.user_id)


@router.get("/tracking/jobs/{job_id}")
async def get_job_status(
    job_id: str,
    request: Request,
    user: User = Depends(get_current_user),
):
    """Get the status of a tracking job (owner only)."""
    job = await ensure_job_owner(user, job_id, request)
    return job.to_dict()


@router.post("/tracking/jobs/{job_id}/access")
async def mark_job_accessed(
    job_id: str,
    request: Request,
    user: User = Depends(get_current_user),
):
    """Record that the user opened the job (Issue 13).

    Sets ``last_accessed_at = now`` and persists; the job lists sort by this
    stamp (falling back to ``created_at``). No tracking side effects — the
    GET stays pure, so the access is a dedicated lightweight endpoint the
    client fires fire-and-forget on job open.
    """
    job_service = get_job_service(request)
    await ensure_job_owner(user, job_id, request)
    try:
        await job_service.mark_accessed(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Job not found")
    # 204 No Content (Issue 10E): the client fires this fire-and-forget on job
    # open and never reads the returned stamp — the list re-fetches it.
    return Response(status_code=204)


@router.get("/tracking/jobs/{job_id}/steps")
async def get_job_steps(
    job_id: str,
    request: Request,
    user: User = Depends(get_current_user),
):
    """Return ONLY the job's steps object (D3).

    404 when the job does not exist (or is not the caller's); an
    empty/default steps object when the job has no steps row yet.
    """
    await ensure_job_owner(user, job_id, request)
    steps_service = get_steps_service(request)
    return await steps_service.get_steps(job_id) or _default_steps()


@router.put("/tracking/jobs/{job_id}/steps")
async def update_job_steps(
    job_id: str,
    payload: JobStepsUpdate,
    request: Request,
    user: User = Depends(get_current_user),
):
    """Update the client-reported stepper state for a job (owner only).

    The response is the steps object ONLY (was: the full job aggregate).
    """
    max_index = len(WORKFLOW_STEP_NAMES) - 1
    if not 0 <= payload.maxReached <= max_index:
        raise HTTPException(status_code=400, detail=f"maxReached must be between 0 and {max_index}")
    await ensure_job_owner(user, job_id, request)
    steps_service = get_steps_service(request)
    try:
        return await steps_service.set_steps(job_id, payload.maxReached, payload.completedSteps)
    except KeyError:
        raise HTTPException(status_code=404, detail="Job not found")


def _default_steps() -> dict[str, Any]:
    """The steps object for a job that has no steps row yet."""
    return {
        "maxReached": 0,
        "completed": {},
        "status": {},
        "updatedAt": None,
    }


# ---------------------------------------------------------------------------
# Object endpoints (D4: full REST per entity)
# ---------------------------------------------------------------------------

@router.get("/tracking/jobs/{job_id}/objects")
async def list_job_objects(
    job_id: str,
    request: Request,
    user: User = Depends(get_current_user),
):
    """Return the job's object tracks (ObjectTrack[])."""
    await ensure_job_owner(user, job_id, request)
    objects_service = get_objects_service(request)
    return [obj.to_dict() for obj in await objects_service.list(job_id)]


@router.post("/tracking/jobs/{job_id}/objects", status_code=201)
async def create_job_object(
    job_id: str,
    payload: JobObjectCreate,
    request: Request,
    user: User = Depends(get_current_user),
):
    """Create one object track for a job (owner only).

    Validates the class_id range against the job's classes (400 if out of
    range). Returns 201 + the created object.
    """
    job = await ensure_job_owner(user, job_id, request)

    objects_service = get_objects_service(request)
    try:
        await objects_service.validate_class_id(job_id, payload.class_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    try:
        obj = ObjectTrack(
            object_id=payload.object_id,
            class_id=payload.class_id,
            class_name=payload.class_name,
            start_frame=payload.start_frame,
            initial_bbox=BoundingBox.from_dict(payload.initial_bbox),
            start_time=payload.start_time,
            reanchors=[],
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid object payload: {payload_error(exc)}") from exc

    if payload.reanchors:
        for item in payload.reanchors:
            obj.reanchors.append(
                _reanchor_from_payload(item)
            )

    created = await objects_service.create(job_id, obj)
    # An object change on a COMPLETED job marks it modified and invalidates
    # the tracking step onward.
    await _mark_modified_if_completed(job, job_id, request)
    return created.to_dict()


@router.put("/tracking/jobs/{job_id}/objects/sync")
async def sync_job_objects(
    job_id: str,
    payload: JobObjectSync,
    request: Request,
    user: User = Depends(get_current_user),
):
    """Apply a bulk create/update/delete diff in one request (bulk save,
    owner only).

    Declared BEFORE ``/jobs/{job_id}/objects/{object_id}`` so the literal
    ``sync`` segment is not captured as an ``object_id``. Replaces the
    client's N per-object round-trips: the Save action sends the full diff
    (new objects, changed objects, removed object ids) and the backend
    applies it in a single write pass, re-syncing ``objectsCount`` once.

    - 404 when the job is missing.
    - 400 when a ``create`` entry's ``class_id`` is out of range.
    - ``update``/``delete`` entries that target a missing object are ignored
      (a sync is idempotent, not an error).
    - On a COMPLETED job, any mutation sets ``modified`` and invalidates the
      tracking step onward (once, not per object).
    """
    job = await ensure_job_owner(user, job_id, request)

    objects_service = get_objects_service(request)

    # Build the create list, validating each class_id up front (fail fast
    # before any write so a bad diff never partially applies).
    create_tracks: list[ObjectTrack] = []
    for item in payload.create or []:
        try:
            await objects_service.validate_class_id(job_id, item.class_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        try:
            track = ObjectTrack(
                object_id=item.object_id,
                class_id=item.class_id,
                class_name=item.class_name,
                start_frame=item.start_frame,
                initial_bbox=BoundingBox.from_dict(item.initial_bbox),
                start_time=item.start_time,
                reanchors=[],
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=400, detail=f"Invalid object payload: {payload_error(exc)}"
            ) from exc
        for reanchor in item.reanchors or []:
            track.reanchors.append(_reanchor_from_payload(reanchor))
        create_tracks.append(track)

    # Build the update list as (object_id, changes) pairs.
    update_pairs: list[tuple[int, dict[str, Any]]] = []
    for item in payload.update or []:
        if item.class_id is not None:
            try:
                await objects_service.validate_class_id(job_id, item.class_id)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
        changes: dict[str, Any] = {}
        if item.initial_bbox is not None:
            changes["initial_bbox"] = item.initial_bbox
        if item.start_frame is not None:
            changes["start_frame"] = item.start_frame
        if item.start_time is not None:
            changes["start_time"] = item.start_time
        if item.class_id is not None:
            changes["class_id"] = item.class_id
        if item.class_name is not None:
            changes["class_name"] = item.class_name
        if item.reanchors is not None:
            changes["reanchors"] = [
                {"frame": int(r["frame"]), "bbox": r["bbox"]} for r in item.reanchors
            ]
        update_pairs.append((item.object_id, changes))

    created, updated, deleted, any_mutation = await objects_service.sync(
        job_id, create_tracks, update_pairs, list(payload.delete or [])
    )
    if any_mutation:
        await _mark_modified_if_completed(job, job_id, request)
    return {"created": created, "updated": updated, "deleted": deleted}


@router.get("/tracking/jobs/{job_id}/objects/{object_id}")
async def get_job_object(
    job_id: str,
    object_id: int,
    request: Request,
    user: User = Depends(get_current_user),
):
    """Return one object track (404 when the job or object is missing)."""
    await ensure_job_owner(user, job_id, request)
    objects_service = get_objects_service(request)
    obj = await objects_service.get(job_id, object_id)
    if obj is None:
        raise HTTPException(status_code=404, detail=f"Object {object_id} not found")
    return obj.to_dict()


@router.put("/tracking/jobs/{job_id}/objects/{object_id}")
async def update_job_object(
    job_id: str,
    object_id: int,
    payload: JobObjectUpdate,
    request: Request,
    user: User = Depends(get_current_user),
):
    """Partially update an object track (bbox, start frame, class, reanchors;
    owner only).

    On a COMPLETED job, sets ``modified`` and invalidates the tracking step
    onward (the modified/invalidate logic moved here from PUT /jobs/{id}).
    """
    job = await ensure_job_owner(user, job_id, request)

    objects_service = get_objects_service(request)
    existing = await objects_service.get(job_id, object_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"Object {object_id} not found")

    if payload.class_id is not None:
        try:
            await objects_service.validate_class_id(job_id, payload.class_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    changes: dict[str, Any] = {}
    if payload.initial_bbox is not None:
        changes["initial_bbox"] = payload.initial_bbox
    if payload.start_frame is not None:
        changes["start_frame"] = payload.start_frame
    if payload.start_time is not None:
        changes["start_time"] = payload.start_time
    if payload.class_id is not None:
        changes["class_id"] = payload.class_id
    if payload.class_name is not None:
        changes["class_name"] = payload.class_name
    if payload.reanchors is not None:
        changes["reanchors"] = [
            {"frame": int(item["frame"]), "bbox": item["bbox"]}
            for item in payload.reanchors
        ]

    try:
        updated = await objects_service.update(job_id, object_id, changes)
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid object payload: {payload_error(exc)}") from exc
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Object {object_id} not found")

    await _mark_modified_if_completed(job, job_id, request)
    return updated.to_dict()


@router.delete("/tracking/jobs/{job_id}/objects")
async def delete_all_job_objects(
    job_id: str,
    request: Request,
    user: User = Depends(get_current_user),
):
    """Delete ALL of the job's object tracks in one call (bulk clear,
    Issue 12; owner only). Returns the number of rows deleted; a job with no
    objects is a no-op (``deleted: 0``), not an error."""
    job = await ensure_job_owner(user, job_id, request)
    objects_service = get_objects_service(request)
    deleted = await objects_service.delete_all(job_id)
    if deleted:
        await _mark_modified_if_completed(job, job_id, request)
    return {"message": f"Deleted {deleted} object(s).", "deleted": deleted}


@router.delete("/tracking/jobs/{job_id}/objects/{object_id}")
async def delete_job_object(
    job_id: str,
    object_id: int,
    request: Request,
    user: User = Depends(get_current_user),
):
    """Delete one object track (404 when the job or object is missing)."""
    job = await ensure_job_owner(user, job_id, request)
    objects_service = get_objects_service(request)
    deleted = await objects_service.delete(job_id, object_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Object {object_id} not found")
    await _mark_modified_if_completed(job, job_id, request)
    # 204 No Content (Issue 10E): the client never reads the delete message.
    return Response(status_code=204)


# ---------------------------------------------------------------------------
# Class endpoints (D4: full REST per entity)
# ---------------------------------------------------------------------------

@router.get("/tracking/jobs/{job_id}/classes")
async def list_job_classes(
    job_id: str,
    request: Request,
    user: User = Depends(get_current_user),
):
    """Return the job's classes in stable order (by id, the index string)."""
    await ensure_job_owner(user, job_id, request)
    classes_service = get_classes_service(request)
    return await classes_service.list(job_id)


@router.post("/tracking/jobs/{job_id}/classes", status_code=201)
async def create_job_class(
    job_id: str,
    payload: JobClassCreate,
    request: Request,
    user: User = Depends(get_current_user),
):
    """Create one class for a job (owner only). Returns 201 + the created
    class.

    409 when a class with the same name (case-insensitive) already exists —
    the client reconciles against the stored list instead of silently
    duplicating (Issue 10).
    """
    await ensure_job_owner(user, job_id, request)
    if not payload.name or not str(payload.name).strip():
        raise HTTPException(status_code=400, detail="Class name is required.")
    classes_service = get_classes_service(request)
    name = str(payload.name).strip()
    for existing in await classes_service.list(job_id):
        if str(existing.get("name", "")).strip().lower() == name.lower():
            raise HTTPException(
                status_code=409,
                detail=f"A class named '{name}' already exists for this job.",
            )
    # An explicit id that is already taken is a conflict, never an overwrite.
    if payload.id not in (None, "") and await classes_service.get(job_id, payload.id) is not None:
        raise HTTPException(
            status_code=409, detail=f"A class with id {payload.id} already exists for this job."
        )
    class_def = {"id": payload.id, "name": str(payload.name), "color": str(payload.color or "")}
    return await classes_service.create(job_id, class_def)


@router.put("/tracking/jobs/{job_id}/classes/{class_id}")
async def update_job_class(
    job_id: str,
    class_id: str,
    payload: JobClassUpdate,
    request: Request,
    user: User = Depends(get_current_user),
):
    """Update a class's name/color (404 when the job or class is missing)."""
    await ensure_job_owner(user, job_id, request)
    classes_service = get_classes_service(request)
    changes: dict[str, Any] = {}
    if payload.name is not None:
        changes["name"] = payload.name
    if payload.color is not None:
        changes["color"] = payload.color
    updated = await classes_service.update(job_id, class_id, changes)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Class {class_id} not found")
    return updated


@router.delete("/tracking/jobs/{job_id}/classes/{class_id}")
async def delete_job_class(
    job_id: str,
    class_id: str,
    request: Request,
    user: User = Depends(get_current_user),
):
    """Delete a class (409 when any object track still references it)."""
    from foundry_api.services.job_classes_service import ClassInUseError

    await ensure_job_owner(user, job_id, request)
    classes_service = get_classes_service(request)
    if await classes_service.get(job_id, class_id) is None:
        raise HTTPException(status_code=404, detail=f"Class {class_id} not found")
    try:
        await classes_service.delete(job_id, class_id)
    except ClassInUseError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"message": f"Class {class_id} deleted."}


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _reanchor_from_payload(item: dict[str, Any]):
    from foundry_api.models import Reanchor

    return Reanchor.from_dict(item)


async def _mark_modified_if_completed(job, job_id: str, request: Request) -> None:
    """Any object/box change on a COMPLETED job sets ``modified`` and
    invalidates the tracking step onward (moved from PUT /jobs/{id})."""
    if job.status != TrackingJobStatus.COMPLETED:
        return
    job_service = get_job_service(request)
    job.modified = True
    await job_service.persist(job)
    await job_service.invalidate_steps_from(job_id, "tracking")


@router.get("/tracking/jobs/{job_id}/media-url")
async def get_job_media_url(
    job_id: str,
    kind: str = "video",
    request: Request = None,
    user: User = Depends(get_current_user),
) -> dict[str, str]:
    """Mint a short-lived SAS URL for the job's video or thumbnail
    (``kind=video|thumbnail``; owner only).

    The browser's ``<video>``/``<img>`` elements cannot send an
    ``Authorization`` header, so media is delivered via a presigned read URL
    (TTL from the existing ``signed_url_ttl_seconds`` setting) instead of
    a proxy route.
    """
    job = await ensure_job_owner(user, job_id, request)
    if kind not in ("video", "thumbnail"):
        raise HTTPException(status_code=400, detail="kind must be 'video' or 'thumbnail'")
    if not job.video_file:
        raise HTTPException(status_code=404, detail="Job has no video")
    container = request.app.state.container
    if container.blob_client is None:
        raise HTTPException(
            status_code=503,
            detail=STORAGE_UNAVAILABLE,
        )
    key = (
        blob_keys.video_key(job_id, job.video_file)
        if kind == "video"
        else blob_keys.thumbnail_key(job_id, job.video_file)
    )
    import asyncio

    if kind == "thumbnail":
        # Jobs uploaded before thumbnails existed get theirs made on first request.
        bucket = container.settings.blob.video_container
        try:
            if await asyncio.to_thread(container.blob_client.get_size, bucket, key) is None:
                await asyncio.to_thread(get_video_service(request).backfill_thumbnail, key)
        except BlobStorageError as exc:
            raise HTTPException(status_code=503, detail=STORAGE_UNAVAILABLE) from exc

    try:
        url = await asyncio.to_thread(
            container.blob_client.generate_download_sas,
            container.settings.blob.video_container,
            key,
        )
    except BlobStorageError as exc:
        raise HTTPException(
            status_code=503,
            detail=STORAGE_UNAVAILABLE,
        ) from exc
    return {"url": url}


@router.get("/tracking/jobs/{job_id}/dataset-path")
async def get_dataset_path(
    job_id: str,
    request: Request,
    user: User = Depends(get_current_user),
):
    """Return the Use-dataset fork selection for a job (replaces
    localStorage; owner only)."""
    job_service = get_job_service(request)
    await ensure_job_owner(user, job_id, request)
    return {"jobId": job_id, "datasetPath": await job_service.get_dataset_path(job_id)}


@router.put("/tracking/jobs/{job_id}/dataset-path")
async def set_dataset_path(
    job_id: str,
    payload: dict[str, Any],
    request: Request,
    user: User = Depends(get_current_user),
):
    """Set the Use-dataset fork selection for a job (owner only)."""
    job_service = get_job_service(request)
    await ensure_job_owner(user, job_id, request)
    try:
        value = await job_service.set_dataset_path(job_id, payload.get("datasetPath"))
    except KeyError:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"jobId": job_id, "datasetPath": value}


@router.post("/tracking/jobs/{job_id}/reanchor")
async def start_reanchor(
    job_id: str,
    payload: ReanchorRequest,
    request: Request,
    user: User = Depends(get_current_user),
) -> dict[str, str]:
    """Queue a SAM 2 re-anchor from the selected frame through the end
    (owner only; a missing job is 404)."""
    await ensure_job_owner(user, job_id, request)
    tracking_service = get_tracking_service(request)
    try:
        return await tracking_service.start_reanchor(
            job_id, payload.objectId, payload.startFrame, payload.bbox
        )
    except KeyError as exc:
        key = exc.args[0] if exc.args else str(exc)
        if key == "object":
            raise HTTPException(status_code=404, detail=f"Object {payload.objectId} is not part of this tracking job.")
        if key == "dataset":
            raise HTTPException(status_code=404, detail="Tracking video or annotated dataset not found.")
        raise HTTPException(status_code=404, detail="Tracking job not found.")
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid re-anchor request.")
    except RunLimitReached as exc:
        raise HTTPException(status_code=429, detail=str(exc))
    except RunConflict:
        raise HTTPException(status_code=409, detail="A re-anchor is already in progress for this job.")


@router.get("/tracking/reanchors/{operation_id}")
async def get_reanchor_status(
    operation_id: str,
    request: Request,
    user: User = Depends(get_current_user),
) -> dict[str, Any]:
    """Return the queued re-anchor operation state for UI polling (owner of
    the operation's job only)."""
    tracking_service = get_tracking_service(request)
    job_id = tracking_service.reanchor_job_id(operation_id)
    if job_id is None:
        raise HTTPException(status_code=404, detail="Re-anchor operation not found.")
    await ensure_job_owner(user, job_id, request)
    status = await tracking_service.get_reanchor_status_async(operation_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Re-anchor operation not found.")
    return status


# NOTE: the per-job WS log endpoint (``/tracking/ws/jobs/{id}``) was removed in
# plan CENTRALIZED-LOGGING-PLAN.md Phase 6. Live logs now flow through the
# independent Log Gateway (``WS /ws``); historical logs via
# ``GET /api/logs/jobs/{id}``.
