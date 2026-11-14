"""``/api/v1/jobs/{jobId}/tracking-runs`` — start, watch and cancel tracking.

Replaces ``POST /tracking/jobs``, the progress fields of ``GET /tracking/jobs/{id}``
and ``POST /tracking/jobs/{id}/stop``. A run is one dispatched attempt: starting
returns ``202`` with a ``Location`` for the run, whose state moves
QUEUED → RUNNING → COMPLETED (or FAILED / CANCELLED) and which reports its
place in line while it waits. Needs durable dispatch (``DISPATCH_MODE=queue``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from pydantic import Field

from foundry_api.api.schemas import CamelModel, StrictRequest
from foundry_api.auth.ownership import ensure_job_owner
from foundry_api.config.tunables import get_tunables
from foundry_api.dependencies import (
    get_classes_service,
    get_current_user,
    get_job_service,
    get_objects_service,
    get_tracking_service,
)
from foundry_api.dispatch.messages import JobKind
from foundry_api.dispatch.runs import RunRecord
from foundry_api.dispatch.service import RunLimitReached, RunNotFound, RunService
from foundry_api.dispatch.state_machine import TERMINAL
from foundry_api.idempotency import IdempotencyStore, fingerprint, validate_key
from foundry_api.models import User
from foundry_api.services.tracking_service import ACTIVE_JOB_STATUSES

router = APIRouter(prefix="/api/v1/jobs/{job_id}/tracking-runs", tags=["Tracking runs"])


class StartTrackingRun(StrictRequest):
    model_id: str = Field(default="-1", max_length=100)


class TrackingRun(CamelModel):
    run_id: str
    job_id: str
    state: str
    progress: float | None = None
    stage: str | None = None
    current_frame: int | None = None
    total_frames: int | None = None
    queue_position: int | None = None
    queued_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None


def get_runs(request: Request) -> RunService:
    service = request.app.state.container.services.get("runs")
    if service is None or request.app.state.container.settings.dispatch_mode != "queue":
        raise HTTPException(status_code=503, detail="Job dispatch is not configured.")
    return service


def _iso(value: Any) -> str | None:
    return value.isoformat() if value is not None else None


async def _view(runs: RunService, run: RunRecord) -> TrackingRun:
    return TrackingRun(
        run_id=run.attempt_id, job_id=run.job_id, state=run.state.value,
        progress=run.progress, stage=run.stage or None,
        current_frame=run.current_frame, total_frames=run.total_frames,
        queue_position=await runs.queue_position(run),
        queued_at=_iso(run.queued_at), started_at=_iso(run.started_at),
        finished_at=_iso(run.finished_at), error=run.error or None,
    )


async def _get_run(runs: RunService, job_id: str, run_id: str) -> RunRecord:
    try:
        run = await runs.get(job_id, run_id)
    except RunNotFound as exc:
        raise HTTPException(status_code=404, detail="Run not found.") from exc
    if run.kind is not JobKind.TRACKING_RUN:
        raise HTTPException(status_code=404, detail="Run not found.")
    return run


@router.post("", status_code=202, response_model=TrackingRun, operation_id="trackingRuns_start",
             summary="Start tracking")
async def start_run(
    job_id: str,
    body: StartTrackingRun,
    request: Request,
    response: Response,
    user: User = Depends(get_current_user),
    runs: RunService = Depends(get_runs),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
):
    """Tracks the job's stored objects through its video. Objects and classes
    come from the saved annotations (``PUT /api/v1/jobs/{jobId}/annotations``).
    With an ``Idempotency-Key`` a retry returns the run it already started."""
    await ensure_job_owner(user, job_id, request)
    key = validate_key(idempotency_key)
    blob = request.app.state.container.blob_client
    store = IdempotencyStore(blob, get_tunables().job_requests_container) if (key and blob) else None
    fp = fingerprint({"jobId": job_id, **body.model_dump()})

    async def start() -> RunRecord:
        job_service = get_job_service(request)
        job = await job_service.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        if not job.draft and job.status in ACTIVE_JOB_STATUSES:
            raise HTTPException(status_code=409, detail="This job is already running.")
        if not job.video_file:
            raise HTTPException(status_code=422, detail="Upload a video before tracking.")
        objects = await get_objects_service(request).list(job_id)
        if not objects:
            raise HTTPException(status_code=422, detail="Add at least one object to track.")
        try:
            await runs.ensure_capacity(user.user_id)
        except RunLimitReached as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        classes = await get_classes_service(request).list(job_id)
        container = request.app.state.container
        await job_service.create_job(
            job_id, video_file=job.video_file,
            output_dir=f"blob://{container.settings.blob.dataset_container}/{job_id}/",
            objects=objects, model_id=body.model_id, classes=classes, draft=False, user_id=user.user_id,
        )
        # Dispatch happens inline: it only records the run and enqueues a pointer.
        await get_tracking_service(request).start_tracking(
            job_id, job.video_file, str(Path(container.settings.upload_dir) / "tracking" / job_id),
            objects, body.model_id,
        )
        started = [r for r in await runs.list_for_job(job_id) if r.kind is JobKind.TRACKING_RUN]
        if not started:
            raise HTTPException(status_code=502, detail="The run could not be queued.")
        return started[-1]

    if store is None:
        run = await start()
    else:
        async with store.lock(user.user_id, key):
            known = await store.lookup(user.user_id, key, fp)
            if known is not None:
                run = await _get_run(runs, job_id, known)
            else:
                run = await start()
                await store.remember(user.user_id, key, fp, run.attempt_id)
    response.headers["Location"] = f"/api/v1/jobs/{job_id}/tracking-runs/{run.attempt_id}"
    return await _view(runs, run)


@router.get("", response_model=list[TrackingRun], operation_id="trackingRuns_list",
            summary="List a job's tracking runs, newest first")
async def list_runs(
    job_id: str, request: Request, user: User = Depends(get_current_user),
    runs: RunService = Depends(get_runs),
):
    await ensure_job_owner(user, job_id, request)
    found = [r for r in await runs.list_for_job(job_id) if r.kind is JobKind.TRACKING_RUN]
    return [await _view(runs, r) for r in reversed(found)]


@router.get("/{run_id}", response_model=TrackingRun, operation_id="trackingRuns_get",
            summary="Get a tracking run")
async def get_run(
    job_id: str, run_id: str, request: Request, user: User = Depends(get_current_user),
    runs: RunService = Depends(get_runs),
):
    await ensure_job_owner(user, job_id, request)
    return await _view(runs, await _get_run(runs, job_id, run_id))


@router.post("/{run_id}/cancel", status_code=202, response_model=TrackingRun,
             operation_id="trackingRuns_cancel", summary="Cancel a tracking run")
async def cancel_run(
    job_id: str, run_id: str, request: Request, user: User = Depends(get_current_user),
    runs: RunService = Depends(get_runs),
):
    """Cooperative: a queued run never starts; a running one stops at its next
    checkpoint. Cancelling a finished run changes nothing."""
    await ensure_job_owner(user, job_id, request)
    run = await _get_run(runs, job_id, run_id)
    if run.state not in TERMINAL:
        await get_tracking_service(request).stop_job(job_id)
        run = await _get_run(runs, job_id, run_id)
    return await _view(runs, run)
