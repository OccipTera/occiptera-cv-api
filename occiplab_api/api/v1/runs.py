"""``/api/v1/jobs/{jobId}/tracking-runs`` — start, watch and cancel tracking.

Replaces ``POST /tracking/jobs``, the progress fields of ``GET /tracking/jobs/{id}``
and ``POST /tracking/jobs/{id}/stop``. A run is one dispatched attempt: starting
returns ``202`` with a ``Location`` for the run, whose state moves
QUEUED → RUNNING → COMPLETED (or FAILED / CANCELLED) and which reports its
place in line while it waits. Needs durable dispatch (the queue settings).
"""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from pydantic import Field

from cvf_core.domain.models import User
from cvf_core.domain.state_machine import TERMINAL
from cvf_core.queue.messages import JobKind
from cvf_core.settings.tunables import get_tunables
from occiplab_api import corrections
from occiplab_api.api.schemas import (
    CamelModel,
    Placement,
    StrictRequest,
    Waiting,
    placement_view,
    waiting_view,
)
from occiplab_api.api.v1.me import saved_preferences
from occiplab_api.application.tracking_runs import StartRefused, start_tracking_run
from occiplab_api.auth.access import require_job_access
from occiplab_api.compute.targets import (
    ComputeTarget,
    DeviceNotFound,
    DeviceUnavailable,
    MachineNotFound,
    NoMachines,
    TargetNotAllowed,
    resolve_placement,
    to_http,
)
from occiplab_api.dependencies import (
    get_classes_service,
    get_current_user,
    get_job_service,
    get_objects_service,
    get_quality_service,
    get_tracking_service,
)
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.dispatch.service import RunNotFound, RunService
from occiplab_api.draft_state import TrackState, objects_to_track, parse_state
from occiplab_api.idempotency import IdempotencyStore, fingerprint, validate_key
from occiplab_api.progress import overall_percent

router = APIRouter(prefix="/api/v1/jobs/{job_id}/tracking-runs", tags=["Tracking runs"], dependencies=[Depends(require_job_access)])


class StartTrackingRun(StrictRequest):
    model_id: str = Field(default="-1", max_length=100)
    # "changed" tracks the objects that are new or whose seed changed; "all" tracks every object again and drops all corrections.
    scope: Literal["changed", "all"] = "changed"
    # Where the run goes: the cloud (the default) or one of the user's machines.
    target: ComputeTarget | None = None


class TrackingPreview(CamelModel):
    scope: str
    object_ids: list[int]
    dropped_corrections: int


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
    placement: Placement | None = None
    waiting: Waiting | None = None


def get_runs(request: Request) -> RunService:
    service = request.app.state.container.services.get("runs")
    if service is None:
        raise HTTPException(status_code=503, detail="Job dispatch is not configured.")
    return service


def _iso(value: Any) -> str | None:
    return value.isoformat() if value is not None else None


async def _machines_for(request: Request, user: User) -> list:
    """The user's machines, for the placement and waiting fields (cloud runs read none)."""
    service = request.app.state.container.services.get("compute")
    if service is None:
        return []
    return await service.list_machines(user.user_id)


async def _view(runs: RunService, run: RunRecord, request: Request, user: User,
                machines: list | None = None) -> TrackingRun:
    if machines is None:
        machines = await _machines_for(request, user) if run.on_machine else []
    return TrackingRun(
        run_id=run.attempt_id, job_id=run.job_id, state=run.state.value,
        # The one overall percent for the run (Q27): weighted by stage, so the
        # Track page and the cards never mix stage-local numbers.
        progress=overall_percent(run.state, run.stage, run.progress), stage=run.stage or None,
        current_frame=run.current_frame, total_frames=run.total_frames,
        queue_position=await runs.queue_position(run),
        queued_at=_iso(run.queued_at), started_at=_iso(run.started_at),
        finished_at=_iso(run.finished_at), error=run.error or None,
        placement=placement_view(run, machines),
        waiting=waiting_view(run, machines),
    )


async def _get_run(runs: RunService, job_id: str, run_id: str) -> RunRecord:
    try:
        run = await runs.get(job_id, run_id)
    except RunNotFound as exc:
        raise HTTPException(status_code=404, detail="Run not found.") from exc
    if run.kind is not JobKind.TRACKING_RUN:
        raise HTTPException(status_code=404, detail="Run not found.")
    return run


@router.get("/preview", response_model=TrackingPreview, operation_id="trackingRuns_preview",
            summary="What a tracking run would track, and what it would drop")
async def preview_run(
    job_id: str, request: Request, scope: Literal["changed", "all"] = "changed",
    user: User = Depends(get_current_user),
):
    """The objects a run of this scope would track and how many corrections would be dropped. Changes nothing."""
    container = request.app.state.container
    objects = await get_objects_service(request).list(job_id)
    ids = objects_to_track(objects, scope)
    drop_ids = [o.object_id for o in objects if o.object_id in ids and (scope == "all" or parse_state(o.track_state) is TrackState.STALE)]
    dropped = 0
    if drop_ids and container.blob_client is not None:
        dropped = await asyncio.to_thread(
            corrections.count_drop, container.blob_client, container.settings.blob.dataset_container, job_id, drop_ids,
        )
    return TrackingPreview(scope=scope, object_ids=ids, dropped_corrections=dropped)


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
    key = validate_key(idempotency_key)
    blob = request.app.state.container.blob_client
    store = IdempotencyStore(blob, get_tunables().job_requests_container) if (key and blob) else None
    fp = fingerprint({"jobId": job_id, **body.model_dump()})

    # Where the run goes: the request's target, else the saved choice, else the cloud.
    saved = await saved_preferences(request, user.user_id)
    saved_choice = (saved.get("computeTargets") or {}).get(JobKind.TRACKING_RUN.value)
    try:
        placement = await resolve_placement(
            JobKind.TRACKING_RUN, body.target, user.user_id,
            compute=request.app.state.container.services.get("compute"), saved=saved_choice,
        )
    except (TargetNotAllowed, MachineNotFound, NoMachines, DeviceNotFound, DeviceUnavailable) as exc:
        raise to_http(exc) from exc

    async def start() -> RunRecord:
        container = request.app.state.container
        try:
            kwargs: dict = {}
            if placement is not None and placement.type == "machine":
                kwargs["placement"] = placement
            return await start_tracking_run(
                job_id, user.user_id, body.model_id,
                runs=runs,
                job_service=get_job_service(request),
                objects_service=get_objects_service(request),
                classes_service=get_classes_service(request),
                tracking_service=get_tracking_service(request),
                dataset_container=container.settings.blob.dataset_container,
                upload_dir=container.settings.upload_dir,
                scope=body.scope,
                blob_client=container.blob_client,
                lock_container=get_tunables().job_requests_container,
                clear_quality=get_quality_service(request).clear_quality,
                **kwargs,
            )
        except StartRefused as exc:
            status = {
                StartRefused.NOT_FOUND: 404, StartRefused.RUNNING: 409, StartRefused.NO_VIDEO: 422,
                StartRefused.NO_OBJECTS: 422, StartRefused.LIMIT: 429, StartRefused.NOT_QUEUED: 502,
                StartRefused.NOTHING_TO_TRACK: 409,
            }[exc.reason]
            raise HTTPException(status_code=status, detail=str(exc)) from exc

    if store is None:
        run = await start()
    else:
        assert key is not None
        async with store.lock(user.user_id, key):
            known = await store.lookup(user.user_id, key, fp)
            if known is not None:
                run = await _get_run(runs, job_id, known)
            else:
                run = await start()
                await store.remember(user.user_id, key, fp, run.attempt_id)
    response.headers["Location"] = f"/api/v1/jobs/{job_id}/tracking-runs/{run.attempt_id}"
    return await _view(runs, run, request, user)


@router.get("", response_model=list[TrackingRun], operation_id="trackingRuns_list",
            summary="List a job's tracking runs, newest first")
async def list_runs(
    job_id: str, request: Request, user: User = Depends(get_current_user),
    runs: RunService = Depends(get_runs),
):
    found = [r for r in await runs.list_for_job(job_id) if r.kind is JobKind.TRACKING_RUN]
    machines = await _machines_for(request, user) if any(r.on_machine for r in found) else []
    return [await _view(runs, r, request, user, machines) for r in reversed(found)]


@router.get("/{run_id}", response_model=TrackingRun, operation_id="trackingRuns_get",
            summary="Get a tracking run")
async def get_run(
    job_id: str, run_id: str, request: Request, user: User = Depends(get_current_user),
    runs: RunService = Depends(get_runs),
):
    return await _view(runs, await _get_run(runs, job_id, run_id), request, user)


@router.post("/{run_id}/cancel", status_code=202, response_model=TrackingRun,
             operation_id="trackingRuns_cancel", summary="Cancel a tracking run")
async def cancel_run(
    job_id: str, run_id: str, request: Request, user: User = Depends(get_current_user),
    runs: RunService = Depends(get_runs),
):
    """Cooperative: a queued run never starts; a running one stops at its next
    checkpoint. Cancelling a finished run changes nothing."""
    run = await _get_run(runs, job_id, run_id)
    if run.state not in TERMINAL:
        await get_tracking_service(request).stop_job(job_id)
        run = await _get_run(runs, job_id, run_id)
    return await _view(runs, run, request, user)


# The generic run routes live beside the job's run list (``job_runs``); this
# router carries the full path because the run list's module is not the
# tracking-runs module.
retarget_router = APIRouter(prefix="/api/v1/jobs/{job_id}/runs", tags=["Job runs"],
                            dependencies=[Depends(require_job_access)])


class RetargetTarget(StrictRequest):
    type: Literal["cloud"]


class RetargetRun(StrictRequest):
    """Where the run should go instead: ``{"target": {"type": "cloud"}}``. Only the cloud is offered:
    a machine run can be moved to the cloud ("run in the cloud instead"); the
    other way is not, because a cloud run may already be picked up."""

    target: RetargetTarget


@retarget_router.post("/{run_id}/retarget", response_model=TrackingRun, operation_id="jobRuns_retarget",
                      summary="Move a waiting machine run to the cloud")
async def retarget_run(
    job_id: str, run_id: str, body: RetargetRun, request: Request,
    user: User = Depends(get_current_user),
    runs: RunService = Depends(get_runs),
):
    """"Run in the cloud instead": a machine run that no connector has started
    goes to the cloud queue. ``409`` when a connector picked it up in the
    meantime (``compute.retarget_conflict``) or the user is at their cloud run
    limit (``dispatch.run_limit``); the run keeps waiting in both cases."""
    from occiplab_api.dispatch.service import RunConflict, RunLimitReached

    try:
        run = await runs.get(job_id, run_id)
    except RunNotFound as exc:
        raise HTTPException(status_code=404, detail="Run not found.") from exc
    try:
        await runs.retarget_to_cloud(job_id, run_id)
    except RunLimitReached as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RunConflict as exc:
        raise HTTPException(status_code=409, detail="retarget conflict: the machine just started it") from exc
    # The card must learn the run left the machine: a placement change is a
    # status-shaped event (the publisher carries the machine id flat, "" for the cloud).
    events = request.app.state.container.events
    if events is not None:
        await events.publish(run.user_id, {
            "jobId": job_id, "attemptId": run_id, "scope": "tracking",
            "type": "status", "event": "tracking.retargeted", "message": "Moved to the cloud.",
            "data": {"placementMachineId": ""},
        })
    run = await runs.get(job_id, run_id)
    return await _view(runs, run, request, user)
