"""``/api/v1/jobs/{jobId}/reanchors`` — re-run tracking for one object from a frame.

Replaces ``POST /tracking/jobs/{id}/reanchor`` and
``GET /tracking/reanchors/{operationId}``. One request re-anchors one object;
sending several objects as a single operation needs a worker change and is
still to do.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import Field

from cvf_core.domain.models import User
from cvf_core.queue.messages import JobKind
from occiplab_api.api.schemas import CamelModel, Placement, StrictRequest
from occiplab_api.api.v1.me import saved_preferences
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
from occiplab_api.dependencies import get_current_user, get_tracking_service
from occiplab_api.dispatch.service import RunConflict, RunLimitReached
from occiplab_api.services.tracking_service import ReanchorRefused

MAX_ITEMS = 50

router = APIRouter(prefix="/api/v1/jobs/{job_id}/reanchors", tags=["Re-anchors"], dependencies=[Depends(require_job_access)])


# Bounds on the numbers a re-anchor takes (#850): boxes are finite, in source-video pixels; object ids are whole numbers.
MAX_OBJECT_ID = 100_000
BoxValue = Annotated[float, Field(allow_inf_nan=False, ge=-1_000_000, le=1_000_000)]


class BoxIn(StrictRequest):
    x1: BoxValue
    y1: BoxValue
    x2: BoxValue
    y2: BoxValue


class ReanchorItem(StrictRequest):
    object_id: int = Field(ge=0, le=MAX_OBJECT_ID)
    start_frame: int = Field(ge=0, le=10_000_000)
    bbox: BoxIn


class StartReanchor(StrictRequest):
    """One or more objects to restart from a corrected box, as one operation."""

    items: list[ReanchorItem] = Field(min_length=1, max_length=MAX_ITEMS)
    # Where the run goes: the cloud (the default) or one of the user's machines.
    target: ComputeTarget | None = None


class ReanchorOperation(CamelModel):
    operation_id: str
    job_id: str
    status: str
    detail: dict[str, Any] = Field(default_factory=dict)
    # Corrections of the re-anchored objects from the new start frame on, dropped because the boxes they described are replaced.
    dropped_corrections: int = 0
    # What the run uses, so Review can show the truth. Absent on an operation read back later.
    model: str | None = None
    place: Placement | None = None


@router.post("", status_code=202, response_model=ReanchorOperation, operation_id="reanchors_start",
             summary="Re-anchor objects from a frame onward")
async def start_reanchor(
    job_id: str, body: StartReanchor, request: Request, response: Response,
    user: User = Depends(get_current_user),
):
    service = get_tracking_service(request)
    # Where the run goes: the request's target, else the saved choice for re-anchors
    # (falling back to the tracking choice), else the cloud.
    saved = await saved_preferences(request, user.user_id)
    compute_targets = saved.get("computeTargets") or {}
    saved_choice = compute_targets.get(JobKind.REANCHOR_RUN.value) or compute_targets.get(JobKind.TRACKING_RUN.value)
    try:
        placement = await resolve_placement(
            JobKind.REANCHOR_RUN, body.target, user.user_id,
            compute=request.app.state.container.services.get("compute"), saved=saved_choice,
        )
    except (TargetNotAllowed, MachineNotFound, NoMachines, DeviceNotFound, DeviceUnavailable) as exc:
        raise to_http(exc) from exc
    try:
        kwargs: dict = {}
        if placement is not None and placement.type == "machine":
            kwargs["placement"] = placement
        started = await service.start_reanchors(job_id, [
            {"object_id": i.object_id, "start_frame": i.start_frame, "bbox": i.bbox.model_dump()}
            for i in body.items
        ], **kwargs)
    except ReanchorRefused as exc:
        # Each cause has its own code (problem.py) and message; nothing else
        # from the service may surface as a 404 here.
        status = {
            ReanchorRefused.JOB_NOT_FOUND: 404,
            ReanchorRefused.NO_DATASET: 404,
            ReanchorRefused.OBJECT_NOT_FOUND: 404,
            ReanchorRefused.MACHINE_NOT_READY: 409,
        }[exc.reason]
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    except ValueError as exc:
        reason = str(exc)
        if reason == "duplicate-object":
            raise HTTPException(status_code=422, detail="Each object can appear only once per operation.")
        raise HTTPException(status_code=400, detail="Invalid re-anchor request.")
    except RunLimitReached as exc:
        raise HTTPException(status_code=429, detail=str(exc))
    except RunConflict:
        raise HTTPException(status_code=409, detail="A re-anchor is already in progress for this job.")
    operation_id = str(started.get("operation_id") or started.get("operationId") or "")
    response.headers["Location"] = f"/api/v1/jobs/{job_id}/reanchors/{operation_id}"
    operation = await _operation(request, job_id, operation_id)
    operation["droppedCorrections"] = int(started.get("droppedCorrections") or 0)
    operation["model"] = started.get("model") or None
    operation["place"] = await _place(request, user.user_id, placement)
    return operation


async def _place(request: Request, user_id: int, placement) -> dict[str, Any]:
    """Where the run goes, for the answer: the cloud, or the machine (with its name when it is one machine)."""
    if placement is None or placement.type != "machine":
        return {"type": "cloud"}
    place: dict[str, Any] = {"type": "machine", "machineId": placement.machine_id or None, "deviceId": placement.device_id or None}
    compute = request.app.state.container.services.get("compute")
    if compute is not None and placement.machine_id:
        try:
            for machine in await compute.list_machines(user_id):
                if machine.connector_id == placement.machine_id:
                    place["machineName"] = machine.name or None
        except Exception:  # noqa: BLE001 - the name is a courtesy; the run has started
            pass
    return place


async def _operation(request: Request, job_id: str, operation_id: str) -> dict[str, Any]:
    service = get_tracking_service(request)
    if service.reanchor_job_id(operation_id) != job_id:
        raise HTTPException(status_code=404, detail="Re-anchor operation not found.")
    status = await service.get_reanchor_status_async(operation_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Re-anchor operation not found.")
    return {
        "operationId": operation_id, "jobId": job_id,
        "status": str(status.get("status", "UNKNOWN")).upper(), "detail": status,
    }


@router.get("/{operation_id}", response_model=ReanchorOperation, operation_id="reanchors_get",
            summary="Get a re-anchor operation")
async def get_reanchor(job_id: str, operation_id: str, request: Request, user: User = Depends(get_current_user)):
    return await _operation(request, job_id, operation_id)
