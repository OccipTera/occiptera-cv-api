"""``/api/v1/compute`` — the user side of local compute.

A signed-in user creates a one-time pairing code and hands it to the machine
(it runs ``occiplab-connector pair <code>``). The code is shown once, lives ten
minutes and is single use; a user keeps at most three unused codes. The
write route is rate limited like the others (the middleware) and, on top of
that, at most 10 codes per hour per user.

The same router serves the user's machines (list, rename, remove), the
targets a workload may run on (the data behind the "where to run" picker)
and the workloads the server can send to a machine.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import NamedTuple

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import Field

from cvf_core.domain import workloads
from cvf_core.domain.models import User
from cvf_core.queue.messages import JobKind
from occiplab_api.api.connector.auth import get_compute_service
from occiplab_api.api.schemas import CamelModel, StrictRequest
from occiplab_api.api.v1.me import saved_preferences
from occiplab_api.compute.devices import device_id_of, device_reason, find_device
from occiplab_api.compute.models import ConnectorRecord
from occiplab_api.compute.service import MachineNotFoundError
from occiplab_api.compute.targets import parse_saved
from occiplab_api.compute.workloads import min_vram_mb
from occiplab_api.dependencies import get_current_user

router = APIRouter(prefix="/api/v1/compute", tags=["Compute"])

# On top of the write budget: a code costs a table row and a pairing attempt.
MAX_CODES_PER_HOUR = 10
_CODE_WINDOW = 3600.0
_code_hits: dict[int, deque[float]] = defaultdict(deque)


def reset_code_rate_limit() -> None:
    """Clear the per-user code budget (tests)."""
    _code_hits.clear()


class PairingCodeOut(CamelModel):
    code: str
    expires_at: str
    command: str


def _within_limit(user_id: int) -> int | None:
    """Seconds until the user may create another code, or None when they may."""
    now = time.monotonic()
    hits = _code_hits[user_id]
    while hits and now - hits[0] >= _CODE_WINDOW:
        hits.popleft()
    if len(hits) >= MAX_CODES_PER_HOUR:
        return max(1, int(_CODE_WINDOW - (now - hits[0])) + 1)
    hits.append(now)
    return None


@router.post("/pairing-codes", status_code=201, response_model=PairingCodeOut,
             operation_id="compute_createPairingCode", summary="Create a pairing code for a machine")
async def create_pairing_code(
    request: Request,
    user: User = Depends(get_current_user),
):
    """A one-time code for pairing a machine: shown once, ten minutes, single use."""
    service = get_compute_service(request)
    retry_after = _within_limit(user.user_id)
    if retry_after is not None:
        raise HTTPException(
            status_code=429,
            detail="Too many pairing codes. Please slow down.",
            headers={"Retry-After": str(retry_after)},
        )
    code = await service.create_pairing_code(user.user_id)
    return PairingCodeOut(code=code.code, expires_at=code.expires_at.isoformat(), command=code.command)


# -- my machines ---------------------------------------------------------------


class MachineGpu(CamelModel):
    name: str
    vram_mb: int
    free_vram_mb: int
    disabled: bool = False


class MachineCurrentRun(CamelModel):
    job_id: str
    kind: str
    # The run's own id and the GPU it asked for, when the run row is this machine's and this person's.
    run_id: str | None = None
    device_id: str | None = None


class MachineOut(CamelModel):
    machine_id: str
    name: str
    os: str
    connector_version: str
    online: bool
    status: str
    last_seen_at: str | None = None
    gpus: list[MachineGpu] = Field(default_factory=list)
    current_run: MachineCurrentRun | None = None
    # The workloads the server will send this machine (its own choice, else each workload's machine default).
    allowed_kinds: list[str] = Field(default_factory=list)


class MachineList(CamelModel):
    items: list[MachineOut]


class MachineUpdate(StrictRequest):
    """Rename a machine and/or choose which workloads it may run."""

    name: str | None = Field(default=None, min_length=1, max_length=60)
    allowed_kinds: list[str] | None = Field(default=None, max_length=16)


class _RunInfo(NamedTuple):
    kind: str
    run_id: str
    device_id: str | None


async def _run_kinds(request: Request, connectors: list[ConnectorRecord], user_id: int) -> dict[tuple[str, str], _RunInfo]:
    """The run each machine says it is running, but only when the run row belongs to that machine and to this user.

    A heartbeat names the run (job and attempt ids); the run row knows its kind, its id and the GPU it asked for.
    A run that is missing, or that the row says belongs to another machine or another person, is left out, so the
    machine list shows nothing for it.
    """
    runs = request.app.state.container.services.get("runs")
    found: dict[tuple[str, str], _RunInfo] = {}
    if runs is None:
        return found
    for connector in connectors:
        for item in connector.running[:1]:
            job_id, attempt_id = str(item.get("jobId") or ""), str(item.get("attemptId") or "")
            try:
                run = await runs.get(job_id, attempt_id)
            except Exception:  # noqa: BLE001 - a run that is gone just shows no kind
                continue
            if run.connector_id != connector.connector_id or int(run.user_id) != user_id:
                continue
            found[(connector.connector_id, attempt_id)] = _RunInfo(kind=run.kind.value, run_id=run.attempt_id, device_id=run.requested_device_id or None)
    return found


def _machine_view(connector: ConnectorRecord, service, minimum: str, run_kinds: dict[tuple[str, str], _RunInfo] | None = None) -> MachineOut:
    """One machine as the list sends it.

    ``status`` is what the machine reported, except a machine below the minimum
    connector version reads ``update_required`` (the server will not send it
    work until it is updated). ``gpus`` and ``currentRun`` come from the
    machine's last heartbeat.
    """
    run_kinds = run_kinds or {}
    status = "update_required" if service.update_required(connector, minimum) else connector.status
    capabilities = connector.capabilities or {}
    gpus = [
        MachineGpu(
            name=str(g.get("name") or ""),
            vram_mb=int(g.get("vramMb") or 0),
            free_vram_mb=int(g.get("freeVramMb") or 0),
            disabled=g.get("disabled") is True,
        )
        for g in capabilities.get("gpus") or []
        if isinstance(g, dict)
    ]
    current_run = None
    if connector.running:
        first = connector.running[0]
        # The heartbeat names the run, not its kind: the kind is on the run row. A run that is not this
        # machine's or not this person's is left out entirely, so current_run stays None.
        info = run_kinds.get((connector.connector_id, str(first.get("attemptId") or "")))
        if info is not None:
            current_run = MachineCurrentRun(
                job_id=str(first.get("jobId") or ""), kind=info.kind, run_id=info.run_id, device_id=info.device_id,
            )
    return MachineOut(
        machine_id=connector.connector_id,
        name=connector.name,
        os=connector.os,
        connector_version=connector.connector_version,
        online=connector.online(),
        status=status,
        last_seen_at=connector.last_seen_at.isoformat() if connector.last_seen_at else None,
        gpus=gpus,
        current_run=current_run,
        allowed_kinds=service.allowed_kinds_for(connector),
    )


@router.get("/machines", response_model=MachineList, operation_id="compute_listMachines",
            summary="Your machines")
async def list_machines(
    request: Request, user: User = Depends(get_current_user)
) -> MachineList:
    """The machines paired to your account, with their live status.

    A machine is online when it checked in within the last 90 seconds.
    """
    service = get_compute_service(request)
    minimum = request.app.state.container.settings.connector_min_version
    machines = [c for c in await service.list_machines(user.user_id) if not c.revoked]
    kinds = await _run_kinds(request, machines, user.user_id)
    return MachineList(items=[_machine_view(connector, service, minimum, kinds) for connector in machines])


@router.patch("/machines/{machine_id}", response_model=MachineOut, operation_id="compute_updateMachine",
              summary="Rename a machine or choose which workloads it may run")
async def update_machine(
    machine_id: str, body: MachineUpdate, request: Request, user: User = Depends(get_current_user)
) -> MachineOut:
    """Changes the machine's name and/or the workloads it may run.

    ``allowedKinds`` is a list of workload kinds (``GET /compute/workloads``
    lists them); a kind the machine cannot meet is refused.
    """
    service = get_compute_service(request)
    connector = await _find_machine(service, user.user_id, machine_id)
    try:
        updated = await service.update_machine(
            connector.pool_id, connector.connector_id,
            name=body.name, allowed_kinds=body.allowed_kinds,
        )
    except MachineNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Machine not found.") from exc
    except ValueError as exc:  # a workload the descriptors do not let a machine run
        raise HTTPException(status_code=422, detail="target not allowed for this kind of run") from exc
    return _machine_view(
        updated, service, request.app.state.container.settings.connector_min_version, await _run_kinds(request, [updated], user.user_id),
    )


@router.delete("/machines/{machine_id}", status_code=204, operation_id="compute_removeMachine",
               summary="Remove a machine")
async def remove_machine(
    machine_id: str, request: Request, user: User = Depends(get_current_user)
):
    """Revokes the machine: it can do nothing from then on. Work running on it
    ends with "machine removed" when its lease expires."""
    service = get_compute_service(request)
    connector = await _find_machine(service, user.user_id, machine_id)
    try:
        await service.revoke(connector.pool_id, connector.connector_id)
    except MachineNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Machine not found.") from exc


async def _find_machine(service, user_id: int, machine_id: str) -> ConnectorRecord:
    machines = await service.list_machines(user_id)
    connector = next((m for m in machines if m.connector_id == machine_id), None)
    if connector is None or connector.revoked:
        raise HTTPException(status_code=404, detail="Machine not found.")
    return connector


# -- targets and workloads ------------------------------------------------------


class TargetDevice(CamelModel):
    """One GPU of a machine target, as the picker shows it."""

    device_id: str
    name: str | None = None
    vram_mb: int | None = None
    free_vram_mb: int | None = None
    available: bool = True
    reason: str | None = None


class TargetOut(CamelModel):
    type: str
    machine_id: str | None = None
    name: str | None = None
    available: bool = True
    reason: str | None = None
    devices: list[TargetDevice] | None = None


class TargetsOut(CamelModel):
    default: str
    default_device_id: str | None = None
    targets: list[TargetOut]


def _device_targets(connector: ConnectorRecord, descriptor: workloads.WorkloadDescriptor) -> list[TargetDevice] | None:
    """The machine's reported GPUs as target devices, in the machine's order; None when it reports none.

    An offline machine's free memory is stale: its devices carry no ``freeVramMb`` and ``busy`` is not judged.
    """
    gpus = [g for g in (connector.capabilities or {}).get("gpus") or [] if isinstance(g, dict)]
    if not gpus:
        return None
    online = connector.online()
    devices = []
    for g in gpus:
        reason = device_reason(g, descriptor, online)
        devices.append(TargetDevice(
            device_id=device_id_of(g),
            name=g.get("name"),
            vram_mb=g.get("vramMb"),
            free_vram_mb=None if not online else g.get("freeVramMb"),
            available=reason is None,
            reason=reason,
        ))
    return devices


class WorkloadOut(CamelModel):
    kind: str
    name: str
    needs: str


def _kind_from_query(kind: str) -> JobKind:
    try:
        return JobKind(kind)
    except ValueError:
        names = ", ".join(sorted(k.value for k in JobKind))
        raise HTTPException(status_code=422, detail=f"kind must be one of: {names}.") from None


def _machine_target_reason(connector: ConnectorRecord, kind: JobKind, service, minimum: str) -> str | None:
    """Why the machine cannot take this workload right now, or None when it can."""
    if not connector.online():
        return "offline"
    if service.update_required(connector, minimum):
        return "update_required"
    if connector.status == "paused":
        return "paused"
    if kind.value not in service.allowed_kinds_for(connector):
        return "workload_not_allowed"
    descriptor = workloads.descriptor(kind)
    if descriptor.resources is not None and descriptor.resources.gpus > 0:
        reported = [g for g in (connector.capabilities or {}).get("gpus") or [] if isinstance(g, dict)]
        enabled = [g for g in reported if g.get("disabled") is not True]
        fitting = [g for g in enabled if int(g.get("freeVramMb") or 0) >= descriptor.resources.min_vram_mb]
        if len(fitting) < descriptor.resources.gpus:
            # Every GPU turned off on the machine is a different answer from "no GPU has the memory".
            return "gpus_disabled" if reported and not enabled else "not_enough_vram"
    return None


@router.get("/targets", response_model=TargetsOut, response_model_exclude_none=True,
            operation_id="compute_targets", summary="Where a workload can run, and why a machine cannot")
async def targets(
    request: Request,
    kind: str = Query(description="The workload, e.g. tracking.run."),
    user: User = Depends(get_current_user),
) -> TargetsOut:
    """The data behind the "where to run" picker for one workload.

    ``default`` is the choice remembered for this workload (``cloud`` when none
    was saved) and ``defaultDeviceId`` the remembered device when the saved
    choice names one the machine still reports. A machine's ``reason`` when it
    is not available: ``offline``, ``paused``, ``not_enough_vram``,
    ``gpus_disabled`` (every GPU was turned off on the machine),
    ``update_required`` or ``workload_not_allowed``. Each machine target lists
    its ``devices`` — the machine's reported GPUs, in order — each with its own
    ``reason`` when it cannot take this workload: ``disabled``, ``too_small``
    or ``busy`` (an offline machine's devices carry no ``freeVramMb`` and are
    never ``busy``).
    """
    job_kind = _kind_from_query(kind)
    container = request.app.state.container
    service = container.services.get("compute")
    # No machines on this server, or a kind that never runs on one: the cloud is the only place (the picker is hidden).
    if service is None or not container.settings.compute_machines_enabled or not workloads.offloadable(job_kind):
        return TargetsOut(default="cloud", targets=[TargetOut(type="cloud", available=True)])
    minimum = request.app.state.container.settings.connector_min_version
    saved = await saved_preferences(request, user.user_id)
    default = saved.get("computeTargets", {}).get(job_kind.value)
    saved_type, saved_id, saved_device = parse_saved(default)
    default = "cloud" if saved_type == "cloud" else "machine"
    descriptor = workloads.descriptor(job_kind)
    machines = [c for c in await service.list_machines(user.user_id) if not c.revoked]
    machine_targets = []
    for connector in machines:
        reason = _machine_target_reason(connector, job_kind, service, minimum)
        machine_targets.append(TargetOut(
            type="machine", machine_id=connector.connector_id, name=connector.name,
            available=reason is None, reason=reason,
            devices=_device_targets(connector, descriptor),
        ))
    # A remembered machine that was removed since reads as "any of my machines".
    if saved_id and any(t.machine_id == saved_id for t in machine_targets):
        default = f"machine:{saved_id}"
    # The remembered device is offered only while the remembered machine still reports it.
    default_device_id = None
    if saved_device and saved_id:
        remembered = next((c for c in machines if c.connector_id == saved_id), None)
        if remembered is not None and find_device(remembered.capabilities, saved_device) is not None:
            default_device_id = saved_device
    return TargetsOut(default=default, default_device_id=default_device_id,
                      targets=[TargetOut(type="cloud", available=True), *machine_targets])


# Kinds whose name and needs the generic rule below words badly: the export needs no GPU, only a Windows machine with the connector (#574).
_WORDED_WORKLOADS = {
    JobKind.MODEL_EXPORT: ("Model export", "a Windows machine with the connector"),
    JobKind.MODEL_EVALUATE: ("Model evaluation", "a Windows machine with the connector and an NVIDIA GPU with 2 GB (compute 7.5 or newer)"),
    JobKind.MODEL_PREDICT: ("Try a model", "a Windows machine with the connector and an NVIDIA GPU with 2 GB (compute 7.5 or newer)"),
}


@router.get("/workloads", response_model=list[WorkloadOut], operation_id="compute_workloads",
            summary="The workloads a machine may run")
async def workloads_list(user: User = Depends(get_current_user)) -> list[WorkloadOut]:
    """The offloadable workloads the web app may offer, with what each needs in words.

    The canary (``compute.selftest``) is not among them.
    """
    out = []
    for kind in workloads.visible_offloadable():
        if kind in _WORDED_WORKLOADS:
            name, needs = _WORDED_WORKLOADS[kind]
            out.append(WorkloadOut(kind=kind.value, name=name, needs=needs))
            continue
        descriptor = workloads.descriptor(kind)
        name = " ".join(part.capitalize() for part in kind.value.split(".")[:-1]) or kind.value
        needs = f"an NVIDIA GPU with {min_vram_mb(kind) // 1000} GB"
        if descriptor.resources is not None and descriptor.resources.min_compute_capability:
            needs += f" (compute {descriptor.resources.min_compute_capability} or newer)"
        out.append(WorkloadOut(kind=kind.value, name=name, needs=needs))
    return out
