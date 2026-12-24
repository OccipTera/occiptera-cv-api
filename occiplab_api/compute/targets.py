"""Where a started run goes: the request's ``target``, resolved to a placement (design 01 §4.1, rules 1 to 5).

One shared request model, :class:`ComputeTarget`, and one function, :func:`resolve_placement`, serve every start route, so a
new workload's start route adds one parameter and no compute code. Nothing here names a workload: whether a kind may run on
a machine is its declaration (``workloads.offloadable``).
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import HTTPException
from pydantic import Field, model_validator

from cvf_core.domain import workloads
from cvf_core.queue.messages import JobKind
from occiplab_api.api.schemas import StrictRequest
from occiplab_api.compute.devices import DEVICE_ID_MAX, DEVICE_ID_PATTERN, device_reason, find_device
from occiplab_api.compute.placement import CLOUD, MACHINE, Placement


class ComputeTarget(StrictRequest):
    """``{"type": "cloud"}`` or ``{"type": "machine", "machineId": "AG…", "deviceId": "GPU-…"}``
    (no machine id = any of my machines; a device id pins one GPU of that machine)."""

    type: Literal["cloud", "machine"]
    machine_id: str | None = Field(default=None, min_length=1, max_length=64)
    device_id: str | None = Field(default=None, pattern=DEVICE_ID_PATTERN, max_length=DEVICE_ID_MAX)

    @model_validator(mode="after")
    def _device_needs_a_machine(self) -> "ComputeTarget":
        if self.device_id is not None and (self.type == "cloud" or not self.machine_id):
            raise ValueError("deviceId needs a machineId")
        return self


class TargetNotAllowed(Exception):
    """The workload is not declared for machines, or the machine does not allow it (HTTP 422)."""


class MachineNotFound(Exception):
    """The machine is not in the user's pool, or was removed (HTTP 404: ids are not probe-able)."""


class NoMachines(Exception):
    """The user asked for a machine but has none (HTTP 409)."""


class DeviceNotFound(Exception):
    """The pinned device is not one of the chosen machine's reported GPUs (HTTP 404)."""


class DeviceUnavailable(Exception):
    """The pinned device cannot take this workload right now (``reason``: ``disabled``, ``too_small`` or ``busy``)."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


# The HTTP answer for each device refusal reason; the problem-code table maps the details to codes.
_DEVICE_UNAVAILABLE: dict[str, tuple[int, str]] = {
    "disabled": (409, "device turned off"),
    "busy": (409, "device busy"),
    "too_small": (422, "device too small"),
}


def to_http(exc: Exception) -> HTTPException:
    """The HTTP answer for a resolution failure; the details are phrases the problem-code table maps to stable codes."""
    if isinstance(exc, TargetNotAllowed):
        return HTTPException(status_code=422, detail="target not allowed for this kind of run")
    if isinstance(exc, MachineNotFound):
        return HTTPException(status_code=404, detail="machine not found")
    if isinstance(exc, NoMachines):
        return HTTPException(status_code=409, detail="no machines are paired")
    if isinstance(exc, DeviceNotFound):
        return HTTPException(status_code=404, detail="device not found")
    if isinstance(exc, DeviceUnavailable):
        status, detail = _DEVICE_UNAVAILABLE[exc.reason]
        return HTTPException(status_code=status, detail=detail)
    raise exc


def parse_saved(saved: str | None) -> tuple[str, str | None, str | None]:
    """A remembered choice as ``(type, machine id, device id)``: ``cloud``, ``machine`` (any machine),
    ``machine:<id>`` or ``machine:<id>:<deviceId>``.

    The device id is everything after the first ``:`` of the machine part, so it may itself contain ``:``.
    Anything else reads as the cloud, so an old or odd stored value never fails a start.
    """
    if saved == MACHINE:
        return MACHINE, None, None
    if saved and saved.startswith(MACHINE + ":") and len(saved) > len(MACHINE) + 1:
        machine_id, sep, device_id = saved[len(MACHINE) + 1:].partition(":")
        return MACHINE, machine_id, device_id or None
    return CLOUD, None, None


async def resolve_placement(
    kind: JobKind, target: ComputeTarget | None, user_id: int, *, compute: Any, saved: str | None = None,
) -> Placement:
    """The placement for a run about to start.

    1. The request's target; with none, the user's saved choice for this kind (``saved``: ``"cloud"``, ``"machine"``,
       ``"machine:<id>"`` or ``"machine:<id>:<deviceId>"``); with none, the cloud.
    2. A machine for a kind whose declaration does not list ``machine``: :class:`TargetNotAllowed`.
    3. A machine id that is not one of the user's active machines: :class:`MachineNotFound`.
    4. A machine when the user has none: :class:`NoMachines`.
    5. A pinned device the chosen machine does not report: :class:`DeviceNotFound`; one it reports but cannot take
       right now: :class:`DeviceUnavailable`. Only an explicit ``target.deviceId`` raises: a saved device that fails
       falls back to the same machine with no device, then to today's fallbacks.
    6. A machine that is offline is accepted: the run waits for it.

    A *saved* choice that no longer works (the machine was removed, the kind was switched off, the device is gone)
    quietly falls back: the user did not ask for it this time, so it must not fail the start.
    """
    explicit = target is not None
    saved_type, saved_id, saved_device = parse_saved(saved)
    wanted = target.type if target is not None else saved_type
    if wanted == CLOUD:
        return Placement()
    machine_id = target.machine_id if target is not None else saved_id
    device_id = target.device_id if target is not None else saved_device
    try:
        return await _machine_placement(kind, machine_id, user_id, compute, device_id=device_id or "")
    except (TargetNotAllowed, MachineNotFound, NoMachines, DeviceNotFound, DeviceUnavailable):
        if explicit:
            raise
        if machine_id:
            # The remembered machine or device no longer works: first the same machine with no device,
            # then any other machine of the user's will do.
            try:
                return await _machine_placement(kind, machine_id, user_id, compute)
            except (TargetNotAllowed, MachineNotFound, NoMachines, DeviceNotFound, DeviceUnavailable):
                pass
            try:
                return await _machine_placement(kind, None, user_id, compute)
            except (TargetNotAllowed, MachineNotFound, NoMachines):
                pass
        return Placement()


async def _machine_placement(
    kind: JobKind, machine_id: str | None, user_id: int, compute: Any, device_id: str = "",
) -> Placement:
    if compute is None or not workloads.offloadable(kind):
        # Machines are off, or the kind never runs on one: the second is a refusal, the first means there is nothing to pick.
        if compute is not None:
            raise TargetNotAllowed()
        raise NoMachines()
    machines = [m for m in await compute.list_machines(user_id) if not m.revoked]
    if not machines:
        # A machine id is looked up first: someone else's id is "not found" whether or not this user has machines of their own.
        raise MachineNotFound() if machine_id else NoMachines()
    allowing = [m for m in machines if kind.value in compute.allowed_kinds_for(m)]
    if machine_id:
        chosen = next((m for m in machines if m.connector_id == machine_id), None)
        if chosen is None:
            raise MachineNotFound()
        if chosen not in allowing:
            raise TargetNotAllowed()
        if device_id:
            # The pin is looked up in the chosen machine's own GPUs only: a device of machine A sent with
            # machine B's id is not found.
            gpu = find_device(chosen.capabilities, device_id)
            if gpu is None:
                raise DeviceNotFound()
            reason = device_reason(gpu, workloads.descriptor(kind), chosen.online())
            if reason is not None:
                raise DeviceUnavailable(reason)
        return Placement(MACHINE, chosen.pool_id, chosen.connector_id, device_id)
    if not allowing:
        raise TargetNotAllowed()
    return Placement(MACHINE, allowing[0].pool_id, "")


__all__ = [
    "ComputeTarget", "DeviceNotFound", "DeviceUnavailable", "MachineNotFound", "NoMachines", "TargetNotAllowed",
    "parse_saved", "resolve_placement", "to_http",
]
