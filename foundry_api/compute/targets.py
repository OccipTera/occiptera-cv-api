"""Where a started run goes: the request's ``target``, resolved to a placement (design 01 §4.1, rules 1 to 5).

One shared request model, :class:`ComputeTarget`, and one function, :func:`resolve_placement`, serve every start route, so a
new workload's start route adds one parameter and no compute code. Nothing here names a workload: whether a kind may run on
a machine is its declaration (``workloads.offloadable``).
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import HTTPException
from pydantic import Field

from cvf_core.domain import workloads
from cvf_core.queue.messages import JobKind
from foundry_api.api.schemas import StrictRequest
from foundry_api.compute.placement import CLOUD, MACHINE, Placement


class ComputeTarget(StrictRequest):
    """``{"type": "cloud"}`` or ``{"type": "machine", "machineId": "AG…"}`` (no id = any of my machines)."""

    type: Literal["cloud", "machine"]
    machine_id: str | None = Field(default=None, min_length=1, max_length=64)


class TargetNotAllowed(Exception):
    """The workload is not declared for machines, or the machine does not allow it (HTTP 422)."""


class MachineNotFound(Exception):
    """The machine is not in the user's pool, or was removed (HTTP 404: ids are not probe-able)."""


class NoMachines(Exception):
    """The user asked for a machine but has none (HTTP 409)."""


def to_http(exc: Exception) -> HTTPException:
    """The HTTP answer for a resolution failure; the details are phrases the problem-code table maps to stable codes."""
    if isinstance(exc, TargetNotAllowed):
        return HTTPException(status_code=422, detail="target not allowed for this kind of run")
    if isinstance(exc, MachineNotFound):
        return HTTPException(status_code=404, detail="machine not found")
    if isinstance(exc, NoMachines):
        return HTTPException(status_code=409, detail="no machines are paired")
    raise exc


def parse_saved(saved: str | None) -> tuple[str, str | None]:
    """A remembered choice as ``(type, machine id)``: ``cloud``, ``machine`` (any machine) or ``machine:<id>``.

    Anything else reads as the cloud, so an old or odd stored value never fails a start.
    """
    if saved == MACHINE:
        return MACHINE, None
    if saved and saved.startswith(MACHINE + ":") and len(saved) > len(MACHINE) + 1:
        return MACHINE, saved[len(MACHINE) + 1:]
    return CLOUD, None


async def resolve_placement(
    kind: JobKind, target: ComputeTarget | None, user_id: int, *, compute: Any, saved: str | None = None,
) -> Placement:
    """The placement for a run about to start.

    1. The request's target; with none, the user's saved choice for this kind (``saved``: ``"cloud"``, ``"machine"`` or ``"machine:<id>"``);
       with none, the cloud.
    2. A machine for a kind whose declaration does not list ``machine``: :class:`TargetNotAllowed`.
    3. A machine id that is not one of the user's active machines: :class:`MachineNotFound`.
    4. A machine when the user has none: :class:`NoMachines`.
    5. A machine that is offline is accepted: the run waits for it.

    A *saved* choice that no longer works (the machine was removed, the kind was switched off) quietly falls back to the
    cloud: the user did not ask for it this time, so it must not fail the start.
    """
    explicit = target is not None
    saved_type, saved_id = parse_saved(saved)
    wanted = target.type if target is not None else saved_type
    if wanted == CLOUD:
        return Placement()
    machine_id = target.machine_id if target is not None else saved_id
    try:
        return await _machine_placement(kind, machine_id, user_id, compute)
    except (TargetNotAllowed, MachineNotFound, NoMachines):
        if explicit:
            raise
        if machine_id:
            # The remembered machine was removed or no longer takes this kind: any other machine of the user's will do.
            try:
                return await _machine_placement(kind, None, user_id, compute)
            except (TargetNotAllowed, MachineNotFound, NoMachines):
                pass
        return Placement()


async def _machine_placement(kind: JobKind, machine_id: str | None, user_id: int, compute: Any) -> Placement:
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
        return Placement(MACHINE, chosen.pool_id, chosen.connector_id)
    if not allowing:
        raise TargetNotAllowed()
    return Placement(MACHINE, allowing[0].pool_id, "")


__all__ = [
    "ComputeTarget", "MachineNotFound", "NoMachines", "TargetNotAllowed", "parse_saved", "resolve_placement", "to_http",
]
