"""Shared wire-model helpers: camelCase JSON aliases, cursor pagination, and the
placement and waiting fields every run view carries."""

from __future__ import annotations

from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

from cvf_core.domain import workloads
from occiplab_api.compute.devices import device_reason, find_device

T = TypeVar("T")


class CamelModel(BaseModel):
    """Python stays snake_case; JSON is camelCase."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class StrictRequest(CamelModel):
    """Request bodies reject unknown fields."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid")


class Page(CamelModel, Generic[T]):
    items: list[T]
    next_cursor: str | None = None


class Placement(CamelModel):
    """Where a run runs (the run views carry it; cloud runs send none)."""

    type: str
    machine_id: str | None = None
    machine_name: str | None = None
    requested: str = "any"
    device_id: str | None = None
    device_name: str | None = None


class Waiting(CamelModel):
    """Why a queued machine run is waiting (only while it is QUEUED)."""

    reason: str
    since: str | None = None


def placement_view(run: Any, machines: list[Any] | None = None) -> Placement | None:
    """Where a run runs, as the run views send it (None for a cloud run).

    ``machineId`` is the machine that holds the run (or the one it waits for);
    ``requested`` is the machine the start named, or ``"any"``. ``machines`` is
    the pool's connectors, used to look the machine's name up.
    """
    if not getattr(run, "on_machine", False):
        return None
    machine_id = getattr(run, "connector_id", "") or getattr(run, "requested_machine_id", "")
    name = None
    if machines:
        name = next((m.name for m in machines if m.connector_id == machine_id), None)
    device_id = getattr(run, "requested_device_id", "") or None
    device_name = None
    if device_id and machines:
        machine = next((m for m in machines if m.connector_id == machine_id), None)
        if machine is not None:
            gpu = find_device(machine.capabilities, device_id)
            if gpu is not None:
                device_name = str(gpu.get("name") or "") or None
    return Placement(
        type="machine",
        machine_id=machine_id or None,
        machine_name=name,
        requested=getattr(run, "requested_machine_id", "") or "any",
        device_id=device_id,
        device_name=device_name,
    )


def waiting_view(run: Any, machines: list[Any] | None) -> Waiting | None:
    """Why a queued machine run is waiting, computed from the pool's machines at read time.

    ``None`` when the run is not a queued machine run. ``machines`` is the pool's
    connectors (the compute service's list for the run's user); with none the
    reason is ``queued`` (the machines may have been removed while it waited).
    """
    state = getattr(run, "state", None)
    if state is None or state.value != "QUEUED" or not getattr(run, "on_machine", False):
        return None
    reason = "queued"
    if machines:
        wanted = getattr(run, "requested_machine_id", "")
        candidates = [m for m in machines if not m.revoked and (not wanted or m.connector_id == wanted)]
        if not candidates:
            reason = "machine_offline"
        else:
            machine = candidates[0]
            if not machine.online():
                reason = "machine_offline"
            elif _device_unavailable(run, machine):
                reason = "device_unavailable"
            elif machine.status == "paused" or machine.status == "busy":
                reason = "machine_busy"
            elif machine.preparing:
                reason = "machine_preparing"
    since = getattr(run, "queued_at", None)
    return Waiting(reason=reason, since=since.isoformat() if since else None)


def _device_unavailable(run: Any, machine: Any) -> bool:
    """True when a pinned run's device is gone from the machine's report or cannot take the workload."""
    device_id = getattr(run, "requested_device_id", "")
    if not device_id:
        return False
    gpu = find_device(machine.capabilities, device_id)
    if gpu is None:
        return True
    return device_reason(gpu, workloads.descriptor(run.kind), True) is not None
