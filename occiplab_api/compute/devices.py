"""The device pin: the optional ``target.deviceId`` a start request may carry.

A machine reports its GPUs in its heartbeat capabilities (``capabilities["gpus"]``,
each entry a dict with ``uuid``, ``name``, ``vramMb``, ``freeVramMb`` and
``disabled``). A device id is the GPU's uuid: a start request that pins one is
checked against the chosen machine's own GPUs only, and the targets list shows
each machine's devices with the reason a device cannot take a workload.
"""

from __future__ import annotations

from typing import Any

# A device id is a GPU uuid: a letter or digit, then letters, digits and ``._:/-``.
DEVICE_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:/-]*$"
DEVICE_ID_MAX = 128


def device_id_of(gpu: dict) -> str:
    """The id a start request pins a device by: the GPU's uuid."""
    return str(gpu["uuid"])


def gpu_uuid_for(device_id: str) -> str:
    """The uuid a device id names: the id is the uuid."""
    return device_id


def find_device(capabilities: dict | None, device_id: str) -> dict | None:
    """The machine's reported GPU with this device id, or None when the machine does not report it."""
    for gpu in (capabilities or {}).get("gpus") or []:
        if isinstance(gpu, dict) and device_id_of(gpu) == device_id:
            return gpu
    return None


def device_reason(gpu: dict, descriptor: Any, online: bool) -> str | None:
    """Why this GPU cannot take the workload right now, or None when it can.

    ``disabled`` first, then ``too_small`` (the GPU's memory is below what the
    workload needs), then ``busy`` — judged only while the machine is online,
    because an offline machine's free memory is stale. When the workload declares
    no resources, only ``disabled`` can apply.
    """
    min_vram_mb = descriptor.resources.min_vram_mb if descriptor.resources is not None else 0
    if gpu.get("disabled") is True:
        return "disabled"
    if int(gpu.get("vramMb") or 0) < min_vram_mb:
        return "too_small"
    if online and int(gpu.get("freeVramMb") or 0) < min_vram_mb:
        return "busy"
    return None


__all__ = [
    "DEVICE_ID_MAX", "DEVICE_ID_PATTERN", "device_id_of", "device_reason", "find_device", "gpu_uuid_for",
]