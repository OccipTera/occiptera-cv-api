"""The device pin helpers: a reported GPU's id, finding it among the machine's GPUs, and why it cannot take a workload."""

from __future__ import annotations

from types import SimpleNamespace

from occiplab_api.compute.devices import device_id_of, device_reason, find_device, gpu_uuid_for


def gpu(uuid="GPU-0", vram_mb=24576, free_vram_mb=21000, disabled=False):
    return {"uuid": uuid, "name": "RTX 3090", "vramMb": vram_mb, "freeVramMb": free_vram_mb, "disabled": disabled}


def descriptor(min_vram_mb):
    return SimpleNamespace(resources=SimpleNamespace(min_vram_mb=min_vram_mb))


NO_RESOURCES = SimpleNamespace(resources=None)


def test_a_devices_id_is_its_uuid_and_the_uuid_for_is_the_identity():
    assert device_id_of(gpu(uuid="GPU-42")) == "GPU-42"
    assert gpu_uuid_for("GPU-42") == "GPU-42"


def test_find_device_searches_the_reported_gpus_only():
    caps = {"gpus": [gpu(uuid="GPU-0"), gpu(uuid="GPU-1")]}
    assert find_device(caps, "GPU-1")["uuid"] == "GPU-1"
    assert find_device(caps, "GPU-2") is None
    assert find_device(None, "GPU-0") is None
    assert find_device({}, "GPU-0") is None


def test_a_disabled_gpu_is_refused_first_whatever_else_is_wrong_with_it():
    # disabled beats too_small and busy, online or not
    assert device_reason(gpu(vram_mb=1024, free_vram_mb=0, disabled=True), descriptor(6000), True) == "disabled"
    assert device_reason(gpu(vram_mb=1024, free_vram_mb=0, disabled=True), descriptor(6000), False) == "disabled"


def test_too_small_is_judged_on_the_gpus_own_memory_even_when_the_machine_is_offline():
    assert device_reason(gpu(vram_mb=4096, free_vram_mb=21000), descriptor(6000), False) == "too_small"
    assert device_reason(gpu(vram_mb=4096, free_vram_mb=21000), descriptor(6000), True) == "too_small"


def test_busy_is_judged_only_while_the_machine_is_online():
    # The GPU has the memory, but the free memory is below what the workload needs.
    assert device_reason(gpu(vram_mb=24576, free_vram_mb=4096), descriptor(6000), True) == "busy"
    # An offline machine's free memory is stale: busy is not judged.
    assert device_reason(gpu(vram_mb=24576, free_vram_mb=4096), descriptor(6000), False) is None


def test_a_workload_with_no_resources_can_only_be_refused_because_a_gpu_is_disabled():
    assert device_reason(gpu(vram_mb=0, free_vram_mb=0), NO_RESOURCES, True) is None
    assert device_reason(gpu(vram_mb=0, free_vram_mb=0, disabled=True), NO_RESOURCES, True) == "disabled"


def test_a_gpu_with_the_memory_and_the_free_memory_is_available():
    assert device_reason(gpu(), descriptor(6000), True) is None