"""The assignment: what a connector gets when it claims a run (design 02 §5).

The connector copies ``env`` into the worker's clean environment and rejects
any key outside the allowlist; the run token is not an environment variable
(the connector writes it to the worker's stdin), so it is a separate field.
"""

from __future__ import annotations

from typing import Any

from cvf_core.domain.workloads import WorkloadDescriptor
from occiplab_api.compute.devices import gpu_uuid_for
from occiplab_api.compute.run_token import mint_run_token
from occiplab_api.compute.workloads import bundle_for
from occiplab_api.dispatch.runs import RunRecord

# The only names the server may send in ``env``; the connector refuses anything else.
ENV_ALLOWLIST = (
    "WORKER_MODE",
    "WORKER_API_URL",
    "OCCIPLAB_JOB_ID",
    "OCCIPLAB_ATTEMPT_ID",
    "OCCIPLAB_KIND",
    "OCCIPLAB_WORKER_ID",
)

# The offer: what the connector can take right now (the ``assignments:next`` body).
Offer = dict[str, Any]


def choose_gpus(offer: Offer, descriptor: WorkloadDescriptor, device_id: str = "") -> list[str]:
    """The GPUs a run takes, by UUID: the most free VRAM first, each meeting the
    descriptor's per-GPU minimum, as many as the descriptor asks (none for a CPU-only workload).

    UUIDs, not indexes: ``nvidia-smi`` numbers GPUs by PCI bus and CUDA by
    speed, so on a mixed machine index 0 can be two different cards.

    A pinned run (``device_id`` non-empty) takes exactly that GPU, and only when
    the offer holds it with enough free memory; otherwise it takes none.
    """
    if descriptor.resources is None or descriptor.resources.gpus <= 0:
        return []
    if device_id:
        pinned = gpu_uuid_for(device_id)
        for g in offer.get("freeGpus") or []:
            if (isinstance(g, dict) and str(g.get("uuid") or "") == pinned
                    and int(g.get("freeVramMb") or 0) >= descriptor.resources.min_vram_mb):
                return [pinned]
        return []
    need = descriptor.resources.gpus
    minimum = descriptor.resources.min_vram_mb
    by_uuid = {
        str(g["uuid"]): int(g.get("freeVramMb") or 0)
        for g in offer.get("freeGpus") or []
        if isinstance(g, dict) and g.get("uuid")
    }
    meeting = [uuid for uuid, free in by_uuid.items() if free >= minimum]
    meeting.sort(key=lambda uuid: by_uuid[uuid], reverse=True)
    return meeting[:need]


def build_assignment(
    *,
    run: RunRecord,
    connector_id: str,
    descriptor: WorkloadDescriptor,
    offer: Offer,
    api_public_url: str,
    signing_key: str,
    lease_seconds: int,
    bundle_key: str = "",
) -> dict[str, Any]:
    """The assignment document for a claimed run.

    The run token is minted only here, on a successful claim: it names the
    run and the claim (``try`` = the run's dequeue count), so it dies with the
    run and every earlier try's token.
    """
    resources = descriptor.resources
    assert resources is not None  # an offloadable kind always declares resources
    role = descriptor.runtime
    bundle = bundle_for(role)
    gpu_uuids = choose_gpus(offer, descriptor, run.requested_device_id)
    env = {
        "WORKER_MODE": "assigned",
        "WORKER_API_URL": api_public_url,
        "OCCIPLAB_JOB_ID": run.job_id,
        "OCCIPLAB_ATTEMPT_ID": run.attempt_id,
        "OCCIPLAB_KIND": run.kind.value,
        "OCCIPLAB_WORKER_ID": f"connector:{connector_id}",
    }
    assert set(env) == set(ENV_ALLOWLIST)
    return {
        "jobId": run.job_id,
        "attemptId": run.attempt_id,
        "kind": run.kind.value,
        "runtime": {
            "type": "bundle",
            "role": role,
            # No published bundle yet (a development checkout): the connector reports bundle_invalid.
            "version": str(bundle["version"]) if bundle else "0.0.0",
            "manifestSha256": str(bundle["manifestSha256"]) if bundle else "",
            # The content key of this version's encrypted code layer: given only here, to the machine that was just assigned the run.
            "bundleKey": bundle_key,
        },
        "gpuUuids": gpu_uuids,
        "limits": {
            "maxRuntimeMinutes": descriptor.max_runtime_minutes,
            "ramMb": resources.min_ram_mb,
            "scratchGb": resources.scratch_gb,
        },
        "env": env,
        "runToken": mint_run_token(
            signing_key,
            connector_id=connector_id,
            job_id=run.job_id,
            attempt_id=run.attempt_id,
            try_number=run.dequeue_count,
            kind=run.kind.value,
            lifetime_seconds=lease_seconds,
        ),
        "scratchGb": resources.scratch_gb,
        "cancelGraceSeconds": descriptor.cancel_grace_seconds,
    }


__all__ = ["ENV_ALLOWLIST", "Offer", "build_assignment", "choose_gpus"]
