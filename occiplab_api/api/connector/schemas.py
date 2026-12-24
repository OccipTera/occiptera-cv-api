"""Wire models for the connector API (``/connector/v1``).

The router is excluded from the public OpenAPI (like the worker API); these
models are pinned by the contract tests instead.
"""

from __future__ import annotations

from typing import Any

from occiplab_api.api.schemas import CamelModel, StrictRequest


class MachineInfo(StrictRequest):
    name: str = ""
    os: str = ""
    os_version: str = ""
    arch: str = ""
    connector_version: str = ""


class PairRequest(StrictRequest):
    code: str
    machine: MachineInfo


class PairResponse(CamelModel):
    connector_id: str
    pool_id: str
    credential: str
    api_base_url: str
    web_url: str | None = None


class Gpu(StrictRequest):
    index: int = 0
    uuid: str
    name: str = ""
    vram_mb: int = 0
    free_vram_mb: int = 0
    compute_capability: str = ""
    driver: str = ""


class RunningRun(StrictRequest):
    job_id: str
    attempt_id: str
    container_state: str = ""


class Preparing(StrictRequest):
    role: str = ""
    version: str = ""
    done_mb: int = 0
    total_mb: int = 0


class HeartbeatRequest(StrictRequest):
    connector_version: str = ""
    status: str = "idle"
    running: list[RunningRun] = []
    preparing: Preparing | None = None
    capabilities: dict[str, Any] = {}


class ConnectorRunInfo(CamelModel):
    """One run this connector holds, as the heartbeat answer names it (for the connector's window)."""

    attempt_id: str
    kind: str
    job_name: str | None = None
    percent: float | None = None
    stage: str | None = None
    current_frame: int | None = None
    total_frames: int | None = None


class HeartbeatResponse(CamelModel):
    min_connector_version: str
    # The long-poll window the server holds for work (the connector's next poll).
    poll_seconds: int
    heartbeat_seconds: int
    revoked: bool
    message: str | None = None
    kinds: list[str] = []
    bundles: dict[str, str] = {}
    runs: list[ConnectorRunInfo] = []


class FreeGpu(StrictRequest):
    uuid: str
    free_vram_mb: int = 0


class OfferRequest(StrictRequest):
    free_gpus: list[FreeGpu] = []
    free_ram_mb: int = 0
    free_disk_gb: int = 0
    free_slots: int = 0
    roles: list[str] = []
    kinds: list[str] = []


class ReleaseRequest(StrictRequest):
    reason: str = ""


class StoppedRequest(StrictRequest):
    exit_code: int = 0
    reason: str = ""
    log_tail: str = ""


class Assignment(CamelModel):
    job_id: str
    attempt_id: str
    kind: str
    runtime: dict[str, Any]
    gpu_uuids: list[str]
    limits: dict[str, Any]
    env: dict[str, str]
    run_token: str
    scratch_gb: int
    cancel_grace_seconds: int | None = None


__all__ = [
    "ConnectorRunInfo",
    "Assignment",
    "FreeGpu",
    "Gpu",
    "HeartbeatRequest",
    "HeartbeatResponse",
    "MachineInfo",
    "OfferRequest",
    "PairRequest",
    "PairResponse",
    "Preparing",
    "ReleaseRequest",
    "RunningRun",
    "StoppedRequest",
]
