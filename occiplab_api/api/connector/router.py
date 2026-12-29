"""The connector API (``/connector/v1``): pairing, heartbeats and work.

The connector's own credential (``Authorization: Connector <credential>``)
authenticates every route but ``pair`` (the code is the proof there). Excluded
from the public OpenAPI, like the worker API; the contract tests pin it.

The hold in ``assignments:next`` (long poll) and the ``pollSeconds`` it reports
are read from ``app.state`` (``connector_hold_seconds`` / ``connector_poll_seconds``)
so tests run in milliseconds; the defaults are the production ones.
"""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response

from cvf_core.domain import workloads
from cvf_core.domain.state_machine import TERMINAL, RunState
from cvf_core.queue.messages import JobKind
from cvf_core.settings.tunables import get_tunables
from occiplab_api.activity import KIND_NAMES
from occiplab_api.api.connector.auth import get_compute_service, require_connector
from occiplab_api.api.connector.schemas import (
    Assignment,
    ConnectorRunInfo,
    HeartbeatRequest,
    HeartbeatResponse,
    OfferRequest,
    PairRequest,
    PairResponse,
    ReleaseRequest,
    StoppedRequest,
)
from occiplab_api.audit import audit
from occiplab_api.compute.assignment import build_assignment
from occiplab_api.compute.bundle_store import BundleUnavailable
from occiplab_api.compute.devices import gpu_uuid_for
from occiplab_api.compute.models import ConnectorRecord
from occiplab_api.compute.service import MachineNotFoundError, PairingCodeInvalid
from occiplab_api.compute.workloads import bundle_for
from occiplab_api.dispatch.runs import RunRecord, utcnow
from occiplab_api.dispatch.service import RunConflict, RunNotFound, RunService
from occiplab_api.progress import overall_percent

logger = logging.getLogger(__name__)

# A held poll re-reads the line on this interval even without a signal (Redis down, missed message).
DEFAULT_HOLD_SECONDS = 10.0
DEFAULT_POLL_SECONDS = 25
DEFAULT_HEARTBEAT_SECONDS = 30

# The safe message per stop reason (a fixed text; the connector's log tail is never stored or logged).
_STOP_MESSAGES = {
    "crashed": "The run stopped on the machine (the worker crashed).",
    "oom": "The run stopped on the machine (it ran out of memory).",
    "timeout": "The run stopped on the machine (it reached its time limit).",
    "cancelled": "The run was cancelled on the machine.",
    "disk_limit": "The run stopped on the machine (it used more disk space than its limit).",
}
_RETRYABLE_STOPS = {"crashed", "oom"}


def _get_runs(request: Request) -> RunService:
    service = request.app.state.container.services.get("runs")
    if service is None:
        raise HTTPException(status_code=503, detail="Job dispatch is not configured.")
    return service


def _hold_seconds(request: Request) -> float:
    value = getattr(request.app.state, "connector_hold_seconds", None)
    return float(value) if value is not None else DEFAULT_HOLD_SECONDS


def _poll_seconds(request: Request) -> float:
    """The long-poll window (the hold is capped by it); injectable for tests."""
    value = getattr(request.app.state, "connector_poll_seconds", None)
    return float(value) if value is not None else float(DEFAULT_POLL_SECONDS)


def _heartbeat_seconds(request: Request) -> int:
    return int(get_tunables().dispatch_heartbeat_seconds)


MAX_RUNS_IN_ANSWER = 8
JOB_NAME_CHARS = 80
# Attempts whose wait for the runtime was already logged (bounded: the oldest half goes when it is full).
_WAITED_LOGGED: dict[str, None] = {}
_WAITED_LOGGED_MAX = 512


def _log_waited_for_runtime(connector: ConnectorRecord, role: str, attempt_id: str) -> None:
    """Measurement: a claimed run whose machine is still downloading its runtime. Once per attempt."""
    if attempt_id in _WAITED_LOGGED:
        return
    if len(_WAITED_LOGGED) >= _WAITED_LOGGED_MAX:
        for key in list(_WAITED_LOGGED)[: _WAITED_LOGGED_MAX // 2]:
            del _WAITED_LOGGED[key]
    _WAITED_LOGGED[attempt_id] = None
    logger.info(
        "connector.run_waited_for_runtime connector_id=%s role=%s attempt_id=%s",
        connector.connector_id, role, attempt_id,
    )


async def _run_infos(request: Request, connector: ConnectorRecord, body: HeartbeatRequest) -> list[ConnectorRunInfo]:
    """The runs this connector holds, named for its window.

    Built only from what the machine says it is running, one point read each. A run
    that is not this connector's, is finished or cannot be read is left out silently
    (ids must not be probe-able).
    """
    runs = request.app.state.container.services.get("runs")
    jobs = request.app.state.container.services.get("job")
    if runs is None:
        return []
    infos: list[ConnectorRunInfo] = []
    for item in body.running[:MAX_RUNS_IN_ANSWER]:
        try:
            run = await runs.get(item.job_id, item.attempt_id)
            if run.connector_id != connector.connector_id or run.pool_id != connector.pool_id or run.state in TERMINAL:
                continue
            name = None
            if jobs is not None:
                job = await jobs.get_job(run.job_id)
                if job is not None:
                    name = jobs.display_name(job)[:JOB_NAME_CHARS]
            infos.append(ConnectorRunInfo(
                attempt_id=run.attempt_id,
                kind=KIND_NAMES.get(run.kind, run.kind.value),
                job_name=name,
                percent=overall_percent(run.state, run.stage, run.progress),
                stage=run.stage or None,
                current_frame=run.current_frame,
                total_frames=run.total_frames,
            ))
        except Exception:  # noqa: BLE001 - a lookup that fails drops that entry only
            continue
    return infos


async def _evaluation_owner_ok(
    request: Request, runs: RunService, job_id: str, attempt_id: str, kind: JobKind = JobKind.MODEL_EVALUATE,
) -> bool | None:
    """At claim: the run's user still owns the model run its request names (the artifact scope cannot see that); a try-out also needs its record.

    True: owner. False: not the owner (stop the run). None: could not be checked (leave the run queued for the next poll).
    """
    from occiplab_api.services.evaluation_service import service_for

    try:
        run = await runs.get(job_id, attempt_id)
    except RunNotFound:
        return False
    except Exception:  # noqa: BLE001 - could not read the run row
        logger.warning("Evaluation %s: run row not read at claim", attempt_id, exc_info=True)
        return None
    if kind is JobKind.MODEL_PREDICT:
        from occiplab_api.services.prediction_service import service_for as prediction_service_for

        return await prediction_service_for(request.app.state.container).claim_allowed(run)
    return await service_for(request.app.state.container).claim_allowed(run)


def build_router() -> APIRouter:
    router = APIRouter(prefix="/connector/v1", include_in_schema=False, tags=["Connector"])

    # -- pairing ---------------------------------------------------------------

    @router.post("/pair", status_code=201, response_model=PairResponse)
    async def pair(body: PairRequest, request: Request) -> PairResponse:
        """Pair a machine with a code. No credential yet: the code is the proof."""
        service = get_compute_service(request)
        settings = request.app.state.container.settings
        if not settings.api_public_url:
            raise HTTPException(status_code=503, detail="Pairing is not configured.")
        try:
            paired = await service.pair(body.code, body.machine.model_dump(by_alias=True))
        except PairingCodeInvalid as exc:
            raise HTTPException(status_code=400, detail="pairing code invalid") from exc
        return PairResponse(
            connector_id=paired.connector.connector_id,
            pool_id=paired.pool_id,
            credential=paired.credential,
            api_base_url=settings.api_public_url,
            web_url=settings.web_app_url if settings.web_app_url.startswith("https://") else None,
        )

    @router.post("/unpair", status_code=204)
    async def unpair(request: Request, connector: ConnectorRecord = Depends(require_connector)):
        """The machine removes itself. Only the caller: its identity is the credential, there is no id to send.

        Revoking is idempotent in the service; a second call with the same credential is already refused as revoked (401).
        """
        service = get_compute_service(request)
        try:
            await service.revoke(connector.pool_id, connector.connector_id)
        except MachineNotFoundError as exc:
            raise HTTPException(status_code=404, detail="connector not found") from exc
        return Response(status_code=204)

    # -- heartbeat ---------------------------------------------------------------

    @router.post("/heartbeat", response_model=HeartbeatResponse)
    async def heartbeat(body: HeartbeatRequest, request: Request,
                        connector: ConnectorRecord = Depends(require_connector)) -> HeartbeatResponse:
        """A machine checks in: last seen, status, preparing, and capabilities when they changed."""
        service = get_compute_service(request)
        settings = request.app.state.container.settings
        try:
            updated = await service.heartbeat(connector, body.model_dump(by_alias=True))
        except MachineNotFoundError as exc:
            raise HTTPException(status_code=404, detail="connector not found") from exc
        minimum = settings.connector_min_version
        kinds = service.allowed_kinds_for(updated)
        # The bundle versions the server expects for the workloads this machine is allowed.
        bundles: dict[str, str] = {}
        for kind in kinds:
            bundle = bundle_for(workloads.descriptor(kind).runtime)
            if bundle is not None:
                bundles[workloads.descriptor(kind).runtime] = str(bundle["version"])
        run_infos = await _run_infos(request, connector, body)
        preparing = body.preparing
        if run_infos and preparing is not None and preparing.total_mb > 0 and preparing.done_mb < preparing.total_mb:
            for info in run_infos:
                _log_waited_for_runtime(updated, preparing.role, info.attempt_id)
        return HeartbeatResponse(
            min_connector_version=minimum,
            poll_seconds=int(_poll_seconds(request)),
            heartbeat_seconds=_heartbeat_seconds(request),
            revoked=updated.revoked,
            # A below-minimum machine is told to update here; its polls then answer 426.
            message="update_required" if service.update_required(updated, minimum) else None,
            kinds=kinds,
            bundles=bundles,
            runs=run_infos,
        )

    # -- work ---------------------------------------------------------------------

    @router.post("/assignments:next")
    async def assignments_next(body: OfferRequest, request: Request,
                               connector: ConnectorRecord = Depends(require_connector)):
        """The next run for this machine (long poll): an assignment, or 204 when nothing to do."""
        service = get_compute_service(request)
        settings = request.app.state.container.settings
        runs = _get_runs(request)
        if service.update_required(connector, settings.connector_min_version):
            raise HTTPException(status_code=426, detail="update required")
        held_out = service.busy_until(connector)
        if held_out is not None:
            # Held out after repeated releases: answer like an empty poll (after the wait, so it does not spin).
            seconds = min(_poll_seconds(request), max(0.0, (held_out - utcnow()).total_seconds()))
            await asyncio.sleep(seconds)
            return Response(status_code=204)

        loop = asyncio.get_running_loop()
        deadline = loop.time() + _poll_seconds(request)
        signal = request.app.state.container.services.get("compute_signal")
        while True:
            # A poll whose client has gone (a connector that was stopped or lost its connection while this request was held) must not claim
            # work: the run would be claimed for a connector that can never start it, and wait for its lease to run out.
            if await request.is_disconnected():
                return Response(status_code=204)
            assignment = await _take_next(service, runs, request, connector, body)
            if assignment is not None:
                return assignment
            remaining = deadline - loop.time()
            if remaining <= 0:
                return Response(status_code=204)
            # Hold: a new row in the pool's line wakes the wait; the timeout is the fallback re-read.
            if signal is not None:
                await signal.wait(connector.pool_id, min(_hold_seconds(request), remaining))
            else:
                await asyncio.sleep(min(_hold_seconds(request), remaining))

    @router.post("/assignments/{attempt_id}/release", status_code=204)
    async def release(attempt_id: str, body: ReleaseRequest, request: Request,
                      connector: ConnectorRecord = Depends(require_connector)):
        """A claimed run that never started: back in the line, the try given back."""
        service = get_compute_service(request)
        runs = _get_runs(request)
        run = await _find_run_for_connector(runs, connector, attempt_id)
        await service.release(connector.pool_id, connector.connector_id, run.job_id, attempt_id)
        return Response(status_code=204)

    @router.post("/assignments/{attempt_id}/stopped", status_code=204)
    async def stopped(attempt_id: str, body: StoppedRequest, request: Request,
                      connector: ConnectorRecord = Depends(require_connector)):
        """The container exited without reporting complete/fail: end the run safely.

        ``user_stopped`` ends it as CANCELLED (never a failure, never retried);
        the other reasons fail it with a safe fixed message. The log tail is
        never stored or logged.
        """
        service = get_compute_service(request)
        runs = _get_runs(request)
        run = await _find_run_for_connector(runs, connector, attempt_id)
        worker_id = f"connector:{connector.connector_id}"
        if body.reason == "user_stopped":
            # The user chose Stop on the machine: a cancel, never a failure. A running run goes
            # CANCELLING and the stop acks it (the message is the machine's); a waiting run is
            # cancelled straight away.
            await runs.request_cancel(run.job_id, attempt_id, force=False)
            try:
                fresh = await runs.get(run.job_id, attempt_id)
            except RunNotFound:
                fresh = None
            if fresh is not None and fresh.state is RunState.CANCELLING:
                await runs.fail(
                    run.job_id, attempt_id, worker_id,
                    safe_message=f"Stopped on {connector.name}", retryable=False, cancelled=True,
                )
        else:
            message = _STOP_MESSAGES.get(body.reason, "The run stopped on the machine.")
            await runs.fail(
                run.job_id, attempt_id, worker_id, safe_message=message,
                retryable=body.reason in _RETRYABLE_STOPS,
            )
        await service.reset_release_streak(connector.pool_id, connector.connector_id)
        return Response(status_code=204)

    # -- bundles ---------------------------------------------------------------------

    @router.get("/bundles/{role}")
    async def bundle(role: str, request: Request, platform: str = Query(min_length=1, max_length=32),
                     connector: ConnectorRecord = Depends(require_connector)):
        """The signed manifest of the bundle a role runs and 30-minute links to its layers in the private store.

        There is no public registry and no public URL: only a paired, active connector gets links. A connector that finds a link
        expired mid-download asks again and carries on from the bytes it has.
        """
        store = request.app.state.container.services.get("bundle_store")
        if store is None:
            raise HTTPException(status_code=404, detail="bundle not found")
        try:
            found = await store.links_for(role, platform, connector.connector_id)
        except BundleUnavailable as exc:
            raise HTTPException(status_code=503, detail="The bundle store is not available right now.") from exc
        if found is None:
            raise HTTPException(status_code=404, detail="bundle not found")
        return found

    # -- helpers ----------------------------------------------------------------------

    async def _find_run_for_connector(runs: RunService, connector: ConnectorRecord, attempt_id: str) -> RunRecord:
        """The run this connector holds, or 404 (ids are not probe-able)."""
        for run in await runs.list_active_runs():
            if run.attempt_id == attempt_id:
                if run.connector_id == connector.connector_id and run.pool_id == connector.pool_id:
                    return run
                break
        raise HTTPException(status_code=404, detail="connector not found")

    async def _take_next(service, runs: RunService, request: Request,
                         connector: ConnectorRecord, body: OfferRequest) -> Assignment | None:
        """The first row of the pool's line this machine may take, claimed. None when there is nothing."""
        rows = await service.list_line(connector.pool_id)
        offer_kinds = set(body.kinds)
        machine_kinds = set(service.allowed_kinds_for(connector))
        offered_gpus = {str(g.uuid): int(g.free_vram_mb) for g in body.free_gpus}
        for row in rows:
            kind_value = str(row.get("kind") or "")
            try:
                kind = JobKind(kind_value)
            except ValueError:
                continue
            descriptor = workloads.descriptor(kind)
            if not descriptor.offloadable or descriptor.resources is None:
                continue
            # A row for another specific machine is not this machine's.
            machine_id = str(row.get("machineId") or "")
            if machine_id and machine_id != connector.connector_id:
                continue
            # A row pinned to a device is only this machine's when the offer holds that GPU with enough free memory.
            device_id = str(row.get("deviceId") or "")
            if device_id and offered_gpus.get(gpu_uuid_for(device_id), -1) < descriptor.resources.min_vram_mb:
                continue
            # The kind must be allowed by the server for this machine and offered by the connector.
            if kind_value not in machine_kinds or kind_value not in offer_kinds:
                continue
            # The role must be enabled on the connector.
            if descriptor.runtime not in set(body.roles):
                continue
            # Every GPU the run needs must be met by an offered free GPU.
            if descriptor.resources.gpus > 0:
                meeting = [uuid for uuid, free in offered_gpus.items() if free >= descriptor.resources.min_vram_mb]
                if len(meeting) < descriptor.resources.gpus:
                    continue
            job_id, attempt_id = str(row["jobId"]), str(row["attemptId"])
            # A published bundle's code key is fetched before the claim: a run is never handed out that the machine could not decrypt.
            bundle_key = ""
            store = request.app.state.container.services.get("bundle_store")
            if store is not None:
                try:
                    bundle_key = await store.key_for(descriptor.runtime) or ""
                except BundleUnavailable:
                    continue
            owner_ok = (
                await _evaluation_owner_ok(request, runs, job_id, attempt_id, kind)
                if kind in (JobKind.MODEL_EVALUATE, JobKind.MODEL_PREDICT) else True
            )
            if owner_ok is None:
                continue  # could not check: the row stays queued and is looked at again at the next poll
            if not owner_ok:
                # The run's user no longer owns the model it names: stop the run and take it out of the line.
                try:
                    await runs.request_cancel(job_id, attempt_id, force=True)
                except Exception:  # noqa: BLE001 - the row is dropped below either way
                    logger.warning("Could not stop evaluation %s after a failed ownership check", attempt_id, exc_info=True)
                await service.delete_line_row(connector.pool_id, str(row["RowKey"]))
                continue
            try:
                run = await runs.claim_for_connector(
                    job_id, attempt_id,
                    connector_id=connector.connector_id,
                    pool_id=connector.pool_id,
                    machine_id=connector.connector_id,
                    runtime=descriptor.runtime,
                )
            except RunConflict:
                # Another connector won, or the run was cancelled/moved: drop the row when the run is
                # no longer waiting, and try the next row.
                try:
                    fresh = await runs.get(job_id, attempt_id)
                except RunNotFound:
                    fresh = None
                if fresh is None or fresh.state is not RunState.QUEUED:
                    await service.delete_line_row(connector.pool_id, str(row["RowKey"]))
                continue
            audit("compute.run_assigned", user=run.user_id, pool=connector.pool_id,
                  connector=connector.connector_id, job=run.job_id, attempt=run.attempt_id,
                  pinned=bool(run.requested_device_id))
            settings = request.app.state.container.settings
            assignment = build_assignment(
                run=run,
                connector_id=connector.connector_id,
                descriptor=descriptor,
                offer=body.model_dump(by_alias=True),
                api_public_url=settings.api_public_url,
                signing_key=settings.run_token_signing_key,
                lease_seconds=get_tunables().dispatch_lease_seconds,
                bundle_key=bundle_key,
            )
            return Assignment(**assignment)
        return None

    return router


router = build_router()

__all__ = [
    "DEFAULT_HEARTBEAT_SECONDS",
    "DEFAULT_HOLD_SECONDS",
    "DEFAULT_POLL_SECONDS",
    "build_router",
    "router",
]
