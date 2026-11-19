"""Worker-facing API (plan 03 §4.4): claim, heartbeat, complete, fail.

Workers never touch Tables or Redis; every state change is validated here by
the run state machine. Authentication is a shared secret (local/dev) compared
in constant time, or (in the cloud) an Entra app token with the ``Worker`` role. Excluded
from the public OpenAPI.
"""

from __future__ import annotations

import hmac
import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import Field

from foundry_api.api.schemas import CamelModel, StrictRequest
from foundry_api.config.tunables import get_tunables
from foundry_api.dispatch.runs import RunRecord
from foundry_api.dispatch.service import LeaseLost, RunConflict, RunNotFound, RunService
from foundry_api.dispatch.state_machine import RunState
from foundry_api.progress import overall_percent

logger = logging.getLogger(__name__)

# The stage a worker's progress event belongs to, by its scope: the same stage names the heartbeat reports, so the live
# percent and the run record's percent are the same number on the same scale.
_STAGE_OF_SCOPE = {"tracking": "tracking", "quality": "checking", "training": "training", "reanchor": "reanchoring"}


def _with_overall_percent(run: RunRecord, event: dict[str, Any]) -> dict[str, Any]:
    """A progress event carries the worker's stage-local percent; every bar shows the run's one overall percent instead.

    Without this a bar fed by live events ran to the end of the tracking stage and then fell back to the overall
    figure, because the two were on different scales.
    """
    data = event.get("data")
    if event.get("type") != "progress" or not isinstance(data, dict):
        return event
    local = data.get("percent")
    if not isinstance(local, (int, float)) or isinstance(local, bool):
        return event
    stage = str(data.get("stage") or _STAGE_OF_SCOPE.get(str(event.get("scope")), run.stage or ""))
    return {**event, "data": {**data, "percent": overall_percent(RunState.RUNNING, stage, float(local))}}

INTERNAL_PREFIX = "/internal/v1/worker/"

router = APIRouter(prefix="/internal/v1/worker", include_in_schema=False, tags=["Worker"])


async def require_worker(request: Request) -> None:
    """Let a worker in: it presents the shared secret (local) or an Entra app token with the ``Worker`` role (cloud).

    The secret works only while ``WORKER_SHARED_SECRET`` is set, so a cloud deployment that leaves it unset accepts tokens
    only. A person's token never passes: it lacks the role.
    """
    container = request.app.state.container
    settings = container.settings
    secret = settings.worker_shared_secret
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        if not secret and settings.auth.mode != "oidc":
            raise HTTPException(status_code=503, detail="The worker API is not enabled.")
        raise HTTPException(status_code=401, detail="Unauthorized")
    if secret and hmac.compare_digest(token.encode(), secret.encode()):
        return
    if settings.auth.mode == "oidc":
        from foundry_api.auth.claims import IdentityValidationError, validate_worker_bearer
        from foundry_api.config import auth_config_from_settings

        try:
            await validate_worker_bearer(header, auth_config_from_settings(settings.auth))
            return
        except IdentityValidationError:
            pass
        except Exception:  # noqa: BLE001 - a key-fetch or decoding failure is a refusal, never a 500
            logger.warning("Could not validate a worker token", exc_info=True)
    elif not secret:
        raise HTTPException(status_code=503, detail="The worker API is not enabled.")
    raise HTTPException(status_code=401, detail="Unauthorized")


def get_run_service(request: Request) -> RunService:
    service = request.app.state.container.services.get("runs")
    if service is None:
        raise HTTPException(status_code=503, detail="Job dispatch is not configured.")
    return service


class ClaimRequest(StrictRequest):
    worker_id: str = Field(min_length=1, max_length=100)
    dequeue_count: int = Field(default=1, ge=1)


class HeartbeatRequest(StrictRequest):
    worker_id: str = Field(min_length=1, max_length=100)
    stage: str = Field(default="", max_length=60)
    progress: float | None = Field(default=None, ge=0, le=100)
    current_frame: int | None = Field(default=None, ge=0)
    total_frames: int | None = Field(default=None, ge=0)
    details: dict[str, Any] | None = None


class EventsBatchRequest(StrictRequest):
    worker_id: str = Field(min_length=1, max_length=100)
    events: list[dict[str, Any]] = Field(max_length=200)


class CompleteRequest(StrictRequest):
    worker_id: str = Field(min_length=1, max_length=100)
    result: dict[str, Any] = Field(default_factory=dict)


class FailRequest(StrictRequest):
    worker_id: str = Field(min_length=1, max_length=100)
    safe_message: str = Field(max_length=500)
    retryable: bool = True
    cancelled: bool = False


class RunView(CamelModel):
    job_id: str
    attempt_id: str
    kind: str
    state: str
    cancel_requested: bool
    lease_expires_at: str | None = None
    stage: str = ""
    progress: float = 0.0


class ClaimResponse(CamelModel):
    run: RunView
    request: dict[str, Any]
    lease_seconds: int
    heartbeat_seconds: int


def _view(run: RunRecord) -> RunView:
    return RunView(
        job_id=run.job_id, attempt_id=run.attempt_id, kind=run.kind.value, state=run.state.value,
        cancel_requested=run.cancel_requested,
        lease_expires_at=run.lease_expires_at.isoformat() if run.lease_expires_at else None,
        stage=run.stage, progress=run.progress,
    )


def _guard(call):
    async def runner(*args, **kwargs):
        try:
            return await call(*args, **kwargs)
        except RunNotFound as exc:
            raise HTTPException(status_code=404, detail="Run not found") from exc
        except LeaseLost as exc:
            raise HTTPException(status_code=409, detail="lease_lost") from exc
        except RunConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    return runner


@router.post("/jobs/{job_id}/attempts/{attempt_id}/claim", response_model=ClaimResponse,
             dependencies=[Depends(require_worker)])
async def claim(job_id: str, attempt_id: str, body: ClaimRequest,
                service: RunService = Depends(get_run_service)) -> ClaimResponse:
    run = await _guard(service.claim)(job_id, attempt_id, body.worker_id, body.dequeue_count)
    request_doc = await _guard(service.read_request)(run)
    t = get_tunables()
    return ClaimResponse(
        run=_view(run), request=request_doc,
        lease_seconds=t.dispatch_lease_seconds, heartbeat_seconds=t.dispatch_heartbeat_seconds,
    )


@router.post("/jobs/{job_id}/attempts/{attempt_id}/heartbeat", response_model=RunView,
             dependencies=[Depends(require_worker)])
async def heartbeat(job_id: str, attempt_id: str, body: HeartbeatRequest,
                    service: RunService = Depends(get_run_service)) -> RunView:
    run = await _guard(service.heartbeat)(
        job_id, attempt_id, body.worker_id, stage=body.stage, progress=body.progress,
        current_frame=body.current_frame, total_frames=body.total_frames, details=body.details,
    )
    return _view(run)


@router.post("/jobs/{job_id}/attempts/{attempt_id}/events:batch", status_code=202,
             dependencies=[Depends(require_worker)])
async def events_batch(job_id: str, attempt_id: str, body: EventsBatchRequest, request: Request,
                       service: RunService = Depends(get_run_service)) -> dict[str, int]:
    """Ingest a worker's batched log/progress events into the job's stream.

    The caller must own the run's lease. Events are re-sanitised and bounded
    by the publisher; with realtime disabled the batch is accepted and dropped
    so workers never fail because live updates are off.
    """
    run = await _guard(service.get)(job_id, attempt_id)
    if run.lease_owner != body.worker_id:
        raise HTTPException(status_code=409, detail="lease_lost")
    events = request.app.state.container.events
    accepted = 0
    if events is not None:
        for raw in body.events:
            event = _with_overall_percent(run, dict(raw))
            event["jobId"] = job_id            # never trust the worker's job id
            event["attemptId"] = attempt_id
            if await events.publish(run.user_id, event) is not None:
                accepted += 1
    return {"accepted": accepted, "received": len(body.events)}


@router.post("/jobs/{job_id}/attempts/{attempt_id}/complete", response_model=RunView,
             dependencies=[Depends(require_worker)])
async def complete(job_id: str, attempt_id: str, body: CompleteRequest,
                   service: RunService = Depends(get_run_service)) -> RunView:
    return _view(await _guard(service.complete)(job_id, attempt_id, body.worker_id, body.result))


@router.post("/jobs/{job_id}/attempts/{attempt_id}/fail", response_model=RunView,
             dependencies=[Depends(require_worker)])
async def fail(job_id: str, attempt_id: str, body: FailRequest,
               service: RunService = Depends(get_run_service)) -> RunView:
    return _view(await _guard(service.fail)(
        job_id, attempt_id, body.worker_id, safe_message=body.safe_message,
        retryable=body.retryable, cancelled=body.cancelled,
    ))
