"""Worker-facing API: claim, heartbeat, complete, fail.

Workers never touch Tables or Redis; every state change is validated here by
the run state machine. Authentication is a shared secret (local/dev) compared
in constant time, or (in the cloud) an Entra app token with the ``Worker`` role, or a run token: the one-run credential
a worker on a user's machine holds (design 02 §6). Excluded from the public OpenAPI.
"""

from __future__ import annotations

import hmac
import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import Field

from cvf_core.domain.state_machine import TERMINAL, RunState
from cvf_core.settings.tunables import get_tunables
from occiplab_api.api.schemas import CamelModel, StrictRequest
from occiplab_api.compute.run_token import (
    SUBJECT_PREFIX,
    RunTokenClaims,
    RunTokenInvalid,
    looks_like_jwt,
    mint_run_token,
    verify_run_token,
)
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.dispatch.service import LeaseLost, RunConflict, RunNotFound, RunService
from occiplab_api.progress import overall_percent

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


async def require_worker(request: Request) -> RunTokenClaims | None:
    """Let a worker in: the shared secret (local), an Entra app token with the ``Worker`` role (cloud), or a run token.

    The secret works only while ``WORKER_SHARED_SECRET`` is set, so a cloud deployment that leaves it unset accepts tokens
    only. A person's token never passes: it lacks the role. A run token (machines enabled) returns its claims, and the
    route must then call :func:`authorize_run` so the token only ever acts on its own run; the other two return ``None``.
    """
    container = request.app.state.container
    settings = container.settings
    secret = settings.worker_shared_secret
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    machines = settings.compute_machines_enabled and bool(settings.run_token_signing_key)
    if scheme.lower() != "bearer" or not token:
        if not secret and settings.auth.mode != "oidc" and not machines:
            raise HTTPException(status_code=503, detail="The worker API is not enabled.")
        raise HTTPException(status_code=401, detail="Unauthorized")
    if secret and hmac.compare_digest(token.encode(), secret.encode()):
        return None
    if machines and looks_like_jwt(token):
        try:
            return verify_run_token(settings.run_token_signing_key, token)
        except RunTokenInvalid:
            pass  # not ours (an Entra token is a JWT too), or expired: the checks below decide
    if settings.auth.mode == "oidc":
        from cvf_core.auth.claims import IdentityValidationError, validate_worker_bearer
        from occiplab_api.config import auth_config_from_settings

        try:
            await validate_worker_bearer(header, auth_config_from_settings(settings.auth))
            return None
        except IdentityValidationError:
            pass
        except Exception:  # noqa: BLE001 - a key-fetch or decoding failure is a refusal, never a 500
            logger.warning("Could not validate a worker token", exc_info=True)
    elif not secret and not machines:
        raise HTTPException(status_code=503, detail="The worker API is not enabled.")
    raise HTTPException(status_code=401, detail="Unauthorized")


async def authorize_run(
    claims: RunTokenClaims | None, service: RunService, job_id: str, attempt_id: str, body_worker_id: str,
) -> tuple[str, RunRecord | None]:
    """Who is acting, and on what lease: ``(worker id, run)``.

    Without a run token (shared secret, Entra role) the caller is trusted as before and names itself in the body. With
    one, the token is bound to a single run attempt and claim: the path must be its job and attempt, the token's ``try`` must
    equal the run's claim count (so a token from an earlier try is dead), and the run's lease must be held by the token's
    subject. The worker id then comes from the token and the body's is ignored, so a body cannot choose whose lease it acts on.
    """
    if claims is None:
        return body_worker_id, None
    if claims.job_id != job_id or claims.attempt_id != attempt_id:
        raise HTTPException(status_code=403, detail="run token scope")
    try:
        run = await service.get(job_id, attempt_id)
    except RunNotFound as exc:
        raise HTTPException(status_code=401, detail="run token no longer valid") from exc
    if run.state in TERMINAL:
        raise HTTPException(status_code=401, detail="run token no longer valid")
    if claims.try_number != run.dequeue_count or run.lease_owner != claims.subject or run.kind.value != claims.kind:
        raise HTTPException(status_code=403, detail="run token scope")
    return claims.subject, run


def _fresh_token(request: Request, run: RunRecord, claims: RunTokenClaims | None) -> str | None:
    """A token with a new expiry for the same run and claim, for a worker that authenticated with one."""
    if claims is None:
        return None
    settings = request.app.state.container.settings
    return mint_run_token(
        settings.run_token_signing_key, connector_id=claims.subject.removeprefix(SUBJECT_PREFIX), job_id=run.job_id,
        attempt_id=run.attempt_id, try_number=run.dequeue_count, kind=run.kind.value,
        lifetime_seconds=get_tunables().dispatch_lease_seconds,
    )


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
    # Only on a heartbeat answered to a run-token worker: the token to use from now on.
    run_token: str | None = None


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


@router.post("/jobs/{job_id}/attempts/{attempt_id}/claim", response_model=ClaimResponse)
async def claim(job_id: str, attempt_id: str, body: ClaimRequest,
                claims: RunTokenClaims | None = Depends(require_worker),
                service: RunService = Depends(get_run_service)) -> ClaimResponse:
    worker_id, held = await authorize_run(claims, service, job_id, attempt_id, body.worker_id)
    if held is not None:
        # The connector already claimed this run for the worker: this call only hands over the request.
        run = held
    else:
        run = await _guard(service.claim)(job_id, attempt_id, worker_id, body.dequeue_count)
    request_doc = await _guard(service.read_request)(run)
    t = get_tunables()
    return ClaimResponse(
        run=_view(run), request=request_doc,
        lease_seconds=t.dispatch_lease_seconds, heartbeat_seconds=t.dispatch_heartbeat_seconds,
    )


@router.get("/jobs/{job_id}/attempts/{attempt_id}/request", response_model=ClaimResponse)
async def run_request(job_id: str, attempt_id: str,
                      claims: RunTokenClaims | None = Depends(require_worker),
                      service: RunService = Depends(get_run_service)) -> ClaimResponse:
    """The run's request document and lease seconds, without claiming.

    A worker on a user's machine already holds the run (the server claimed it
    for the connector); this hands over the same body ``claim`` returns, minus
    the run token. A caller without a run token may read the request only
    while the run is in flight — a queued or ended run's request is not for it.
    """
    _, held = await authorize_run(claims, service, job_id, attempt_id, "")
    if held is not None:
        run = held
    else:
        run = await _guard(service.get)(job_id, attempt_id)
        if run.state not in (RunState.STARTING, RunState.RUNNING, RunState.FINALIZING):
            raise HTTPException(status_code=409, detail="The run is not in flight.")
    request_doc = await _guard(service.read_request)(run)
    t = get_tunables()
    return ClaimResponse(
        run=_view(run), request=request_doc,
        lease_seconds=t.dispatch_lease_seconds, heartbeat_seconds=t.dispatch_heartbeat_seconds,
    )


@router.post("/jobs/{job_id}/attempts/{attempt_id}/heartbeat", response_model=RunView)
async def heartbeat(job_id: str, attempt_id: str, body: HeartbeatRequest, request: Request,
                    claims: RunTokenClaims | None = Depends(require_worker),
                    service: RunService = Depends(get_run_service)) -> RunView:
    worker_id, _ = await authorize_run(claims, service, job_id, attempt_id, body.worker_id)
    run = await _guard(service.heartbeat)(
        job_id, attempt_id, worker_id, stage=body.stage, progress=body.progress,
        current_frame=body.current_frame, total_frames=body.total_frames, details=body.details,
    )
    view = _view(run)
    view.run_token = _fresh_token(request, run, claims)
    return view


@router.post("/jobs/{job_id}/attempts/{attempt_id}/events:batch", status_code=202)
async def events_batch(job_id: str, attempt_id: str, body: EventsBatchRequest, request: Request,
                       claims: RunTokenClaims | None = Depends(require_worker),
                       service: RunService = Depends(get_run_service)) -> dict[str, int]:
    """Ingest a worker's batched log/progress events into the job's stream.

    The caller must own the run's lease. Events are re-sanitised and bounded
    by the publisher; with realtime disabled the batch is accepted and dropped
    so workers never fail because live updates are off.
    """
    worker_id, _ = await authorize_run(claims, service, job_id, attempt_id, body.worker_id)
    run = await _guard(service.get)(job_id, attempt_id)
    if run.lease_owner != worker_id:
        raise HTTPException(status_code=409, detail="lease_lost")
    events = request.app.state.container.events
    accepted = 0
    # A run that has ended, or an attempt that a newer one replaced, must not move the card or the history again.
    stale = run.state in TERMINAL
    if not stale:
        # The newest attempt of the same kind: another kind's run (an export, a health check) on the job must not silence this one.
        attempts = sorted(
            (a for a in await service.list_for_job(job_id) if a.kind is run.kind),
            key=lambda a: (a.queued_at.isoformat() if a.queued_at else "", a.attempt_id),
        )
        stale = bool(attempts) and attempts[-1].attempt_id != attempt_id
    if events is not None:
        for raw in body.events:
            if stale and raw.get("type") in ("progress", "status"):
                continue
            event = _with_overall_percent(run, dict(raw))
            event["jobId"] = job_id            # never trust the worker's job id
            event["attemptId"] = attempt_id
            if await events.publish(run.user_id, event) is not None:
                accepted += 1
    return {"accepted": accepted, "received": len(body.events)}


@router.post("/jobs/{job_id}/attempts/{attempt_id}/complete", response_model=RunView)
async def complete(job_id: str, attempt_id: str, body: CompleteRequest,
                   claims: RunTokenClaims | None = Depends(require_worker),
                   service: RunService = Depends(get_run_service)) -> RunView:
    worker_id, _ = await authorize_run(claims, service, job_id, attempt_id, body.worker_id)
    return _view(await _guard(service.complete)(job_id, attempt_id, worker_id, body.result))


@router.post("/jobs/{job_id}/attempts/{attempt_id}/fail", response_model=RunView)
async def fail(job_id: str, attempt_id: str, body: FailRequest,
               claims: RunTokenClaims | None = Depends(require_worker),
               service: RunService = Depends(get_run_service)) -> RunView:
    worker_id, _ = await authorize_run(claims, service, job_id, attempt_id, body.worker_id)
    return _view(await _guard(service.fail)(
        job_id, attempt_id, worker_id, safe_message=body.safe_message,
        retryable=body.retryable, cancelled=body.cancelled,
    ))
