"""``/api/v1`` training runs and the model catalog.

Training runs as resources. Checks: ownership through the run's job, the
dispatch-limit check, the model-path check. The shape: nouns, ``202`` + ``Location`` on start, ``Idempotency-Key`` on start,
camelCase bodies and a ``302`` to a short-lived link for the weights.
"""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import Field

from foundry_api.api.schemas import CamelModel, StrictRequest
from foundry_api.auth.access import require_job_access, require_run_access
from foundry_api.auth.ownership import ensure_job_owner, job_ids_for_user
from foundry_api.blob import keys
from foundry_api.blob.client import BlobStorageError
from foundry_api.catalog import load_catalog
from foundry_api.config.tunables import get_tunables
from foundry_api.dependencies import get_current_user, get_training_service
from foundry_api.idempotency import IdempotencyStore, fingerprint, validate_key
from foundry_api.models import User
from foundry_api.services.training_service import ALLOWED_MODELS

router = APIRouter(tags=["Training runs"])


class StartTrainingRun(StrictRequest):
    model_id: str = Field(min_length=1, max_length=100)
    epochs: int = Field(default=50, gt=0, le=10_000)
    batch_size: int = Field(default=16, gt=0, le=1024)
    image_size: int = Field(default=640, gt=0, le=8192)
    # The published version to train on. Without it, the newest ready version is used.
    version_id: str | None = Field(default=None, max_length=64)


class TrainingRunSummary(CamelModel):
    run_id: str
    status: str
    percent: float = 0.0
    job_id: str | None = None
    version_id: str | None = None
    settings: dict[str, Any] = Field(default_factory=dict)
    model_id: str | None = None
    model_path: str | None = None
    error: str | None = None
    started_at: str | None = None
    finished_at: str | None = None


class TrainingRunDetail(TrainingRunSummary):
    metrics: dict[str, Any] | None = None


class CatalogModel(CamelModel):
    id: str
    name: str


async def _run_owner_check(run_id: str, user: User, request: Request) -> None:
    """A training run carries no user of its own: it belongs to whoever owns its job."""
    job_id = await get_training_service(request).get_run_job_id(run_id)
    if not job_id:
        raise HTTPException(status_code=404, detail=f"Unknown training run: {run_id}")
    await ensure_job_owner(user, job_id, request)


async def _dispatch(job_id: str, body: "StartTrainingRun", request: Request, user: User) -> str:
    """Check the caller's limit, prepare and queue the run; returns its id."""
    runs = request.app.state.container.services.get("runs")
    if runs is None:
        raise HTTPException(status_code=503, detail="Work dispatch is not configured.")
    from foundry_api.dispatch.service import RunLimitReached

    try:
        await runs.ensure_capacity(user.user_id)
    except RunLimitReached as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    try:
        return await get_training_service(request).start_training(
            job_id, body.model_id, body.epochs, body.batch_size, body.image_size, body.version_id
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        if exc.args and exc.args[0] in ("dataset", "version"):
            raise HTTPException(
                status_code=409,
                detail="Publish a version of this job's dataset first, then train on it.",
            ) from exc
        raise HTTPException(status_code=404, detail=f"Unknown job: {job_id}") from exc


async def _model_link(run_id: str, request: Request) -> str:
    """A short-lived read-only link to the run's trained weights."""
    service = get_training_service(request)
    metrics = await service.get_run_metrics(run_id)
    if metrics is None:
        raise HTTPException(status_code=404, detail=f"Unknown training run: {run_id}")
    container = request.app.state.container.settings.blob.training_container
    key = keys.training_key(run_id, "models/best.pt")
    if metrics.get("modelPath") != f"blob://{container}/{key}":
        raise HTTPException(status_code=404, detail="This run has no trained model")
    blob_client = request.app.state.container.blob_client
    if blob_client is None:
        raise HTTPException(status_code=503, detail="Blob storage is unavailable")
    try:
        if await asyncio.to_thread(blob_client.get_size, container, key) is None:
            raise HTTPException(status_code=404, detail="The trained model is no longer available")
        return await asyncio.to_thread(blob_client.generate_download_sas, container, key)
    except BlobStorageError as exc:
        raise HTTPException(status_code=503, detail="Blob storage is unavailable") from exc


@router.post("/api/v1/jobs/{job_id}/training-runs", status_code=202, response_model=TrainingRunSummary,
             dependencies=[Depends(require_job_access)],
             operation_id="trainingRuns_start", summary="Start training on a job's dataset")
async def start_training_run(
    job_id: str,
    body: StartTrainingRun,
    request: Request,
    response: Response,
    user: User = Depends(get_current_user),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
):
    """Prepares the dataset and queues training. With an ``Idempotency-Key`` a
    retry returns the run it already started."""
    key = validate_key(idempotency_key)
    blob = request.app.state.container.blob_client
    store = IdempotencyStore(blob, get_tunables().job_requests_container) if (key and blob) else None
    fp = fingerprint({"jobId": job_id, **body.model_dump()})

    async def start() -> str:
        return await _dispatch(job_id, body, request, user)

    if store is None:
        run_id = await start()
    else:
        assert key is not None
        async with store.lock(user.user_id, key):
            run_id = await store.lookup(user.user_id, key, fp) or await start()
            await store.remember(user.user_id, key, fp, run_id)
    response.headers["Location"] = f"/api/v1/training-runs/{run_id}"
    return await _summary(request, run_id)


async def _summary(request: Request, run_id: str) -> dict[str, Any]:
    runs = await get_training_service(request).list_runs()
    for run in runs:
        if run["runId"] == run_id:
            return run
    raise HTTPException(status_code=404, detail="Training run not found.")


@router.get("/api/v1/training-runs", response_model=list[TrainingRunSummary],
            operation_id="trainingRuns_list", summary="List your training runs, newest first")
async def list_training_runs(
    request: Request,
    job_id: str | None = Query(default=None, alias="jobId"),
    status: str | None = Query(default=None, max_length=32),
    user: User = Depends(get_current_user),
):
    owned = await job_ids_for_user(user, request)
    if job_id is not None:
        await ensure_job_owner(user, job_id, request)
        owned = {job_id}
    runs = await get_training_service(request).list_runs(job_ids=owned)
    if status:
        runs = [r for r in runs if r["status"] == status.upper()]
    return runs


@router.get("/api/v1/training-runs/{run_id}", response_model=TrainingRunDetail,
             dependencies=[Depends(require_run_access)],
            operation_id="trainingRuns_get", summary="Get a training run")
async def get_training_run(
    run_id: str,
    request: Request,
    include: str | None = Query(default=None, max_length=32),
    user: User = Depends(get_current_user),
):
    """``?include=metrics`` adds the per-epoch chart series."""
    await _run_owner_check(run_id, user, request)
    detail = dict(await _summary(request, run_id))
    if include == "metrics":
        metrics = await get_training_service(request).get_run_metrics(run_id)
        if metrics is None:
            raise HTTPException(status_code=404, detail=f"Unknown training run: {run_id}")
        detail["metrics"] = metrics
    elif include:
        raise HTTPException(status_code=400, detail="Unknown include value. Allowed: metrics.")
    return detail


@router.post("/api/v1/training-runs/{run_id}/cancel", status_code=202, response_model=TrainingRunSummary,
             dependencies=[Depends(require_run_access)],
             operation_id="trainingRuns_cancel", summary="Cancel a training run")
async def cancel_training_run(run_id: str, request: Request, user: User = Depends(get_current_user)):
    try:
        await get_training_service(request).stop_training(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Training run not found") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return await _summary(request, run_id)


@router.get("/api/v1/training-runs/{run_id}/artifacts/model", status_code=302,
             dependencies=[Depends(require_run_access)],
            operation_id="trainingRuns_model", summary="Download the trained weights",
            responses={302: {"description": "Redirect to a short-lived read-only link."}})
async def download_model(
    run_id: str,
    request: Request,
    redirect: bool = Query(default=True, description="false: answer with the link as JSON instead of redirecting"),
    user: User = Depends(get_current_user),
):
    """A browser link cannot send the bearer token, so a page asks with ``redirect=false`` and
    opens the returned short-lived link itself."""
    link = await _model_link(run_id, request)
    if not redirect:
        return JSONResponse({"url": link}, headers={"Cache-Control": "no-store"})
    return RedirectResponse(link, status_code=302)


@router.get("/api/v1/catalog/training-models", response_model=list[CatalogModel],
            operation_id="catalog_trainingModels", summary="Base models available for training")
async def training_models(user: User = Depends(get_current_user)):
    return [{"id": m, "name": m} for m in ALLOWED_MODELS]


class TrackingModelOption(CamelModel):
    id: str
    name: str
    description: str
    default: bool = False


@router.get("/api/v1/catalog/tracking-models", response_model=list[TrackingModelOption],
            operation_id="catalog_trackingModels", summary="Models available for tracking")
async def tracking_models(user: User = Depends(get_current_user)):
    return [
        {"id": m.id, "name": m.name, "description": m.description, "default": m.default}
        for m in load_catalog().tracking_models
    ]
