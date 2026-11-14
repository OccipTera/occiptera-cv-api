"""Training routes (thin): validate -> service -> response.

Run state lives in the ``trainingruns`` table (via ``TrainingService``). The
worker file contract (``/opt/tracking_jobs/{run_id}.train.json`` etc.) is
unchanged. The WebSocket message shape mirrors the tracking stream so the
client's existing log-stream handling works unchanged.
"""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from foundry_api.auth.ownership import ensure_job_owner, job_ids_for_user
from foundry_api.blob import keys
from foundry_api.blob.client import BlobStorageError
from foundry_api.dependencies import get_current_user, get_training_service
from foundry_api.models import User
from foundry_api.services.training_service import ALLOWED_MODELS

router = APIRouter()


async def _ensure_run_owner(run_id: str, user: User, request: Request) -> None:
    """Ownership gate for a training run: the run's ``jobId`` must be the
    caller's job (runs carry no user column of their own)."""
    training_service = get_training_service(request)
    job_id = await training_service.get_run_job_id(run_id)
    if not job_id:
        raise HTTPException(status_code=404, detail=f"Unknown training run: {run_id}")
    await ensure_job_owner(user, job_id, request)


class TrainingStartRequest(BaseModel):
    jobId: str = Field(min_length=1)
    modelId: str
    epochs: int = Field(default=50, gt=0)
    batchSize: int = Field(default=16, gt=0)
    imageSize: int = Field(default=640, gt=0)


@router.get("/training/models")
async def list_training_models() -> list[dict[str, str]]:
    """The base models the training image ships with."""
    return [{"id": model_id, "name": model_id} for model_id in ALLOWED_MODELS]


@router.get("/training/runs")
async def list_training_runs(
    request: Request,
    user: User = Depends(get_current_user),
) -> list[dict[str, Any]]:
    """The caller's training runs (via their jobs), newest first."""
    training_service = get_training_service(request)
    owned_jobs = await job_ids_for_user(user, request)
    return await training_service.list_runs(job_ids=owned_jobs)


@router.get("/training/{run_id}/metrics")
async def get_training_run_metrics(
    run_id: str,
    request: Request,
    user: User = Depends(get_current_user),
) -> dict[str, Any]:
    """Per-epoch chart series for one run (survives an API restart; owner
    only)."""
    await _ensure_run_owner(run_id, user, request)
    training_service = get_training_service(request)
    metrics = await training_service.get_run_metrics(run_id)
    if metrics is None:
        raise HTTPException(status_code=404, detail=f"Unknown training run: {run_id}")
    return metrics


@router.get("/training/{run_id}/model")
async def download_training_model(
    run_id: str,
    request: Request,
    user: User = Depends(get_current_user),
) -> RedirectResponse:
    """Redirect to a short-lived, read-only URL for the trained weights
    (owner only)."""
    await _ensure_run_owner(run_id, user, request)
    training_service = get_training_service(request)
    metrics = await training_service.get_run_metrics(run_id)
    if metrics is None:
        raise HTTPException(status_code=404, detail=f"Unknown training run: {run_id}")
    expected_container = request.app.state.container.settings.blob.training_container
    expected_key = keys.training_key(run_id, "models/best.pt")
    expected_reference = f"blob://{expected_container}/{expected_key}"
    if metrics.get("modelPath") != expected_reference:
        raise HTTPException(status_code=404, detail="This run has no trained model")
    blob_client = request.app.state.container.blob_client
    if blob_client is None:
        raise HTTPException(status_code=503, detail="Blob storage is unavailable")
    try:
        if await asyncio.to_thread(blob_client.get_size, expected_container, expected_key) is None:
            raise HTTPException(status_code=404, detail="The trained model is no longer available")
        url = await asyncio.to_thread(
            blob_client.generate_download_sas, expected_container, expected_key
        )
    except BlobStorageError as exc:
        raise HTTPException(status_code=503, detail="Blob storage is unavailable") from exc
    return RedirectResponse(url, status_code=307)


@router.post("/training/start")
async def start_training(
    payload: TrainingStartRequest,
    request: Request,
    user: User = Depends(get_current_user),
) -> JSONResponse:
    """Validate, prepare the local dataset, and dispatch a training run
    (owner of the job only)."""
    await ensure_job_owner(user, payload.jobId, request)
    runs = request.app.state.container.services.get("runs")
    if runs is not None and request.app.state.container.settings.dispatch_mode == "queue":
        from foundry_api.dispatch.service import RunLimitReached

        try:
            await runs.ensure_capacity(user.user_id)
        except RunLimitReached as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
    training_service = get_training_service(request)
    try:
        run_id = await training_service.start_training(
            payload.jobId, payload.modelId, payload.epochs, payload.batchSize, payload.imageSize
        )
    except ValueError as exc:
        if str(exc) == "empty-dataset":
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Job {payload.jobId} has no usable labels after review "
                    "overrides — every annotated frame was excluded or had all of "
                    "its objects deleted. Restore frames in Review before training."
                ),
            )
        raise HTTPException(status_code=400, detail=str(exc))
    except KeyError as exc:
        if str(exc) == "dataset":
            raise HTTPException(status_code=404, detail=f"Job {payload.jobId} has no dataset to train on")
        raise HTTPException(status_code=404, detail=f"Unknown job: {payload.jobId}")
    return JSONResponse(status_code=202, content={"runId": run_id, "status": "PREPARING"})


@router.post("/training/{run_id}/stop")
async def stop_training(
    run_id: str,
    request: Request,
    user: User = Depends(get_current_user),
) -> dict[str, str]:
    """Request cancellation and signal the training service's worker (owner
    only)."""
    await _ensure_run_owner(run_id, user, request)
    training_service = get_training_service(request)
    try:
        status = await training_service.stop_training(run_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Training run not found")
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"status": status}


# NOTE: the per-run WS log endpoint (``/training/ws/{run}``) was removed in
# plan CENTRALIZED-LOGGING-PLAN.md Phase 6. Live logs now flow through the
# independent Log Gateway (``WS /ws``); historical logs via
# ``GET /api/logs/jobs/{id}``.
