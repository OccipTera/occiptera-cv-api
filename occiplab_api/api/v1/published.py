"""``/api/v1/datasets`` and ``/api/v1/models/{run_id}``: published data, addressed by the dataset it belongs to.

A dataset is a named record that versions belong to (design: docs/design/published-datasets). These routes list and rename
datasets, list and read their versions, and start the options that work today (training, export) on a version. A version is still
stored under the job that made it, so each route finds that job from the dataset; the job itself may be gone.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from pydantic import Field, StringConstraints

from cvf_core.blob import keys
from cvf_core.domain.dataset_health import HealthDocument
from cvf_core.domain.models import User
from cvf_core.settings.tunables import get_tunables
from occiplab_api.api.schemas import CamelModel, StrictRequest
from occiplab_api.api.v1 import outputs as outputs_api
from occiplab_api.api.v1.training import StartTrainingRun, TrainingRunSummary, dispatch_training
from occiplab_api.api.v1.versions import DatasetVersion
from occiplab_api.auth.access import require_dataset_access, require_run_access
from occiplab_api.dependencies import (
    get_current_user,
    get_job_service,
    get_training_service,
    get_version_service,
)
from occiplab_api.idempotency import IdempotencyStore, fingerprint, validate_key
from occiplab_api.readiness import with_readiness
from occiplab_api.services.health_service import HealthRefused
from occiplab_api.services.version_service import VersionInUse

router = APIRouter(tags=["Datasets"])
one = APIRouter(prefix="/api/v1/datasets/{dataset_id}", dependencies=[Depends(require_dataset_access)])

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


class RenameDataset(StrictRequest):
    name: Name


class DatasetView(CamelModel):
    dataset_id: str
    name: str
    created_at: str
    updated_at: str
    source_job_ids: list[str]
    # The first source job's video file; None once that job is gone.
    source_video: str | None = None
    # What people call the first source job; None once that job is gone.
    job_name: str | None = None
    job_deleted: bool = False
    version_count: int = 0
    newest_version: DatasetVersion | None = None
    frame_count: int = 0
    class_counts: dict[str, int] = Field(default_factory=dict)
    # The newest version's job colour for each class id, read live; empty once the job is gone.
    class_colors: dict[str, str] = Field(default_factory=dict)
    outputs_count: int = 0
    # The newest ready version's total size; null until it is measured.
    size_bytes: int | None = None


class DatasetList(CamelModel):
    items: list[DatasetView]


class DatasetVersionList(CamelModel):
    items: list[DatasetVersion]


class VersionHealth(CamelModel):
    """The check of a version's data: its state and, once ready, the validated report."""

    state: Literal["none", "queued", "running", "ready", "failed"]
    percent: float = 0.0
    error: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    report: HealthDocument | None = None


class Model(CamelModel):
    run_id: str
    job_id: str
    dataset_id: str
    dataset_name: str
    version_id: str
    version_name: str
    version_number: int
    model_id: str | None = None
    status: str
    settings: dict[str, Any] = Field(default_factory=dict)
    started_at: str | None = None
    finished_at: str | None = None
    final_metrics: dict[str, Any] | None = None
    # False when the weights were removed or the run did not finish.
    has_weights: bool = False


def _version_view(version: dict[str, Any]) -> dict[str, Any]:
    return {**version, "error": version.get("error") or None}


async def _dataset_view(request: Request, dataset: dict[str, Any]) -> dict[str, Any]:
    versions = await get_version_service(request).list_for_dataset(dataset)
    ready = [v for v in versions if v["state"] == "ready"]
    newest = (ready or versions or [None])[0]
    job_service = get_job_service(request)
    first_job = await job_service.get_job(dataset["sourceJobIds"][0]) if dataset["sourceJobIds"] else None
    if first_job is not None:
        await job_service.ensure_names([first_job])
    outputs = 0
    for job_id in dataset["sourceJobIds"]:
        for output in await outputs_api._outputs(request, job_id, None):
            if output["versionId"] in {v["versionId"] for v in versions}:
                outputs += 1
    return {
        **dataset, "sourceVideo": first_job.video_file if first_job else None,
        "jobName": job_service.display_name(first_job) if first_job else None, "jobDeleted": first_job is None,
        "versionCount": len(versions), "newestVersion": _version_view(newest) if newest else None,
        "frameCount": newest["frameCount"] if newest else 0, "classCounts": newest["classCounts"] if newest else {},
        "classColors": await get_version_service(request).class_colors(newest["jobId"]) if newest else {},
        "outputsCount": outputs,
        # The newest ready version's size; null when there is no ready version or its size is not measured yet.
        "sizeBytes": newest["sizeBytes"] if newest is not None and newest["state"] == "ready" else None,
    }


async def _version(request: Request, dataset: dict[str, Any], version_id: str) -> dict[str, Any]:
    for version in await get_version_service(request).list_for_dataset(dataset):
        if version["versionId"] == version_id:
            return version
    raise HTTPException(status_code=404, detail="Version not found.")


@router.get("/api/v1/datasets", response_model=DatasetList, operation_id="datasets_list",
            summary="Your datasets, newest first")
async def list_datasets(request: Request, user: User = Depends(get_current_user)):
    datasets = request.app.state.container.services["datasets"]
    views = [await _dataset_view(request, d) for d in await datasets.list_for_user(user)]
    for view in views:
        newest = view.get("newestVersion")
        if newest is not None and newest["state"] == "ready" and newest.get("sizeBytes") is None:
            # The size is measured in the background; this listing answers null now, never waits for a blob listing.
            get_version_service(request).measure_size_later(newest["jobId"], newest["versionId"])
    return {"items": views}


@one.get("", response_model=DatasetView, operation_id="datasets_get", summary="Get a dataset")
async def get_dataset(dataset_id: str, request: Request, dataset: dict = Depends(require_dataset_access)):
    return await _dataset_view(request, dataset)


@one.patch("", response_model=DatasetView, operation_id="datasets_rename", summary="Rename a dataset")
async def rename_dataset(
    dataset_id: str, body: RenameDataset, request: Request, dataset: dict = Depends(require_dataset_access),
):
    renamed = await request.app.state.container.services["datasets"].rename(dataset_id, body.name)
    if renamed is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return await _dataset_view(request, renamed)


@one.get("/versions", response_model=DatasetVersionList, operation_id="datasets_versions",
         summary="A dataset's versions, newest first")
async def list_versions(dataset_id: str, request: Request, dataset: dict = Depends(require_dataset_access)):
    service = get_version_service(request)
    return {"items": await with_readiness(service, [_version_view(v) for v in await service.list_for_dataset(dataset)])}


@one.get("/versions/{version_id}", response_model=DatasetVersion, operation_id="datasets_version",
         summary="Get one version of a dataset")
async def get_version(dataset_id: str, version_id: str, request: Request, dataset: dict = Depends(require_dataset_access)):
    version = _version_view(await _version(request, dataset, version_id))
    return (await with_readiness(get_version_service(request), [version]))[0]


@one.delete("/versions/{version_id}", status_code=204, operation_id="datasets_deleteVersion",
            summary="Delete a version", responses={409: {"description": "A model or export uses this version."}})
async def delete_version(
    dataset_id: str, version_id: str, request: Request, dataset: dict = Depends(require_dataset_access),
):
    version = await _version(request, dataset, version_id)
    try:
        await get_version_service(request).delete(version["jobId"], version_id)
    except VersionInUse as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return Response(status_code=204)


class CheckHealth(StrictRequest):
    """The check takes no input: a body with any field is refused."""


async def _health_version(request: Request, dataset: dict[str, Any], version_id: str) -> dict[str, Any]:
    """The version, with its id checked once: an id that is not a version id has no health check (404)."""
    version = await _version(request, dataset, version_id)
    try:
        keys.version_analysis_prefix(version["jobId"], version_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Version not found.") from None
    return version


async def _health_view(request: Request, version: dict[str, Any]) -> dict[str, Any]:
    return await request.app.state.container.services["health"].read(version["jobId"], version)


@one.get("/versions/{version_id}/health", response_model=VersionHealth, operation_id="datasets_versionHealth",
         summary="The state of a version's health check and its report")
async def get_version_health(
    dataset_id: str, version_id: str, request: Request, response: Response, dataset: dict = Depends(require_dataset_access),
):
    version = await _health_version(request, dataset, version_id)
    response.headers["Cache-Control"] = "no-store"
    return await _health_view(request, version)


@one.post("/versions/{version_id}/health", status_code=202, response_model=VersionHealth, operation_id="datasets_checkHealth",
          summary="Check a version's data for leakage, duplicates and label problems",
          responses={409: {"description": "The version is not ready, a check is in progress, it is already checked or it failed too often."},
                     429: {"description": "The caller already has as many checks in progress as allowed."}})
async def start_version_health(
    dataset_id: str, version_id: str, request: Request, response: Response, body: CheckHealth | None = None,
    dataset: dict = Depends(require_dataset_access), user: User = Depends(get_current_user),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
):
    """Starts the check; no body (one with any field is a 422). With an ``Idempotency-Key`` a retry answers with the state instead of a 409."""
    version = await _health_version(request, dataset, version_id)
    health = request.app.state.container.services["health"]
    response.headers["Cache-Control"] = "no-store"
    key = validate_key(idempotency_key)
    blob = request.app.state.container.blob_client
    store = IdempotencyStore(blob, get_tunables().job_requests_container) if (key and blob) else None
    fp = fingerprint({"datasetId": dataset_id, "versionId": version_id, "op": "health"})

    async def start() -> str:
        try:
            await health.start(version["jobId"], version, user.user_id)
        except HealthRefused as exc:
            raise HTTPException(status_code=exc.status, detail=exc.detail) from exc
        return version_id

    if store is None:
        await start()
    else:
        assert key is not None
        async with store.lock(user.user_id, key):
            await store.lookup(user.user_id, key, fp) or await start()
            await store.remember(user.user_id, key, fp, version_id)
    return await _health_view(request, version)


@one.get("/versions/{version_id}/outputs", response_model=outputs_api.OutputList, operation_id="datasets_outputs",
         summary="Everything made from a version, newest first")
async def list_outputs(dataset_id: str, version_id: str, request: Request, dataset: dict = Depends(require_dataset_access)):
    version = await _version(request, dataset, version_id)
    return {"items": await outputs_api._outputs(request, version["jobId"], version_id)}


@one.post("/versions/{version_id}/training-runs", status_code=202, response_model=TrainingRunSummary,
          operation_id="datasets_startTraining", summary="Train a model on a version")
async def start_training(
    dataset_id: str, version_id: str, body: StartTrainingRun, request: Request, response: Response,
    dataset: dict = Depends(require_dataset_access), user: User = Depends(get_current_user),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
):
    version = await _version(request, dataset, version_id)
    body = body.model_copy(update={"version_id": version_id})
    key = validate_key(idempotency_key)
    blob = request.app.state.container.blob_client
    store = IdempotencyStore(blob, get_tunables().job_requests_container) if (key and blob) else None
    fp = fingerprint({"datasetId": dataset_id, **body.model_dump()})

    async def start() -> str:
        return await dispatch_training(version["jobId"], body, request, user)

    if store is None:
        run_id = await start()
    else:
        assert key is not None
        async with store.lock(user.user_id, key):
            run_id = await store.lookup(user.user_id, key, fp) or await start()
            await store.remember(user.user_id, key, fp, run_id)
    response.headers["Location"] = f"/api/v1/models/{run_id}"
    for run in await get_training_service(request).list_runs():
        if run["runId"] == run_id:
            return run
    raise HTTPException(status_code=404, detail="Training run not found.")


@one.post("/versions/{version_id}/exports", status_code=202, response_model=outputs_api.DatasetOutput,
          operation_id="datasets_startExport", summary="Export a version as a zip")
async def start_export(
    dataset_id: str, version_id: str, body: outputs_api.StartExport, request: Request, response: Response,
    dataset: dict = Depends(require_dataset_access), user: User = Depends(get_current_user),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
):
    version = await _version(request, dataset, version_id)
    output = await outputs_api.start_export_core(request, response, user, version["jobId"], version, body, idempotency_key)
    response.headers["Location"] = f"/api/v1/datasets/{dataset_id}/exports/{output['outputId']}/download"
    return output


@one.get("/exports/{export_id}/download", status_code=302, operation_id="datasets_downloadExport",
         summary="Download a finished export")
async def download_export(
    dataset_id: str, export_id: str, request: Request,
    redirect: bool = Query(default=True, description="false: answer with the link as JSON instead of redirecting"),
    dataset: dict = Depends(require_dataset_access),
):
    """The export must belong to one of the dataset's versions; a browser link cannot send the token, so pages use ``redirect=false``."""
    versions = {v["versionId"] for v in await get_version_service(request).list_for_dataset(dataset)}
    for job_id in dataset["sourceJobIds"]:
        for output in await outputs_api._outputs(request, job_id, None):
            if output["outputId"] == export_id and output["tool"] == "export" and output["versionId"] in versions:
                return await outputs_api.export_download(request, job_id, export_id, redirect)
    raise HTTPException(status_code=404, detail="Export not found.")


@router.get("/api/v1/models/{run_id}", response_model=Model, dependencies=[Depends(require_run_access)],
            operation_id="models_get", summary="One trained model: what it was trained on and how it scored")
async def get_model(run_id: str, request: Request, user: User = Depends(get_current_user)):
    training = get_training_service(request)
    run = next((r for r in await training.list_runs() if r["runId"] == run_id), None)
    found = (await outputs_api.version_index(request, user)).get(run["versionId"] or "") if run else None
    if run is None or found is None:
        raise HTTPException(status_code=404, detail="Training run not found.")
    metrics = await training.get_run_metrics(run_id) or {}
    base = outputs_api._model_row(run, found, metrics.get("finalMetrics"))
    return {
        **base, "status": run["status"], "settings": {"modelId": run.get("modelId"), **(run.get("settings") or {})},
        "hasWeights": run["status"] == "COMPLETED" and bool(run.get("modelPath")),
    }


router.include_router(one)
