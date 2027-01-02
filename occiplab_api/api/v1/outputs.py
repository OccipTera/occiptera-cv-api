"""Exports, the outputs made from a version, and the Models library.

An *output* is what a tool leaves behind when it runs on a version: a trained model, an export file, and later reports and
new versions (design contract section 6). ``GET .../outputs`` lists them under their version; ``POST .../exports`` is the
first tool that is not training. The library lists the models trained on the caller's datasets.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import Field

from cvf_core.blob import keys
from cvf_core.blob.client import BlobStorageError
from cvf_core.domain.models import User
from cvf_core.domain.state_machine import RunState
from cvf_core.queue.messages import JobKind
from cvf_core.settings.tunables import get_tunables
from occiplab_api import exports
from occiplab_api.api.schemas import CamelModel, StrictRequest
from occiplab_api.auth.access import require_job_access
from occiplab_api.auth.ownership import ensure_run_numbers
from occiplab_api.dependencies import (
    get_current_user,
    get_job_service,
    get_package_service,
    get_training_service,
    get_version_service,
)
from occiplab_api.dispatch.service import RunConflict, RunLimitReached, RunNotFound
from occiplab_api.idempotency import IdempotencyStore, fingerprint, validate_key
from occiplab_api.model_visibility import is_published
from occiplab_api.services.training_service import run_family

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Dataset outputs"])
jobs = APIRouter(prefix="/api/v1/jobs/{job_id}", dependencies=[Depends(require_job_access)])


class StartExport(StrictRequest):
    format: Literal["yolo", "coco", "voc", "masks"]
    # Also cut the frames out of the source video into images/train and images/val.
    include_frames: bool = False


class OutputResult(CamelModel):
    model_run_id: str | None = None
    download_path: str | None = None
    evaluation_id: str | None = None


class DatasetOutput(CamelModel):
    output_id: str
    tool: str
    kind: str
    job_id: str
    version_id: str
    settings: dict[str, Any] = Field(default_factory=dict)
    state: str
    percent: float = 0.0
    created_at: str | None = None
    ended_at: str | None = None
    error: str | None = None
    result: OutputResult = Field(default_factory=OutputResult)


class OutputList(CamelModel):
    items: list[DatasetOutput]


class LibraryModel(CamelModel):
    run_id: str
    name: str = Field(default="", description="What the model is called: its owner's own name, else the base model and the number (yolo26n-28)")
    run_number: int | None = Field(default=None, description="The owner's number of the training run; it never changes")
    job_id: str
    dataset_id: str
    dataset_name: str
    version_id: str
    version_name: str
    version_number: int
    model_id: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    final_metrics: dict[str, Any] | None = None
    size_bytes: int | None = None
    family: str | None = Field(default=None, description="The training family of the run's model (its settings, else the base model's); null when it cannot be read")
    tools: list[str] = Field(default_factory=list, description="Tools this model can be used with: evaluate (trained on a machine, in a family that can be scored) and try (when nothing refuses a start)")
    try_reason: str | None = Field(default=None, description="Why this model cannot be tried now (licence, family, weights, not-yet or no-machine); null when tools has try")
    try_message: str | None = Field(default=None, description="The sentence for try_reason; what a refused start would say")


def _runs(request: Request):
    service = request.app.state.container.services.get("runs")
    if service is None:
        raise HTTPException(status_code=503, detail="Job dispatch is not configured.")
    return service


def _iso(value: Any) -> str | None:
    return value.isoformat() if value is not None else None


async def _outputs(request: Request, job_id: str, version_id: str | None) -> list[dict[str, Any]]:
    """Training runs and exports of a job (of one version, or all), newest first."""
    container = request.app.state.container
    found: list[dict[str, Any]] = []
    for run in await get_training_service(request).list_runs(job_ids={job_id}):
        if not run.get("versionId") or (version_id and run["versionId"] != version_id):
            continue
        done = run["status"] == "COMPLETED" and bool(run.get("modelPath")) and is_published(run)
        found.append({
            "outputId": run["runId"], "tool": "train", "kind": "training", "jobId": job_id, "versionId": run["versionId"],
            "settings": {"modelId": run.get("modelId"), **(run.get("settings") or {})},
            "state": run["status"], "percent": run.get("percent", 0.0), "createdAt": run.get("startedAt"),
            "endedAt": run.get("finishedAt"), "error": run.get("error") or None,
            "result": {"modelRunId": run["runId"] if done else None},
        })
    records = await asyncio.to_thread(
        exports.read_records, container.blob_client, container.settings.blob.training_container, job_id,
    ) if container.blob_client is not None else []
    runs = _runs(request)
    for record in records:
        if version_id and record.get("versionId") != version_id:
            continue
        try:
            run = await runs.get(job_id, record["exportId"])
        except RunNotFound:
            run = None
        state = run.state.value if run is not None else "FAILED"
        done = run is not None and run.state is RunState.COMPLETED
        found.append({
            "outputId": record["exportId"], "tool": "export", "kind": "export", "jobId": job_id, "versionId": record["versionId"],
            "settings": {"format": record["format"], "includeFrames": bool(record.get("includeFrames"))},
            "state": state, "percent": 100.0 if done else float(run.progress if run else 0.0),
            "createdAt": record.get("createdAt"), "endedAt": _iso(run.finished_at) if run else None,
            "error": (run.error or None) if run else "The export record has no run.",
            "result": {"downloadPath": f"/api/v1/jobs/{job_id}/exports/{record['exportId']}/download" if done else None},
        })
    if container.blob_client is not None:
        from occiplab_api.services.evaluation_service import service_for

        found.extend(await service_for(container).outputs_for(job_id, version_id))
    found.sort(key=lambda o: o.get("createdAt") or "", reverse=True)
    return found


@jobs.get("/versions/{version_id}/outputs", response_model=OutputList, operation_id="outputs_list",
          summary="Everything made from a version, newest first")
async def list_outputs(job_id: str, version_id: str, request: Request, user: User = Depends(get_current_user)):
    if await get_version_service(request).get(job_id, version_id) is None:
        raise HTTPException(status_code=404, detail="Version not found.")
    return {"items": await _outputs(request, job_id, version_id)}


async def start_export_core(
    request: Request, response: Response, user: User, job_id: str, version: dict[str, Any], body: StartExport,
    idempotency_key: str | None,
) -> dict[str, Any]:
    """Queue an export of a ready version. Shared by the job-addressed and dataset-addressed routes.

    The job may be gone (a deleted job whose published data was kept): the version then names its own copy of the video.
    """
    container = request.app.state.container
    version_id = version["versionId"]
    if version["state"] != "ready":
        raise HTTPException(status_code=409, detail="That version is not ready yet.")
    job = await get_job_service(request).get_job(job_id)
    if job is None and not version.get("videoKey"):
        raise HTTPException(status_code=404, detail="Job not found.")
    owner_id = int(job.user_id or 0) if job is not None else user.user_id

    key = validate_key(idempotency_key)
    blob = container.blob_client
    store = IdempotencyStore(blob, get_tunables().job_requests_container) if (key and blob) else None
    fp = fingerprint({"jobId": job_id, "versionId": version_id, **body.model_dump()})

    async def start() -> str:
        export_id = exports.new_export_id()
        training_container = container.settings.blob.training_container
        if version.get("videoKey"):
            video_container, video_key = container.settings.blob.dataset_version_container, version["videoKey"]
        else:
            video_container, video_key = container.settings.blob.video_container, keys.video_key(job_id, job.video_file)
        payload = {
            "job_id": job_id, "export_id": export_id, "format": body.format, "include_frames": body.include_frames,
            "tenant_id": str(owner_id) if owner_id else None,
            "version_id": version_id, "version_container": container.settings.blob.dataset_version_container,
            "version_prefix": keys.version_prefix(job_id, version_id),
            "artifact_container": training_container, "artifact_key": exports.export_zip_key(job_id, export_id),
            "video_key": video_key, "video_container": video_container,
            "video_etag": version.get("videoEtag") or None,
        }
        try:
            await _runs(request).start_run(job_id, JobKind.DATASET_EXPORT, user.user_id, payload, attempt_id=export_id)
        except RunLimitReached as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except RunConflict as exc:
            raise HTTPException(status_code=409, detail="An export is already in progress for this job.") from exc
        await asyncio.to_thread(exports.write_record, container.blob_client, training_container, {
            "exportId": export_id, "jobId": job_id, "versionId": version_id, "format": body.format,
            "includeFrames": body.include_frames, "createdAt": exports.now_iso(),
        })
        return export_id

    if store is None:
        export_id = await start()
    else:
        assert key is not None
        async with store.lock(user.user_id, key):
            export_id = await store.lookup(user.user_id, key, fp) or await start()
            await store.remember(user.user_id, key, fp, export_id)
    for output in await _outputs(request, job_id, version_id):
        if output["outputId"] == export_id:
            return output
    raise HTTPException(status_code=404, detail="Export not found.")


@jobs.post("/versions/{version_id}/exports", status_code=202, response_model=DatasetOutput, operation_id="exports_start",
           summary="Export a version as a zip")
async def start_export(
    job_id: str, version_id: str, body: StartExport, request: Request, response: Response,
    user: User = Depends(get_current_user),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
):
    """Queues an export of the version in the chosen format. With an ``Idempotency-Key`` a retry returns the export it started."""
    version = await get_version_service(request).get(job_id, version_id)
    if version is None:
        raise HTTPException(status_code=404, detail="Version not found.")
    output = await start_export_core(request, response, user, job_id, version, body, idempotency_key)
    response.headers["Location"] = f"/api/v1/jobs/{job_id}/exports/{output['outputId']}/download"
    return output


async def export_download(request: Request, job_id: str, export_id: str, redirect: bool):
    """A short-lived link to a finished export's zip (as JSON, or as a redirect)."""
    container = request.app.state.container
    try:
        run = await _runs(request).get(job_id, export_id)
    except RunNotFound as exc:
        raise HTTPException(status_code=404, detail="Export not found.") from exc
    if run.kind is not JobKind.DATASET_EXPORT or run.state is not RunState.COMPLETED:
        raise HTTPException(status_code=404, detail="This export has no file to download.")
    bucket = container.settings.blob.training_container
    key = exports.export_zip_key(job_id, export_id)
    try:
        if await asyncio.to_thread(container.blob_client.get_size, bucket, key) is None:
            raise HTTPException(status_code=404, detail="The export file is no longer available.")
        link = await asyncio.to_thread(container.blob_client.generate_download_sas, bucket, key)
    except BlobStorageError as exc:
        raise HTTPException(status_code=503, detail="Blob storage is unavailable") from exc
    if not redirect:
        return JSONResponse({"url": link}, headers={"Cache-Control": "no-store"})
    return RedirectResponse(link, status_code=302)


@jobs.get("/exports/{export_id}/download", status_code=302, operation_id="exports_download",
          summary="Download a finished export")
async def download_export(
    job_id: str, export_id: str, request: Request,
    redirect: bool = Query(default=True, description="false: answer with the link as JSON instead of redirecting"),
    user: User = Depends(get_current_user),
):
    """Redirects to a short-lived read-only link for the export's zip. A browser link cannot send the bearer token, so a page asks
    with ``redirect=false`` and opens the returned link itself."""
    return await export_download(request, job_id, export_id, redirect)


async def version_index(request: Request, user: User) -> dict[str, dict[str, Any]]:
    """Every version of the caller's datasets, by version id: ``{"dataset": record, "version": row}``."""
    datasets = request.app.state.container.services["datasets"]
    versions = get_version_service(request)
    index: dict[str, dict[str, Any]] = {}
    for dataset in await datasets.list_for_user(user):
        for version in await versions.list_for_dataset(dataset):
            index[version["versionId"]] = {"dataset": dataset, "version": version}
    return index


@router.get("/api/v1/models", response_model=list[LibraryModel], operation_id="models_library",
            summary="Every trained model of your datasets")
async def library_models(request: Request, user: User = Depends(get_current_user)):
    """The Models library: finished training runs on your datasets' versions, newest first."""
    await ensure_run_numbers(user, request)
    index = await version_index(request, user)
    qualifying: list[tuple[dict[str, Any], dict[str, Any], Any]] = []
    for run in await get_training_service(request).list_runs():
        found = index.get(run.get("versionId") or "")
        if found is None or run["status"] != "COMPLETED" or not run.get("modelPath") or not is_published(run):
            continue
        metrics = await get_training_service(request).get_run_metrics(run["runId"])
        qualifying.append((run, found, (metrics or {}).get("finalMetrics")))
    limit = asyncio.Semaphore(_SIZE_READS_AT_ONCE)
    sizes = await asyncio.gather(*(_model_size(request, run["runId"], limit) for run, _, _ in qualifying))
    pools = await _try_pools(request, user) if qualifying else set()
    checked = await asyncio.gather(*(_tools_of(request, run, user, pools, limit) for run, _, _ in qualifying))
    return [
        _model_row(run, found, final_metrics, size, tools, refusal)
        for ((run, found, final_metrics), size, (tools, refusal)) in zip(qualifying, sizes, checked)
    ]


_SIZE_READS_AT_ONCE = 8


async def _model_size(request: Request, run_id: str, limit: asyncio.Semaphore) -> int | None:
    """The size of the run's models/best.pt blob; None when it is missing, unreadable or storage is unavailable."""
    blob_client = request.app.state.container.blob_client
    if blob_client is None:
        return None
    container = request.app.state.container.settings.blob.training_container
    key = keys.training_key(run_id, "models/best.pt")
    try:
        async with limit:
            return await asyncio.to_thread(blob_client.get_size, container, key)
    except Exception as exc:
        logger.warning("Could not read the size of the model of run %s: %s", run_id, type(exc).__name__)
        return None


async def _try_pools(request: Request, user: User) -> set[str]:
    """The pools where one of the caller's machines can take a try-out: one machine listing for the whole list."""
    from occiplab_api.services import machine_model_runs as machine_runs

    return await machine_runs.ready_pools(request.app.state.container, int(user.user_id), JobKind.MODEL_PREDICT)


async def _tools_of(
    request: Request, run: dict[str, Any], user: User, pools: set[str], limit: asyncio.Semaphore,
) -> tuple[list[str], tuple[str, str] | None]:
    """``(tools, try refusal)`` of one run. The run's dispatch row and package facts are read once and shared by both tools; a tool that
    cannot be checked is simply not offered (and Try then says the weights are not there)."""
    from occiplab_api.services import machine_model_runs as machine_runs
    from occiplab_api.services.evaluation_service import service_for
    from occiplab_api.services.prediction_service import NOT_YET, service_for as prediction_for

    container = request.app.state.container
    try:
        async with limit:
            facts = await get_package_service(request).facts(run["runId"])
            trained = await machine_runs.training_dispatch(container, run.get("jobId"), run["runId"], strict=False, not_yet=NOT_YET)
            can = await service_for(container).can_evaluate(run, facts=facts, trained=trained)
            refusal = await prediction_for(container).refusal(run["runId"], user, facts=facts, trained=trained, pools=pools)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not tell what run %s can be used with: %s", run["runId"], type(exc).__name__)
        return [], ("weights", "This model has no trained weights to run.")
    return (["evaluate"] if can else []) + ([] if refusal else ["try"]), refusal


def _family_of(run: dict[str, Any]) -> str | None:
    try:
        return run_family(run)
    except Exception:  # noqa: BLE001 - the family is a label; never fail the list over it
        logger.warning("Could not read the family of run %s", run.get("runId"), exc_info=True)
        return None


def _model_row(
    run: dict[str, Any], found: dict[str, Any], final_metrics: Any, size_bytes: int | None = None, tools: list[str] | None = None,
    try_refusal: tuple[str, str] | None = None,
) -> dict[str, Any]:
    dataset, version = found["dataset"], found["version"]
    return {
        "runId": run["runId"], "name": run.get("name"), "runNumber": run.get("runNumber"),
        "jobId": str(run["jobId"]), "datasetId": dataset["datasetId"], "datasetName": dataset["name"],
        "versionId": version["versionId"], "versionName": version["name"], "versionNumber": version["number"],
        "modelId": run.get("modelId"), "startedAt": run.get("startedAt"), "finishedAt": run.get("finishedAt"),
        "finalMetrics": final_metrics, "sizeBytes": size_bytes, "family": _family_of(run), "tools": tools or [],
        "tryReason": try_refusal[0] if try_refusal else None, "tryMessage": try_refusal[1] if try_refusal else None,
    }


router.include_router(jobs)
