"""Exports, the outputs made from a version, and the app-wide Datasets and Models libraries.

An *output* is what a tool leaves behind when it runs on a version: a trained model, an export file, and later reports and
new versions (design contract section 6). ``GET .../outputs`` lists them under their version; ``POST .../exports`` is the
first tool that is not training. The libraries list every version and every model across the caller's jobs.
"""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import Field

from foundry_api import exports
from foundry_api.api.schemas import CamelModel, StrictRequest
from foundry_api.auth.access import require_job_access
from foundry_api.auth.ownership import job_ids_for_user
from foundry_api.blob import keys
from foundry_api.blob.client import BlobStorageError
from foundry_api.config.tunables import get_tunables
from foundry_api.dependencies import get_current_user, get_job_service, get_training_service, get_version_service
from foundry_api.dispatch.messages import JobKind
from foundry_api.dispatch.service import RunConflict, RunLimitReached, RunNotFound
from foundry_api.dispatch.state_machine import RunState
from foundry_api.idempotency import IdempotencyStore, fingerprint, validate_key
from foundry_api.models import User

router = APIRouter(tags=["Dataset outputs"])
jobs = APIRouter(prefix="/api/v1/jobs/{job_id}", dependencies=[Depends(require_job_access)])


class StartExport(StrictRequest):
    format: Literal["yolo", "coco", "voc", "masks"]
    # Also cut the frames out of the source video into images/train and images/val.
    include_frames: bool = False


class OutputResult(CamelModel):
    model_run_id: str | None = None
    download_path: str | None = None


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


class LibraryVersion(CamelModel):
    version_id: str
    job_id: str
    video_file: str | None = None
    number: int
    name: str
    created_at: str
    state: str
    frame_count: int = 0
    class_counts: dict[str, int] = Field(default_factory=dict)
    outputs_count: int = 0


class LibraryModel(CamelModel):
    run_id: str
    job_id: str
    video_file: str | None = None
    version_id: str | None = None
    version_name: str | None = None
    model_id: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    final_metrics: dict[str, Any] | None = None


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
        done = run["status"] == "COMPLETED" and bool(run.get("modelPath"))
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
    found.sort(key=lambda o: o.get("createdAt") or "", reverse=True)
    return found


@jobs.get("/versions/{version_id}/outputs", response_model=OutputList, operation_id="outputs_list",
          summary="Everything made from a version, newest first")
async def list_outputs(job_id: str, version_id: str, request: Request, user: User = Depends(get_current_user)):
    if await get_version_service(request).get(job_id, version_id) is None:
        raise HTTPException(status_code=404, detail="Version not found.")
    return {"items": await _outputs(request, job_id, version_id)}


@jobs.post("/versions/{version_id}/exports", status_code=202, response_model=DatasetOutput, operation_id="exports_start",
           summary="Export a version as a zip")
async def start_export(
    job_id: str, version_id: str, body: StartExport, request: Request, response: Response,
    user: User = Depends(get_current_user),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
):
    """Queues an export of the version in the chosen format. With an ``Idempotency-Key`` a retry returns the export it started."""
    container = request.app.state.container
    versions = get_version_service(request)
    version = await versions.get(job_id, version_id)
    if version is None:
        raise HTTPException(status_code=404, detail="Version not found.")
    if version["state"] != "ready":
        raise HTTPException(status_code=409, detail="That version is not ready yet.")
    job = await get_job_service(request).get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")

    key = validate_key(idempotency_key)
    blob = container.blob_client
    store = IdempotencyStore(blob, get_tunables().job_requests_container) if (key and blob) else None
    fp = fingerprint({"jobId": job_id, "versionId": version_id, **body.model_dump()})

    async def start() -> str:
        export_id = exports.new_export_id()
        training_container = container.settings.blob.training_container
        payload = {
            "job_id": job_id, "export_id": export_id, "format": body.format, "include_frames": body.include_frames,
            "tenant_id": str(job.user_id) if job.user_id else None,
            "version_id": version_id, "version_container": container.settings.blob.dataset_version_container,
            "version_prefix": keys.version_prefix(job_id, version_id),
            "artifact_container": training_container, "artifact_key": exports.export_zip_key(job_id, export_id),
            "video_key": keys.video_key(job_id, job.video_file), "video_container": container.settings.blob.video_container,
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
    response.headers["Location"] = f"/api/v1/jobs/{job_id}/exports/{export_id}/download"
    for output in await _outputs(request, job_id, version_id):
        if output["outputId"] == export_id:
            return output
    raise HTTPException(status_code=404, detail="Export not found.")


@jobs.get("/exports/{export_id}/download", status_code=302, operation_id="exports_download",
          summary="Download a finished export")
async def download_export(
    job_id: str, export_id: str, request: Request,
    redirect: bool = Query(default=True, description="false: answer with the link as JSON instead of redirecting"),
    user: User = Depends(get_current_user),
):
    """Redirects to a short-lived read-only link for the export's zip. A browser link cannot send the bearer token, so a page asks
    with ``redirect=false`` and opens the returned link itself."""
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


@router.get("/api/v1/versions", response_model=list[LibraryVersion], operation_id="versions_library",
            summary="Every version of your jobs")
async def library_versions(request: Request, user: User = Depends(get_current_user)):
    """The Datasets library: the published versions across all your jobs, newest first."""
    versions = get_version_service(request)
    job_service = get_job_service(request)
    items: list[dict[str, Any]] = []
    for job_id in sorted(await job_ids_for_user(user, request)):
        job = await job_service.get_job(job_id)
        listed = await versions.list(job_id)
        if not listed:
            continue
        counts: dict[str, int] = {}
        for output in await _outputs(request, job_id, None):
            counts[output["versionId"]] = counts.get(output["versionId"], 0) + 1
        for v in listed:
            items.append({**v, "videoFile": job.video_file if job else None, "outputsCount": counts.get(v["versionId"], 0)})
    items.sort(key=lambda v: v["createdAt"], reverse=True)
    return items


@router.get("/api/v1/models", response_model=list[LibraryModel], operation_id="models_library",
            summary="Every trained model of your jobs")
async def library_models(request: Request, user: User = Depends(get_current_user)):
    """The Models library: finished training runs across your jobs, each with the version it was trained on."""
    owned = await job_ids_for_user(user, request)
    versions = get_version_service(request)
    job_service = get_job_service(request)
    names: dict[tuple[str, str], str] = {}
    files: dict[str, str | None] = {}
    models: list[dict[str, Any]] = []
    for run in await get_training_service(request).list_runs(job_ids=owned):
        if run["status"] != "COMPLETED" or not run.get("modelPath"):
            continue
        job_id = str(run["jobId"])
        if job_id not in files:
            job = await job_service.get_job(job_id)
            files[job_id] = job.video_file if job else None
            for v in await versions.list(job_id):
                names[(job_id, v["versionId"])] = v["name"]
        metrics = await get_training_service(request).get_run_metrics(run["runId"])
        models.append({
            "runId": run["runId"], "jobId": job_id, "videoFile": files[job_id], "versionId": run.get("versionId"),
            "versionName": names.get((job_id, run.get("versionId") or "")), "modelId": run.get("modelId"),
            "startedAt": run.get("startedAt"), "finishedAt": run.get("finishedAt"),
            "finalMetrics": (metrics or {}).get("finalMetrics"),
        })
    return models


router.include_router(jobs)
