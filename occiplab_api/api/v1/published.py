"""``/api/v1/datasets`` and ``/api/v1/models/{run_id}``: published data, addressed by the dataset it belongs to.

A dataset is a named record that versions belong to (design: docs/design/published-datasets). These routes list and rename
datasets, list and read their versions, and start the options that work today (training, export) on a version. A version is still
stored under the job that made it, so each route finds that job from the dataset; the job itself may be gone.
"""

from __future__ import annotations

import asyncio
import logging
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
from occiplab_api.audit import audit
from occiplab_api.auth.access import require_dataset_access, require_run_access
from occiplab_api.auth.ownership import ensure_run_numbers, ensure_run_owner
from occiplab_api.dependencies import (
    get_current_user,
    get_evaluation_service,
    get_job_service,
    get_training_service,
    get_version_service,
)
from occiplab_api.idempotency import IdempotencyStore, fingerprint, validate_key
from occiplab_api.model_visibility import is_published
from occiplab_api.readiness import with_readiness
from occiplab_api.services.evaluation_service import EvaluationNotFound
from occiplab_api.services.health_service import HealthRefused
from occiplab_api.services.model_package import PackageStorageError
from occiplab_api.services.training_comparison import TrainingComparison, TrainingComparisonService
from occiplab_api.services.version_images_service import (
    BUILD_RETRY_AFTER_SECONDS,
    BuildBusy,
    ImagesUnavailable,
    VersionGone,
)
from occiplab_api.services.version_service import VersionInUse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Datasets"])
one = APIRouter(prefix="/api/v1/datasets/{dataset_id}", dependencies=[Depends(require_dataset_access)])

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


class RenameDataset(StrictRequest):
    name: Name


class HealthHeadline(CamelModel):
    """The headline of a saved health document: its title, its text and the next step it names."""

    title: str
    text: str
    next_step: str


class DatasetHealthSummary(CamelModel):
    """The saved health check of the newest ready version, as the dataset list shows it. ``state`` is always ``ready``:
    a check that is queued, running or failed has no saved document, so it is not shown here."""

    state: Literal["ready"]
    headline: HealthHeadline | None = None
    warnings: int = 0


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
    # The newest ready version's saved health check; null when it has none (never checked, unreadable, no ready version).
    health: DatasetHealthSummary | None = None
    # Up to four images of the newest ready version; null when there is no ready version.
    samples: list[VersionImage] | None = None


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


class ImageBox(CamelModel):
    class_id: int
    class_name: str | None = None
    # x, y, width, height in source-video pixels.
    box: list[float]
    # The outline's points in source-video pixels, where the version has one.
    outline: list[list[float]] | None = None


class ImageFinding(CamelModel):
    reason: str
    detail: str


class VersionImage(CamelModel):
    frame: int
    split: Literal["train", "val", "both"]
    boxes: list[ImageBox]
    findings: list[ImageFinding]
    job_id: str
    # A path of the signed-in content route, or null when there is no picture (see ``pictures`` of the page).
    preview_url: str | None = None


DatasetView.model_rebuild()  # ``DatasetView.samples`` names this model, which is defined below it


class ImagePictures(CamelModel):
    available: bool
    reason: Literal["job_deleted", "video_replaced", "unavailable"] | None = None
    message: str | None = None


class ImageClassCount(CamelModel):
    class_id: int
    name: str | None = None
    images: int


class ImageFindingCount(CamelModel):
    reason: str
    images: int


class ImageFindingFilter(CamelModel):
    checked: bool
    message: str | None = None
    items: list[ImageFindingCount]
    truncated: bool = False


class ImageFilters(CamelModel):
    splits: dict[str, int]
    classes: list[ImageClassCount]
    findings: ImageFindingFilter


class ImageFrameSize(CamelModel):
    width: int
    height: int


class VersionImagePage(CamelModel):
    items: list[VersionImage]
    # The images that match the filter (after ``every``), and the cursor of the next page.
    total: int
    next_cursor: str | None = None
    frame: ImageFrameSize
    pictures: ImagePictures
    # Counts over the whole version, so a filter can show what it would leave.
    filters: ImageFilters
    skipped_lines: int = 0
    skipped_files: int = 0
    index_truncated: bool = False


class Model(CamelModel):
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
    status: str
    settings: dict[str, Any] = Field(default_factory=dict)
    started_at: str | None = None
    finished_at: str | None = None
    final_metrics: dict[str, Any] | None = None
    # False when the weights were removed or the run did not finish.
    has_weights: bool = False


def _version_view(version: dict[str, Any]) -> dict[str, Any]:
    return {**version, "error": version.get("error") or None}


async def _dataset_view(request: Request, dataset: dict[str, Any], user: User, *, extras: bool = False) -> dict[str, Any]:
    """``extras`` adds the health summary and the sample pictures; only the listing asks for them."""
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
    health, samples = await _list_extras(request, user, ready[0] if ready else None) if extras else (None, None)
    return {
        **dataset, "sourceVideo": first_job.video_file if first_job else None,
        "jobName": job_service.display_name(first_job) if first_job else None, "jobDeleted": first_job is None,
        "versionCount": len(versions), "newestVersion": _version_view(newest) if newest else None,
        "frameCount": newest["frameCount"] if newest else 0, "classCounts": newest["classCounts"] if newest else {},
        "classColors": await get_version_service(request).class_colors(newest["jobId"]) if newest else {},
        "outputsCount": outputs,
        # The newest ready version's size; null when there is no ready version or its size is not measured yet.
        "sizeBytes": newest["sizeBytes"] if newest is not None and newest["state"] == "ready" else None,
        "health": health, "samples": samples,
    }


async def _list_extras(
    request: Request, user: User, version: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]] | None]:
    """``(health summary, sample images)`` of the newest ready version, or ``(None, None)`` when there is none.

    Each side is read on its own: a failure inside one is logged and leaves its field null, so the listing never fails
    because of them. The health side reads only the saved document (never a run, never a start); the samples side reads
    only the saved index (a missing one starts a background build, never an inline one).
    """
    if version is None:
        return None, None
    health: dict[str, Any] | None = None
    samples: list[dict[str, Any]] | None = None
    try:
        health = await request.app.state.container.services["health"].saved_summary(version["jobId"], version["versionId"])
    except Exception:
        logger.warning("Could not read the health summary of version %s", version["versionId"], exc_info=True)
    try:
        samples = await request.app.state.container.services["version_images"].samples(user, version)
    except Exception:
        logger.warning("Could not read the sample images of version %s", version["versionId"], exc_info=True)
    return health, samples


async def _version(request: Request, dataset: dict[str, Any], version_id: str) -> dict[str, Any]:
    for version in await get_version_service(request).list_for_dataset(dataset):
        if version["versionId"] == version_id:
            return version
    raise HTTPException(status_code=404, detail="Version not found.")


@router.get("/api/v1/datasets", response_model=DatasetList, operation_id="datasets_list",
            summary="Your datasets, newest first")
async def list_datasets(request: Request, user: User = Depends(get_current_user)):
    datasets = request.app.state.container.services["datasets"]
    rows = await datasets.list_for_user(user)
    semaphore = asyncio.Semaphore(8)

    async def bounded(dataset: dict[str, Any]) -> dict[str, Any]:
        async with semaphore:
            return await _dataset_view(request, dataset, user, extras=True)

    views = list(await asyncio.gather(*(bounded(d) for d in rows)))  # gather keeps the order of the datasets
    for view in views:
        newest = view.get("newestVersion")
        if newest is not None and newest["state"] == "ready" and newest.get("sizeBytes") is None:
            # The size is measured in the background; this listing answers null now, never waits for a blob listing.
            get_version_service(request).measure_size_later(newest["jobId"], newest["versionId"])
    return {"items": views}


@one.get("", response_model=DatasetView, operation_id="datasets_get", summary="Get a dataset")
async def get_dataset(
    dataset_id: str, request: Request, dataset: dict = Depends(require_dataset_access), user: User = Depends(get_current_user),
):
    return await _dataset_view(request, dataset, user)


@one.patch("", response_model=DatasetView, operation_id="datasets_rename", summary="Rename a dataset")
async def rename_dataset(
    dataset_id: str, body: RenameDataset, request: Request, dataset: dict = Depends(require_dataset_access),
    user: User = Depends(get_current_user),
):
    renamed = await request.app.state.container.services["datasets"].rename(dataset_id, body.name)
    if renamed is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return await _dataset_view(request, renamed, user)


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


@one.get("/versions/{version_id}/images", response_model=VersionImagePage, operation_id="datasets_versionImages",
         summary="The images of a version with its own labels, filtered and in pages",
         responses={409: {"description": "The files of this version cannot be read just now."}})
async def list_version_images(
    dataset_id: str, version_id: str, request: Request, response: Response,
    split: Literal["train", "val"] | None = Query(default=None),
    class_id: int | None = Query(default=None, alias="classId", ge=0, le=100_000),
    finding: str | None = Query(default=None, min_length=1, max_length=100),
    every: int = Query(default=1, ge=1, le=1000, description="Keep every Nth image of the filtered list"),
    limit: int = Query(default=50, ge=1, le=200),
    cursor: str | None = Query(default=None, max_length=9, pattern=r"^\d{1,9}$"),
    dataset: dict = Depends(require_dataset_access), user: User = Depends(get_current_user),
):
    """Labels are the version's own files, whatever happened to the job since. A picture is linked only through the signed-in content
    route, and only while the source job exists, is yours and its video is the one the version was made from; ``pictures`` says why not."""
    version = await _health_version(request, dataset, version_id)
    if version.get("state") != "ready":
        raise HTTPException(status_code=409, detail="That version is not ready yet.")
    response.headers["Cache-Control"] = "no-store"
    try:
        return await request.app.state.container.services["version_images"].read(
            user, version, split=split, class_id=class_id, finding=finding, every=every, limit=limit,
            offset=int(cursor) if cursor else 0,
        )
    except BuildBusy as exc:
        raise HTTPException(status_code=503, detail=exc.detail, headers={"Retry-After": str(BUILD_RETRY_AFTER_SECONDS)}) from exc
    except ImagesUnavailable as exc:
        raise HTTPException(status_code=409, detail=exc.detail) from exc
    except VersionGone:
        raise HTTPException(status_code=404, detail="Version not found.") from None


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


# -- evaluating a model on a version ----------------------------------------------------------------------------


class StartEvaluation(StrictRequest):
    """The two things the caller chooses. Where it runs, the weights, the classes and every key come from the server."""

    model_run_id: Annotated[str, StringConstraints(pattern=r"^train-[0-9a-f]{32}$")]
    split: Literal["val", "train", "all"]


class EvaluationSplitOption(CamelModel):
    id: str
    label: str
    help: str
    frames: int = Field(description="Frames of this version in the split (0: nothing to evaluate)")


class EvaluationClassOverlap(CamelModel):
    model: int = Field(description="Classes the model knows")
    shared: int = Field(description="Classes the model and this version name the same")
    model_only: list[str] = Field(description="Model classes this version does not have")
    version_only: list[str] = Field(description="Version classes the model does not have")


class EvaluationTrainedOn(CamelModel):
    dataset_id: str
    dataset_name: str
    version_id: str
    version_name: str
    version_number: int


class EvaluationCandidate(CamelModel):
    run_id: str
    name: str = Field(default="", description="The model's name (its owner's own, else the base model and the number)")
    run_number: int | None = Field(default=None, description="The owner's number of the model's training run")
    base_model: str | None = None
    family: str | None = None
    task: str | None = None
    trained_on: EvaluationTrainedOn
    finished_at: str | None = None
    final_metrics: dict[str, Any] | None = None
    placement: str = Field(description="machine, cloud or unknown: where the model was trained (only machine can be evaluated yet)")
    classes: EvaluationClassOverlap | None = None
    same_version: bool = Field(description="The model was trained on this very version")
    same_video: bool = Field(description="The model was trained on another version of the same video")
    evaluable: bool
    disabled_reason: str | None = Field(
        default=None, description="version-not-ready, no-frames, family, not-yet, no-machine, no-class-in-common or classes-unreadable",
    )
    disabled_message: str | None = None


class EvaluationCandidates(CamelModel):
    splits: list[EvaluationSplitOption]
    models: list[EvaluationCandidate]


class EvaluationModel(CamelModel):
    run_id: str
    name: str | None = Field(default=None, description="The model's name now (renames show here); the base model alone once its run is deleted")
    run_number: int | None = Field(default=None, description="The owner's number of the model's training run; null once the run is deleted")
    base_model: str
    family: str
    task: str
    trained_on_dataset: str
    trained_on_version: str
    weights_sha256: str
    deleted: bool = Field(description="The model's training run was deleted; the evaluation stays")


class Evaluation(CamelModel):
    """One evaluation. Everything here is mapped by the API or parsed by core from the stored document, never a worker's text."""

    evaluation_id: str
    dataset_id: str
    version_id: str
    split: Literal["val", "train", "all"]
    state: str = Field(description="QUEUED, RUNNING, COMPLETED, FAILED or CANCELLED")
    percent: float
    stage: str | None = Field(default=None, description="preparing, downloading, staging, cutting, predicting, scoring or uploading")
    created_at: str
    finished_at: str | None = None
    placement: str = Field(description="machine: where it runs, the machine the model was trained on")
    error: str | None = Field(default=None, description="One of a fixed set of reasons, for a failed or stopped evaluation")
    model: EvaluationModel
    classes: list[str] = Field(description="The document's class order: every model class, then the version-only classes")
    document: dict[str, Any] | None = Field(
        default=None, description="The validated result (type evaluation, version 1), only when COMPLETED and readable",
    )


class EvaluationList(CamelModel):
    items: list[Evaluation]


class ModelEvaluation(Evaluation):
    """An evaluation in the list of one model's evaluations: it also says how the evaluated version relates to the model's own."""

    same_version: bool | None = Field(default=None, description="The model was trained on the evaluated version; left out when that is not known")
    same_video: bool | None = Field(default=None, description="The model was trained on another version of the same video; left out when that is not known")


class ModelEvaluationList(CamelModel):
    items: list[ModelEvaluation]


class EvaluationFrame(CamelModel):
    index: int = Field(description="1 to 24: the document's worst-frame index")
    frame: int = Field(description="The frame number in the source video")
    url: str = Field(description="Short-lived read link to the clean JPEG")


class EvaluationFrames(CamelModel):
    frames: list[EvaluationFrame]


def _evaluation_not_found() -> HTTPException:
    return HTTPException(status_code=404, detail="Evaluation not found.")


@one.get("/versions/{version_id}/evaluations/candidates", response_model=EvaluationCandidates,
         operation_id="datasets_evaluationCandidates", summary="The models you can evaluate on a version, with their class overlap")
async def evaluation_candidates(
    dataset_id: str, version_id: str, request: Request, response: Response,
    dataset: dict = Depends(require_dataset_access), user: User = Depends(get_current_user),
):
    """Your trained models, each with where it was trained, how its classes meet this version's and why it cannot be
    evaluated (when it cannot). Nothing is hashed here; the splits carry the version's frame counts."""
    version = await _version(request, dataset, version_id)
    response.headers["Cache-Control"] = "no-store"
    await ensure_run_numbers(user, request)
    try:
        return await get_evaluation_service(request).candidates(dataset, version, user)
    except PackageStorageError as exc:
        raise HTTPException(status_code=503, detail="Training runs are unavailable") from exc


@one.post("/versions/{version_id}/evaluations", status_code=202, response_model=Evaluation,
          operation_id="datasets_startEvaluation", summary="Evaluate a model on a version",
          responses={200: {"description": "A completed evaluation of these weights, this version and split already exists; nothing was queued."},
                     409: {"description": "The model cannot be evaluated yet, the weights changed, no class is in common, or an evaluation is already running."},
                     429: {"description": "Too many evaluations started in a minute."},
                     503: {"description": "The weights could not be checked; try again."}})
async def start_evaluation(
    dataset_id: str, version_id: str, body: StartEvaluation, request: Request, response: Response,
    dataset: dict = Depends(require_dataset_access), user: User = Depends(get_current_user),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
):
    """Starts an evaluation of one of your models on a version's frames (validation by default in the page). The model runs on the
    machine it was trained on: a model trained in the cloud, or whose origin is unknown, is a 409 for now. With an
    ``Idempotency-Key`` a retry returns the evaluation it started."""
    version = await _version(request, dataset, version_id)
    try:
        await ensure_run_owner(user, body.model_run_id, request)
    except HTTPException as exc:
        if exc.status_code != 404:
            raise
        raise HTTPException(status_code=404, detail="Model not found.") from None
    service = get_evaluation_service(request)
    key = validate_key(idempotency_key)
    blob = request.app.state.container.blob_client
    store = IdempotencyStore(blob, get_tunables().job_requests_container) if (key and blob) else None
    fp = fingerprint({"datasetId": dataset_id, "versionId": version_id, **body.model_dump()})
    outcome: dict[str, bool] = {}

    async def start() -> str:
        view, created = await service.start(dataset, version, user, body.model_run_id, body.split)
        outcome["created"] = created
        return str(view["evaluationId"])

    try:
        if store is None:
            evaluation_id = await start()
            view = await service.get(dataset, version, evaluation_id)
        else:
            assert key is not None
            async with store.lock(user.user_id, key):
                view = None
                known = await store.lookup(user.user_id, key, fp)
                if known is not None:
                    try:
                        view = await service.get(dataset, version, known)
                    except EvaluationNotFound:
                        view = None  # the earlier evaluation is gone (its version or model was deleted): this is a fresh start
                if view is None:
                    view = await service.get(dataset, version, await start())
                evaluation_id = str(view["evaluationId"])
                await store.remember(user.user_id, key, fp, evaluation_id)
    except PackageStorageError as exc:
        raise HTTPException(status_code=503, detail="Training runs are unavailable") from exc
    except EvaluationNotFound as exc:
        raise _evaluation_not_found() from exc
    response.status_code = 202 if outcome.get("created", view["state"] != "COMPLETED") else 200
    response.headers["Location"] = f"/api/v1/datasets/{dataset_id}/versions/{version_id}/evaluations/{evaluation_id}"
    response.headers["Cache-Control"] = "no-store"
    return view


@one.get("/versions/{version_id}/evaluations", response_model=EvaluationList, operation_id="datasets_evaluations",
         summary="The evaluations of a version, newest first")
async def list_evaluations(
    dataset_id: str, version_id: str, request: Request, response: Response, dataset: dict = Depends(require_dataset_access),
):
    """Without their documents: open one to read its scores."""
    version = await _version(request, dataset, version_id)
    response.headers["Cache-Control"] = "no-store"
    return {"items": await get_evaluation_service(request).list_for_version(dataset, version)}


@one.get("/versions/{version_id}/evaluations/{evaluation_id}", response_model=Evaluation,
         operation_id="datasets_evaluation", summary="One evaluation and, once it is completed, its result")
async def get_evaluation(
    dataset_id: str, version_id: str, evaluation_id: str, request: Request, response: Response,
    dataset: dict = Depends(require_dataset_access), user: User = Depends(get_current_user),
):
    """While it is active this costs one small read. A completed evaluation's stored document is read with a bound and parsed
    against what the API recorded; one that does not match reads as FAILED with a fixed text."""
    version = await _version(request, dataset, version_id)
    service = get_evaluation_service(request)
    try:
        view = await service.get(dataset, version, evaluation_id)
    except EvaluationNotFound as exc:
        raise _evaluation_not_found() from exc
    response.headers["Cache-Control"] = "no-store"
    service.note_opened(view, int(user.user_id))
    return view


@one.post("/versions/{version_id}/evaluations/{evaluation_id}/cancel", status_code=202, response_model=Evaluation,
          operation_id="datasets_cancelEvaluation", summary="Stop an evaluation")
async def cancel_evaluation(
    dataset_id: str, version_id: str, evaluation_id: str, request: Request, response: Response,
    dataset: dict = Depends(require_dataset_access), user: User = Depends(get_current_user),
):
    version = await _version(request, dataset, version_id)
    try:
        view = await get_evaluation_service(request).cancel(dataset, version, evaluation_id, user.user_id)
    except EvaluationNotFound as exc:
        raise _evaluation_not_found() from exc
    response.headers["Cache-Control"] = "no-store"
    return view


@one.get("/versions/{version_id}/evaluations/{evaluation_id}/frames", response_model=EvaluationFrames,
         operation_id="datasets_evaluationFrames", summary="Links to the worst frames of a completed evaluation")
async def evaluation_frames(
    dataset_id: str, version_id: str, evaluation_id: str, request: Request, response: Response,
    index: int | None = Query(default=None, ge=1, le=24, description="Only this worst-frame index"),
    dataset: dict = Depends(require_dataset_access),
):
    """Short-lived JPEG links, only for the frames the stored document lists and only for pictures that passed a size and type
    check. The links are inline JPEGs; the answer is never cached."""
    version = await _version(request, dataset, version_id)
    try:
        frames = await get_evaluation_service(request).frame_links(dataset, version, evaluation_id, index)
    except EvaluationNotFound as exc:
        raise _evaluation_not_found() from exc
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return {"frames": frames}


@one.post("/versions/{version_id}/evaluations/{evaluation_id}/review-opened", status_code=204,
          operation_id="datasets_evaluationReviewOpened", summary="Note that a worst frame was opened in Review",
          responses={429: {"description": "Too many notes in a minute."}})
async def evaluation_review_opened(
    dataset_id: str, version_id: str, evaluation_id: str, request: Request,
    dataset: dict = Depends(require_dataset_access), user: User = Depends(get_current_user),
):
    """Writes one audit line (once per evaluation and person in a few minutes) and nothing else; a flood of them is a 429."""
    version = await _version(request, dataset, version_id)
    try:
        await get_evaluation_service(request).opened(dataset, version, evaluation_id, int(user.user_id))
    except EvaluationNotFound as exc:
        raise _evaluation_not_found() from exc
    return Response(status_code=204)


@one.get("/versions/{version_id}/training-comparison", response_model=TrainingComparison,
         operation_id="datasets_compareTraining", summary="Compare finished training runs of a version",
         responses={404: {"description": "One of the runs does not exist, is not yours or is not of a tier your account holds."},
                    409: {"description": "The runs were not all trained on this version, are not all finished or do not all do the same task."},
                    422: {"description": "The run ids are not 2 to 5 distinct, well-formed tokens."}})
async def compare_training(
    dataset_id: str, version_id: str, request: Request, response: Response,
    run: list[str] = Query(..., description="The finished training runs to compare, 2 to 5 of them"),
    dataset: dict = Depends(require_dataset_access), user: User = Depends(get_current_user),
):
    """The asked finished runs of this version, oldest first, each with its epoch series and best epoch."""
    response.headers["Cache-Control"] = "no-store"
    version = await _version(request, dataset, version_id)
    await ensure_run_numbers(user, request)
    return await TrainingComparisonService(request.app.state.container).compare(request, dataset, version, user, run)


@router.get("/api/v1/models/{run_id}", response_model=Model, dependencies=[Depends(require_run_access)],
            operation_id="models_get", summary="One trained model: what it was trained on and how it scored")
async def get_model(run_id: str, request: Request, user: User = Depends(get_current_user)):
    return await _model_view(run_id, request, user)


async def _model_view(run_id: str, request: Request, user: User) -> dict[str, Any]:
    """One of the caller's published models; a missing, unpublished or foreign one is a 404 (stricter than ``require_run_access``)."""
    training = get_training_service(request)
    await ensure_run_numbers(user, request)
    run = next((r for r in await training.list_runs() if r["runId"] == run_id), None)
    found = (await outputs_api.version_index(request, user)).get(run["versionId"] or "") if run else None
    if run is None or found is None or not is_published(run):
        raise HTTPException(status_code=404, detail="Training run not found.")
    metrics = await training.get_run_metrics(run_id) or {}
    base = outputs_api._model_row(run, found, metrics.get("finalMetrics"))
    return {
        **base, "status": run["status"], "settings": {"modelId": run.get("modelId"), **(run.get("settings") or {})},
        "hasWeights": run["status"] == "COMPLETED" and bool(run.get("modelPath")),
    }


@router.get("/api/v1/models/{run_id}/evaluations", response_model=ModelEvaluationList, response_model_exclude_unset=True,
            dependencies=[Depends(require_run_access)], operation_id="models_evaluations",
            summary="Every evaluation of one model, newest first",
            responses={404: {"description": "Not a model of yours."}})
async def model_evaluations(run_id: str, request: Request, response: Response, user: User = Depends(get_current_user)):
    """Without their documents: open one through its dataset version. Only your own datasets are searched, and an evaluation counts
    only when both the model and the dataset are the ones it names."""
    response.headers["Cache-Control"] = "no-store"
    model = await _model_view(run_id, request, user)  # found exactly as GET does
    index = await outputs_api.version_index(request, user)
    items = await get_evaluation_service(request).list_for_model(run_id, index, model["versionId"])
    return {"items": items}


class RenameModel(StrictRequest):
    name: str = Field(max_length=400, description="1 to 80 characters after trimming, no control characters; empty or blank goes back to the default name")


def _unsafe_char(c: str) -> bool:
    """A control character, or one that hides or reorders text (zero-width and bidi marks and overrides)."""
    n = ord(c)
    return n < 32 or n == 127 or 0x80 <= n < 0xA0 or 0x200B <= n <= 0x200F or 0x202A <= n <= 0x202E or 0x2066 <= n <= 0x2069


def _checked_name(value: str) -> str:
    name = value.strip()
    if len(name) > 80 or any(_unsafe_char(c) for c in name):
        raise HTTPException(status_code=422, detail="name must be 1 to 80 characters with no control characters.")
    return name


@router.patch("/api/v1/models/{run_id}", response_model=Model, dependencies=[Depends(require_run_access)],
              operation_id="models_rename", summary="Rename a model (empty goes back to the default name)",
              responses={404: {"description": "Not a model of yours."}, 422: {"description": "The name is longer than 80 characters or has control characters."}})
async def rename_model(run_id: str, body: RenameModel, request: Request, user: User = Depends(get_current_user)):
    """Sets the model's own name; two models may share one. An empty or blank name goes back to ``<base model>-<number>``."""
    name = _checked_name(body.name)
    await _model_view(run_id, request, user)  # found exactly as GET does: 404 when missing, unpublished or somebody else's
    try:
        await get_training_service(request).rename_run(run_id, name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Training run not found.") from exc
    audit("model.renamed", user=user.user_id, run=run_id, reset=not name)
    return await _model_view(run_id, request, user)


router.include_router(one)
