"""``/api/v1`` training runs and the model catalog.

Training runs as resources. Checks: ownership through the run's job, the
dispatch-limit check, the model-path check. The shape: nouns, ``202`` + ``Location`` on start, ``Idempotency-Key`` on start,
camelCase bodies and a ``302`` to a short-lived link for the weights.
"""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import Field, StrictFloat, StrictInt, StrictStr, field_validator
from starlette.requests import ClientDisconnect

from cvf_core.blob import keys
from cvf_core.blob.client import BlobStorageError
from cvf_core.domain.catalog import load_catalog
from cvf_core.domain.licences import effective_licence, effective_tier, licence_json
from cvf_core.domain.model_package import download_filename
from cvf_core.domain.models import User
from cvf_core.domain.training_contract import load_training_contract, resolve_parameters, validate_parameters
from cvf_core.domain.training_results import MAX_PREDICTION_BYTES
from cvf_core.queue.messages import JobKind
from cvf_core.settings.tunables import get_tunables
from occiplab_api import model_predictions
from occiplab_api.api.schemas import (
    CamelModel,
    Placement,
    StrictRequest,
    Waiting,
    placement_view,
    waiting_view,
)
from occiplab_api.api.v1.me import saved_preferences
from occiplab_api.audit import audit
from occiplab_api.auth.access import require_job_access, require_run_access
from occiplab_api.auth.ownership import (
    ensure_job_owner,
    ensure_run_numbers,
    ensure_run_owner,
    job_ids_for_user,
    published_job_ids_for_user,
)
from occiplab_api.compute.targets import (
    ComputeTarget,
    DeviceNotFound,
    DeviceUnavailable,
    MachineNotFound,
    NoMachines,
    TargetNotAllowed,
    resolve_placement,
    to_http,
)
from occiplab_api.dependencies import (
    get_current_user,
    get_model_export_service,
    get_package_service,
    get_prediction_service,
    get_training_service,
)
from occiplab_api.idempotency import IdempotencyStore, fingerprint, validate_key
from occiplab_api.services import prediction_service
from occiplab_api.services.entitlements import allows
from occiplab_api.services.model_export_service import ExportNotFound
from occiplab_api.services.model_package import PackageStorageError
from occiplab_api.services.prediction_service import (
    DOWNLOAD_FORMATS,
    IMAGE_TOO_BIG,
    NOT_AN_IMAGE,
    PredictionNotFound,
)

router = APIRouter(tags=["Training runs"])


class StartTrainingRun(StrictRequest):
    model_id: str = Field(min_length=1, max_length=100)
    # The legacy knobs. Optional: the training contract's defaults fill in whatever is left out.
    # Range checks are done by the contract validation, not by pydantic constraints, so the error
    # messages name the parameter. StrictInt rejects booleans.
    epochs: StrictInt | None = None
    batch_size: StrictInt | None = None
    image_size: StrictInt | None = None
    # A preset fills the parameters; ``parameters`` then overrides individual values.
    # The contract validation checks that the preset is one of the three.
    preset: str | None = None
    # Strict union: booleans are never accepted as numbers (lax pydantic would turn true into 1).
    parameters: dict[str, StrictInt | StrictFloat | StrictStr] | None = None
    # The published version to train on. Without it, the newest ready version is used.
    version_id: str | None = Field(default=None, max_length=64)
    # Where the run goes: the cloud (the default) or one of the user's machines.
    target: ComputeTarget | None = None

    @field_validator("parameters")
    @classmethod
    def _at_most_32_parameters(
        cls, value: dict[str, StrictInt | StrictFloat | StrictStr] | None
    ) -> dict[str, StrictInt | StrictFloat | StrictStr] | None:
        if value is not None and len(value) > 32:
            raise ValueError("parameters must have at most 32 entries")
        return value


class TrainingRunSummary(CamelModel):
    run_id: str
    name: str = Field(default="", description="What the run is called: its owner's own name, else the base model and the number (yolo26n-28)")
    run_number: int | None = Field(default=None, description="The owner's number of this run; it never changes. Null only while it is being given")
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
    published: bool = True
    placement: Placement | None = None
    waiting: Waiting | None = None


class TrainingRunDetail(TrainingRunSummary):
    metrics: dict[str, Any] | None = None


class CatalogModel(CamelModel):
    id: str
    name: str
    family: str
    tier: str
    licence: dict | None = None
    hint: str | None = Field(default=None, description="A short size hint comparing the models of one family; absent when the model has none.")


class PredictionImage(CamelModel):
    index: int
    url: str


class PredictionImages(CamelModel):
    items: list[PredictionImage]


class PackageWeights(CamelModel):
    file: str
    format: str
    format_label: str
    size: int
    sha256: str | None
    recorded_sha256: str | None
    checksum: str = Field(description="verified, computed, mismatch or unavailable")


class PackageFile(CamelModel):
    name: str
    size: int


class ModelPackage(CamelModel):
    """A completed run's model package as the API builds it (the stored copy is only compared, never served)."""

    manifest: dict[str, Any] | None
    source: str = Field(description="package when the worker's package was read, else synthesised")
    weights: PackageWeights
    licence: dict[str, Any] | None
    tier: str
    files: list[PackageFile]


class StartModelExport(StrictRequest):
    """The one thing the caller chooses: the format. Where it runs, the file names and the weights all come from the server."""

    format: Literal["onnx"]


class ExportFile(CamelModel):
    name: str = Field(description="The file name a download is saved as.")
    size: int = Field(description="The API's own measure of the stored file.")
    sha256: str | None = Field(description="The API's own SHA-256 of the stored file (null while it could not be hashed).")


class ExportParity(CamelModel):
    images: int
    source: str = Field(description="stored: the run's validation pictures; generated: synthetic pictures")
    max_abs_diff: float
    rtol: float
    atol: float


class ModelExport(CamelModel):
    """One export of a run. Everything here is mapped or measured by the API, never copied from a worker's text."""

    export_id: str
    format: str
    state: str = Field(description="QUEUED, RUNNING, COMPLETED, FAILED or CANCELLED")
    percent: float
    stage: str | None = Field(default=None, description="preparing, downloading, staging, converting, verifying or uploading")
    created_at: str
    finished_at: str | None = None
    placement: str = Field(description="cloud or machine: where it runs, copied from where the run was trained")
    error: str | None = Field(default=None, description="One of a fixed set of reasons, for a failed or stopped export")
    checksum: str | None = Field(
        default=None, description="verified, mismatch or unavailable (completed exports only); only verified is downloadable"
    )
    file: ExportFile | None = None
    parity: ExportParity | None = None
    opset: int | None = None
    image_size: int | None = None
    framework_versions: dict[str, str] | None = None
    download_path: str | None = Field(default=None, description="The download route, only for a verified export")


class ExportFormatInfo(CamelModel):
    format: str
    label: str
    extension: str
    help: str
    machine_only: bool = Field(description="The run was trained on a machine, so it can only be exported on a machine")


class ModelExports(CamelModel):
    exports: list[ModelExport] = Field(description="The latest export of each format")
    formats: list[ExportFormatInfo] = Field(description="The formats the run's family can be exported to (none: not yet)")


async def _run_owner_check(run_id: str, user: User, request: Request) -> None:
    """A training run carries no user of its own: it belongs to whoever owns its job."""
    await ensure_run_owner(user, run_id, request)


def _contract_values(body: StartTrainingRun, user: User) -> tuple[str | None, dict[str, Any], bool]:
    """The family, the resolved parameters and the preset-changed flag for a start body, checked
    against the training contract. An unknown model has no family: the service's own model check
    answers those (a 400), so the contract step is skipped for them. A model whose tier the
    account lacks is refused here, before anything is queued or recorded."""
    model = load_catalog().training_model(body.model_id)
    if model is None:
        return None, {}, False
    if not allows(user, effective_tier(model.id)):
        raise HTTPException(status_code=403, detail="This model needs a licence your account does not have.")
    values: dict[str, Any] = dict(body.parameters or {})
    for name, value in (("epochs", body.epochs), ("batchSize", body.batch_size), ("imageSize", body.image_size)):
        if value is None:
            continue
        if name in values and values[name] != value:
            raise HTTPException(
                status_code=422,
                detail=f"parameter '{name}': given both as a top-level field and inside parameters with a different value",
            )
        values[name] = value
    contract = load_training_contract()
    try:
        resolved, preset_changed = resolve_parameters(contract, model.family, body.preset, values)
        validate_parameters(contract, model.family, resolved)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return model.family, resolved, preset_changed


async def dispatch_training(job_id: str, body: StartTrainingRun, request: Request, user: User) -> str:
    """Check the caller's limit, prepare and queue the run; returns its id."""
    runs = request.app.state.container.services.get("runs")
    if runs is None:
        raise HTTPException(status_code=503, detail="Work dispatch is not configured.")
    from occiplab_api.dispatch.service import RunLimitReached

    family, parameters, preset_changed = _contract_values(body, user)
    # Where the run goes: the request's target, else the saved choice, else the cloud.
    saved = await saved_preferences(request, user.user_id)
    saved_choice = (saved.get("computeTargets") or {}).get(JobKind.TRAINING_RUN.value)
    try:
        placement = await resolve_placement(
            JobKind.TRAINING_RUN, body.target, user.user_id,
            compute=request.app.state.container.services.get("compute"), saved=saved_choice,
        )
    except (TargetNotAllowed, MachineNotFound, NoMachines, DeviceNotFound, DeviceUnavailable) as exc:
        raise to_http(exc) from exc
    try:
        await runs.ensure_capacity(user.user_id)
    except RunLimitReached as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    try:
        kwargs: dict = {}
        if placement is not None and placement.type == "machine":
            kwargs["placement"] = placement
        return await get_training_service(request).start_training(
            job_id, body.model_id, family, parameters, body.preset, preset_changed, body.version_id, user.user_id,
            **kwargs,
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
    """A short-lived read-only link to the run's trained weights, signed as an attachment of a fixed type."""
    service = get_training_service(request)
    metrics = await service.get_run_metrics(run_id)
    if metrics is None:
        raise HTTPException(status_code=404, detail=f"Unknown training run: {run_id}")
    container = request.app.state.container.settings.blob.training_container
    # The key is derived from the run id, never read from a stored file.
    key = keys.training_key(run_id, "models/best.pt")
    if metrics.get("modelPath") != f"blob://{container}/{key}":
        raise HTTPException(status_code=404, detail="This run has no trained model")
    blob_client = request.app.state.container.blob_client
    if blob_client is None:
        raise HTTPException(status_code=503, detail="Blob storage is unavailable")
    row = await service.run_row(run_id) or {}
    family_id = (row.get("settings") or {}).get("family") if isinstance(row.get("settings"), dict) else None
    family = load_training_contract().family(family_id) if isinstance(family_id, str) else None
    weights_file = family.artifact.weights_file if family else "best.pt"
    name = download_filename(str(row.get("modelId") or ""), run_id, weights_file)
    try:
        if await asyncio.to_thread(blob_client.get_size, container, key) is None:
            raise HTTPException(status_code=404, detail="The trained model is no longer available")
        return await asyncio.to_thread(
            blob_client.generate_download_sas, container, key,
            content_disposition=f'attachment; filename="{name}"', content_type="application/octet-stream",
        )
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
        return await dispatch_training(job_id, body, request, user)

    if store is None:
        run_id = await start()
    else:
        assert key is not None
        async with store.lock(user.user_id, key):
            run_id = await store.lookup(user.user_id, key, fp) or await start()
            await store.remember(user.user_id, key, fp, run_id)
    response.headers["Location"] = f"/api/v1/training-runs/{run_id}"
    return await _summary(request, run_id, user)


async def _placement_fields(request: Request, run: dict[str, Any], user: User) -> tuple[Placement | None, Waiting | None]:
    """The placement and waiting fields of a training run, from its JobRuns row (none for a cloud run)."""
    runs = request.app.state.container.services.get("runs")
    job_id = run.get("jobId")
    if runs is None or not job_id:
        return None, None
    from occiplab_api.dispatch.service import RunNotFound

    try:
        record = await runs.get(str(job_id), run["runId"])
    except RunNotFound:
        return None, None
    machines = []
    if record.on_machine:
        service = request.app.state.container.services.get("compute")
        if service is not None:
            machines = await service.list_machines(user.user_id)
    return placement_view(record, machines), waiting_view(record, machines)


async def _summary(request: Request, run_id: str, user: User) -> dict[str, Any]:
    await ensure_run_numbers(user, request)
    runs = await get_training_service(request).list_runs()
    for run in runs:
        if run["runId"] == run_id:
            placement, waiting = await _placement_fields(request, run, user)
            return {**run, "placement": placement, "waiting": waiting}
    raise HTTPException(status_code=404, detail="Training run not found.")


@router.get("/api/v1/training-runs", response_model=list[TrainingRunSummary],
            operation_id="trainingRuns_list", summary="List your training runs, newest first")
async def list_training_runs(
    request: Request,
    job_id: str | None = Query(default=None, alias="jobId"),
    status: str | None = Query(default=None, max_length=32),
    user: User = Depends(get_current_user),
):
    owned = await job_ids_for_user(user, request) | await published_job_ids_for_user(user, request)
    if job_id is not None:
        await ensure_job_owner(user, job_id, request)
        owned = {job_id}
    await ensure_run_numbers(user, request)
    runs = await get_training_service(request).list_runs(job_ids=owned)
    if status:
        runs = [r for r in runs if r["status"] == status.upper()]
    return [
        {**run, "placement": p, "waiting": w}
        for run, (p, w) in zip(runs, [await _placement_fields(request, r, user) for r in runs])
    ]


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
    detail = dict(await _summary(request, run_id, user))
    if include == "metrics":
        metrics = await get_training_service(request).get_run_metrics(run_id)
        if metrics is None:
            raise HTTPException(status_code=404, detail=f"Unknown training run: {run_id}")
        detail["metrics"] = metrics
    elif include:
        raise HTTPException(status_code=400, detail="Unknown include value. Allowed: metrics.")
    return detail


@router.post("/api/v1/training-runs/{run_id}/publish", response_model=TrainingRunDetail,
             dependencies=[Depends(require_run_access)],
             operation_id="trainingRuns_publish", summary="Publish a finished training run's model (a visibility rule only: the owner's weights and package downloads are not gated by it)")
async def publish_training_run(run_id: str, request: Request, user: User = Depends(get_current_user)):
    """Makes the model of a COMPLETED run appear in the Models library and available to export and
    evaluate. Publishing again is a no-op. Any other status is a 409.

    Publishing is a visibility rule only: it does not gate the owner's own downloads of the weights or the package,
    which stay available before and after."""
    await _run_owner_check(run_id, user, request)
    try:
        changed = await get_training_service(request).publish_run(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Training run not found.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail="Only a completed training run can be published.") from exc
    if changed:
        audit("model.published", user=user.user_id, run=run_id)
    return await _summary(request, run_id, user)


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
    return await _summary(request, run_id, user)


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
        return JSONResponse(
            {"url": link}, headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
        )
    return RedirectResponse(link, status_code=302)


@router.get("/api/v1/training-runs/{run_id}/package", response_model=ModelPackage,
            dependencies=[Depends(require_run_access)],
            operation_id="trainingRuns_package", summary="The model package of a completed run")
async def run_package(
    run_id: str,
    request: Request,
    response: Response,
    user: User = Depends(get_current_user),
):
    """The run's weights facts, checksum state, licence and file list. Built by the API from its own records;
    the checksum is the API's hash of the weights now in storage."""
    try:
        package = await get_package_service(request).describe(run_id, str(user.user_id))
    except PackageStorageError as exc:
        raise HTTPException(status_code=503, detail="Training runs are unavailable") from exc
    if package is None:
        raise HTTPException(status_code=404, detail="This run has no trained model")
    response.headers["Cache-Control"] = "no-store"
    return package


@router.get("/api/v1/training-runs/{run_id}/package/files/{name:path}",
            dependencies=[Depends(require_run_access)],
            operation_id="trainingRuns_packageFile", summary="Download model.json or a licence file of a run's package",
            responses={200: {"description": "The file as an attachment.", "content": {
                "application/json": {}, "text/plain": {}}}})
async def run_package_file(
    run_id: str,
    name: str,
    request: Request,
    user: User = Depends(get_current_user),
):
    """Only ``model.json`` and the run's licence files, as bytes the API built; any other name is a 404."""
    # The router's ``$`` also matches before a trailing newline, so ``model.json%0A`` would reach here as ``model.json``.
    if request.scope.get("path", "").partition("/package/files/")[2] != name:
        raise HTTPException(status_code=404, detail="No such file in this run's package")
    try:
        found = await get_package_service(request).file(run_id, name, str(user.user_id))
    except PackageStorageError as exc:
        raise HTTPException(status_code=503, detail="Training runs are unavailable") from exc
    if found is None:
        raise HTTPException(status_code=404, detail="No such file in this run's package")
    body, content_type, file_name = found
    return Response(
        content=body,
        media_type=None,
        headers={
            "Content-Type": content_type,
            "Content-Disposition": f'attachment; filename="{file_name}"',
            "Content-Length": str(len(body)),
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
        },
    )


@router.get("/api/v1/training-runs/{run_id}/artifacts/predictions", response_model=PredictionImages,
            dependencies=[Depends(require_run_access)],
            operation_id="trainingRuns_predictions", summary="Links to the run's sample prediction images")
async def prediction_links(
    run_id: str,
    request: Request,
    response: Response,
    user: User = Depends(get_current_user),
):
    """Short-lived read links to the run's sample prediction images, one per stored image.

    An unfinished run, or one without a readable predictions document, gets an empty list. An image
    that is no longer there, or larger than the size cap, is left out. The answer is never cached.
    """
    pairs = await get_training_service(request).get_prediction_image_keys(run_id)
    items: list[PredictionImage] = []
    if pairs:
        blob_client = request.app.state.container.blob_client
        if blob_client is None:
            raise HTTPException(status_code=503, detail="Blob storage is unavailable")
        container = request.app.state.container.settings.blob.training_container
        try:
            for index, key in pairs:
                size = await asyncio.to_thread(blob_client.get_size, container, key)
                if size is None or size > MAX_PREDICTION_BYTES:
                    continue
                url = await asyncio.to_thread(blob_client.generate_download_sas, container, key)
                items.append(PredictionImage(index=index, url=url))
        except BlobStorageError as exc:
            raise HTTPException(status_code=503, detail="Blob storage is unavailable") from exc
    response.headers["Cache-Control"] = "no-store"
    return PredictionImages(items=items)


@router.get("/api/v1/catalog/training-models", response_model=list[CatalogModel],
            response_model_exclude_unset=True, operation_id="catalog_trainingModels", summary="Base models available for training")
async def training_models(user: User = Depends(get_current_user)):
    items = []
    for m in load_catalog().training_models:
        licence = effective_licence(m.id)
        items.append({
            "id": m.id, "name": m.name, "family": m.family, "tier": effective_tier(m.id),
            "licence": licence_json(licence) if licence is not None else None,
        })
        if m.hint:
            items[-1]["hint"] = m.hint
    return items


@router.get("/api/v1/catalog/training-contract", response_model=dict[str, Any],
            operation_id="catalog_trainingContract",
            summary="The training settings, presets, metrics, charts and result documents")
async def training_contract(user: User = Depends(get_current_user)):
    return load_training_contract().as_json()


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


@router.post("/api/v1/training-runs/{run_id}/exports", status_code=202, response_model=ModelExport,
             dependencies=[Depends(require_run_access)],
             operation_id="trainingRuns_startExport", summary="Export a completed run's model to another format",
             responses={200: {"description": "A completed export of these weights already exists; nothing was queued."}})
async def start_model_export(
    run_id: str,
    body: StartModelExport,
    request: Request,
    response: Response,
    user: User = Depends(get_current_user),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
):
    """Queues an export where the run was trained (the cloud, or one of your Windows machines). With an
    ``Idempotency-Key`` a retry returns the export it started. 409: the family cannot be exported, the weights changed,
    an export is already running, or no machine can take it; 429: a run or daily limit; 503: try again."""
    service = get_model_export_service(request)
    key = validate_key(idempotency_key)
    blob = request.app.state.container.blob_client
    store = IdempotencyStore(blob, get_tunables().job_requests_container) if (key and blob) else None
    fp = fingerprint({"runId": run_id, **body.model_dump()})
    outcome: dict[str, bool] = {}

    async def start() -> str:
        view, created = await service.start(run_id, user, body.format)
        outcome["created"] = created
        return str(view["exportId"])

    try:
        if store is None:
            export_id = await start()
        else:
            assert key is not None
            async with store.lock(user.user_id, key):
                export_id = await store.lookup(user.user_id, key, fp) or await start()
                await store.remember(user.user_id, key, fp, export_id)
        _, view = await service.get(run_id, export_id, str(user.user_id))
    except PackageStorageError as exc:
        raise HTTPException(status_code=503, detail="Training runs are unavailable") from exc
    except ExportNotFound as exc:
        raise HTTPException(status_code=404, detail="Export not found.") from exc
    # 200 when nothing new was queued: an existing completed export, or a retry that finds its export already done.
    response.status_code = 202 if outcome.get("created", view["state"] != "COMPLETED") else 200
    response.headers["Location"] = f"/api/v1/training-runs/{run_id}/exports"
    response.headers["Cache-Control"] = "no-store"
    return view


@router.get("/api/v1/training-runs/{run_id}/exports", response_model=ModelExports,
            dependencies=[Depends(require_run_access)],
            operation_id="trainingRuns_exports", summary="The exports of a completed run and the formats it can be exported to")
async def list_model_exports(
    run_id: str,
    request: Request,
    response: Response,
    user: User = Depends(get_current_user),
):
    """The latest export of each format, and the formats the run's family offers (an empty list: it cannot be exported yet).
    The file size and SHA-256 are the API's own, taken from the stored file. The answer is never cached."""
    try:
        listed = await get_model_export_service(request).list_exports(run_id, str(user.user_id))
    except PackageStorageError as exc:
        raise HTTPException(status_code=503, detail="Training runs are unavailable") from exc
    if listed is None:
        raise HTTPException(status_code=404, detail="This run has no trained model")
    response.headers["Cache-Control"] = "no-store"
    return listed


@router.get("/api/v1/training-runs/{run_id}/exports/{export_id}/download", status_code=302,
            dependencies=[Depends(require_run_access)],
            operation_id="trainingRuns_exportDownload", summary="Download a completed export",
            responses={302: {"description": "Redirect to a short-lived read-only link."}})
async def download_model_export(
    run_id: str,
    export_id: str,
    request: Request,
    redirect: bool = Query(default=True, description="false: answer with the link as JSON instead of redirecting"),
    user: User = Depends(get_current_user),
):
    """A short-lived link to the export's file, saved as an attachment. Only a completed export whose stored file
    matches the API's own checksum has one. A browser link cannot send the bearer token, so a page asks with
    ``redirect=false`` and opens the returned link itself."""
    try:
        link = await get_model_export_service(request).download_link(run_id, export_id, str(user.user_id))
    except PackageStorageError as exc:
        raise HTTPException(status_code=503, detail="Training runs are unavailable") from exc
    except ExportNotFound as exc:
        raise HTTPException(status_code=404, detail="Export not found.") from exc
    headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
    if not redirect:
        return JSONResponse({"url": link}, headers=headers)
    return RedirectResponse(link, status_code=302, headers=headers)


# -- trying a model (#267) ---------------------------------------------------------------------------------------------


class StartPrediction(StrictRequest):
    """The one thing the caller chooses: which of their jobs' videos to run the model on. Everything else comes from the server."""

    job_id: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$",
                        description="A job of yours that has a video")


class Prediction(CamelModel):
    """One try-out of a model. Everything here is mapped by the API, never copied from a worker's text; it never carries the result."""

    prediction_id: str
    model_run_id: str
    model_name: str | None = Field(default=None, description="The model's name now (renames show here); null once its run is deleted")
    model_run_number: int | None = Field(default=None, description="The owner's number of the model's training run; null once the run is deleted")
    state: str = Field(description="QUEUED, RUNNING, COMPLETED, FAILED or CANCELLED")
    percent: float
    stage: str | None = Field(default=None, description="preparing, downloading, cutting, predicting or uploading")
    source: str = Field(description="image or video")
    task: str = Field(description="detect or segment")
    created_at: str
    finished_at: str | None = None
    error: str | None = Field(default=None, description="One of a fixed set of reasons, for a failed or stopped run")
    source_job_id: str | None = Field(default=None, description="The job whose video the model was run on (video runs)")
    source_name: str | None = Field(default=None, description="That job's name, when it can still be read")


class PredictionList(CamelModel):
    runnable: bool = Field(description="Whether the model can be tried now")
    reason: Literal["licence", "family", "weights", "not-yet", "no-machine"] | None = None
    message: str | None = Field(default=None, description="The reason in words, for the page to show under the button")
    items: list[Prediction] = Field(description="The model's results, newest first (at most 50)")


class PredictionPicture(CamelModel):
    url: str = Field(description="A five-minute link to the picture the model was run on, re-encoded by the worker")


_PREDICTION_DOCUMENT: dict[int | str, dict[str, Any]] = {
    200: {"description": "The result document (type prediction, version 1): every predicted frame with its detections. "
                         "Sent with Content-Encoding: gzip when the request accepts it.",
          "content": {"application/json": {"schema": {"type": "object"}}}},
}


_PREDICTION_DOWNLOAD: dict[int | str, dict[str, Any]] = {
    200: {"description": "A COCO JSON file or a YOLO labels zip.",
          "content": {"application/json": {"schema": {"type": "object"}},
                      "application/zip": {"schema": {"type": "string", "format": "binary"}}}},
}


async def _read_image(request: Request) -> bytes:
    """The request's body, read only now (after ownership, the model, the rate and the busy checks) and never above the limit.

    A declared length over the limit is refused before a byte is read; a body with no length is counted as it arrives and stopped the
    moment it passes the limit. The caller decides the type from the first bytes; nothing here decodes the picture.
    """
    limit = model_predictions.MAX_IMAGE_BYTES
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > limit:
        raise HTTPException(status_code=413, detail=IMAGE_TOO_BIG)
    chunks: list[bytes] = []
    total = 0
    try:
        async for chunk in request.stream():
            total += len(chunk)
            if total > limit:
                raise HTTPException(status_code=413, detail=IMAGE_TOO_BIG)
            chunks.append(chunk)
    except ClientDisconnect:
        raise HTTPException(status_code=400, detail="The upload was interrupted.") from None
    return b"".join(chunks)


async def _start_prediction(
    request: Request, response: Response, run_id: str, job_id: str, user: User, idempotency_key: str | None, fingerprint_body: dict[str, Any],
    begin,
):
    """The shared start: an ``Idempotency-Key`` makes a retry answer with the prediction it started. ``begin`` returns the new id."""
    service = get_prediction_service(request)
    key = validate_key(idempotency_key)
    blob = request.app.state.container.blob_client
    store = IdempotencyStore(blob, get_tunables().job_requests_container) if (key and blob) else None
    fp = fingerprint({"runId": run_id, **fingerprint_body})
    try:
        if store is None:
            prediction_id = await begin()
        else:
            assert key is not None
            async with store.lock(user.user_id, key):
                prediction_id = await store.lookup(user.user_id, key, fp) or await begin()
                await store.remember(user.user_id, key, fp, prediction_id)
        view = await service.get(run_id, job_id, prediction_id)
    except PackageStorageError as exc:
        raise HTTPException(status_code=503, detail="Training runs are unavailable") from exc
    except PredictionNotFound as exc:
        raise HTTPException(status_code=404, detail="Prediction not found.") from exc
    response.headers["Location"] = f"/api/v1/training-runs/{run_id}/predictions/{prediction_id}"
    response.headers["Cache-Control"] = "no-store"
    return view


@router.get("/api/v1/training-runs/{run_id}/predictions", response_model=PredictionList,
            operation_id="trainingRuns_listPredictions", summary="Whether a model can be tried, and its earlier results")
async def list_predictions(
    run_id: str, request: Request, response: Response,
    job_id: str = Depends(require_run_access), user: User = Depends(get_current_user),
):
    """``runnable`` says whether the model can be run now; when not, ``reason`` is one of licence, family, weights, not-yet and no-machine
    and ``message`` says it in words. ``items`` are the model's results, newest first, without their documents."""
    try:
        listed = await get_prediction_service(request).listing(run_id, job_id, user)
    except PackageStorageError as exc:
        raise HTTPException(status_code=503, detail="Training runs are unavailable") from exc
    response.headers["Cache-Control"] = "no-store"
    return listed


@router.post("/api/v1/training-runs/{run_id}/predictions", status_code=202, response_model=Prediction,
             operation_id="trainingRuns_startPrediction", summary="Run a model on the video of one of your jobs",
             responses={404: {"description": "The model or the job is not yours."},
                        409: {"description": "The model cannot be tried (the reason is in the message), a run is already active, or the job has no video."},
                        429: {"description": "Too many starts in a minute."}})
async def start_prediction(
    run_id: str, body: StartPrediction, request: Request, response: Response,
    job_id: str = Depends(require_run_access), user: User = Depends(get_current_user),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
):
    """Queues the model on the machine it was trained on, to run on the job's video. With an ``Idempotency-Key`` a retry returns the
    prediction it started."""
    source_job = await ensure_job_owner(user, body.job_id, request)  # the second resource: the video's job
    service = get_prediction_service(request)

    async def begin() -> str:
        view, _ = await service.start(run_id, job_id, user, source="video", source_job=source_job)
        return str(view["predictionId"])

    return await _start_prediction(request, response, run_id, job_id, user, idempotency_key, {"jobId": source_job.job_id}, begin)


@router.post("/api/v1/training-runs/{run_id}/predictions/image", status_code=202, response_model=Prediction,
             operation_id="trainingRuns_startImagePrediction", summary="Run a model on an image",
             openapi_extra={"requestBody": {"required": True, "content": {
                 "image/jpeg": {"schema": {"type": "string", "format": "binary"}},
                 "image/png": {"schema": {"type": "string", "format": "binary"}},
             }}},
             responses={404: {"description": "The model is not yours."}, 408: {"description": "The picture did not arrive within 30 seconds."}, 413: {"description": "The picture is over 10 MB."},
                        415: {"description": "The bytes are not a JPEG or a PNG."},
                        409: {"description": "The model cannot be tried, or a run is already active."},
                        429: {"description": "Too many starts in a minute."}})
async def start_image_prediction(
    run_id: str, request: Request, response: Response,
    job_id: str = Depends(require_run_access), user: User = Depends(get_current_user),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
):
    """Queues the model on the machine it was trained on, to run on the picture sent as the request body (a JPEG or a PNG, at most 10 MB).

    The type is decided by the first bytes, whatever ``Content-Type`` says; the picture is never decoded here and is deleted when the run
    ends. The route has no file name. The checks that need no body come first, so a refused start reads no upload."""
    service = get_prediction_service(request)

    async def begin() -> str:
        await service.precheck(run_id, user)
        async with service.reading_image(int(user.user_id)):
            try:
                async with asyncio.timeout(prediction_service.IMAGE_READ_SECONDS):
                    data = await _read_image(request)
            except TimeoutError:
                raise HTTPException(status_code=408, detail="The picture took too long to arrive.") from None
        if model_predictions.picture_kind(data) is None:
            raise HTTPException(status_code=415, detail=NOT_AN_IMAGE)
        view, _ = await service.start(run_id, job_id, user, source="image", image=data)
        return str(view["predictionId"])

    return await _start_prediction(request, response, run_id, job_id, user, idempotency_key, {"source": "image"}, begin)


@router.get("/api/v1/training-runs/{run_id}/predictions/{prediction_id}", response_model=Prediction,
            operation_id="trainingRuns_prediction", summary="One try-out of a model: its state (the poll)")
async def get_prediction(
    run_id: str, prediction_id: str, request: Request, response: Response,
    job_id: str = Depends(require_run_access), user: User = Depends(get_current_user),
):
    """State, percent, stage, source and the reason of a failed run. It never reads the result, so it is cheap to poll."""
    try:
        view = await get_prediction_service(request).get(run_id, job_id, prediction_id)
    except PredictionNotFound as exc:
        raise HTTPException(status_code=404, detail="Prediction not found.") from exc
    response.headers["Cache-Control"] = "no-store"
    return view


@router.get("/api/v1/training-runs/{run_id}/predictions/{prediction_id}/document", responses=_PREDICTION_DOCUMENT,
            operation_id="trainingRuns_predictionDocument", summary="The result of a completed try-out")
async def prediction_document(
    run_id: str, prediction_id: str, request: Request,
    job_id: str = Depends(require_run_access), user: User = Depends(get_current_user),
):
    """The parsed result: every predicted frame with boxes (and outlines for a segmentation model) in 0..1 of the frame. 409 until the
    run is completed. Shares one per-user window with the picture and the downloads (30 a minute, then 429). Sent gzipped when the
    request's ``Accept-Encoding`` lists gzip."""
    compress = "gzip" in request.headers.get("accept-encoding", "")
    try:
        raw = await get_prediction_service(request).document_bytes(run_id, job_id, prediction_id, int(user.user_id), compress=compress)
    except PredictionNotFound as exc:
        raise HTTPException(status_code=404, detail="Prediction not found.") from exc
    headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Vary": "Accept-Encoding"}
    if compress:
        headers["Content-Encoding"] = "gzip"
    return Response(content=raw, media_type="application/json", headers=headers)


@router.get("/api/v1/training-runs/{run_id}/predictions/{prediction_id}/picture", response_model=PredictionPicture,
            operation_id="trainingRuns_predictionPicture", summary="A short-lived link to the picture of an image run")
async def prediction_picture(
    run_id: str, prediction_id: str, request: Request, response: Response,
    job_id: str = Depends(require_run_access), user: User = Depends(get_current_user),
):
    """Only a completed image run has a picture; anything else is a 404. The link lasts five minutes and the picture is the clean
    JPEG the worker wrote, at most 2 MiB."""
    try:
        url = await get_prediction_service(request).picture_link(run_id, job_id, prediction_id, int(user.user_id))
    except PredictionNotFound as exc:
        raise HTTPException(status_code=404, detail="Prediction not found.") from exc
    response.headers["Cache-Control"] = "no-store"
    return {"url": url}


@router.get("/api/v1/training-runs/{run_id}/predictions/{prediction_id}/download",
            responses=_PREDICTION_DOWNLOAD,
            operation_id="trainingRuns_predictionDownload", summary="The detections at or above a confidence, as COCO JSON or YOLO labels")
async def prediction_download(
    run_id: str, prediction_id: str, request: Request,
    format: Literal["coco", "yolo"] = Query(description="coco: one JSON file; yolo: a zip of label files"),  # noqa: A002
    confidence: float = Query(default=0.25, ge=0.05, le=1.0, description="Only detections at or above this confidence"),
    job_id: str = Depends(require_run_access), user: User = Depends(get_current_user),
):
    """A file built from the stored result with the same threshold the page draws, so it holds exactly what is on screen."""
    assert format in DOWNLOAD_FORMATS
    try:
        data, name, media_type = await get_prediction_service(request).download(
            run_id, job_id, prediction_id, int(user.user_id), format, confidence,
        )
    except PredictionNotFound as exc:
        raise HTTPException(status_code=404, detail="Prediction not found.") from exc
    return Response(content=data, media_type=media_type, headers={
        "Content-Disposition": f'attachment; filename="{name}"', "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
    })


@router.delete("/api/v1/training-runs/{run_id}/predictions/{prediction_id}", status_code=204,
               operation_id="trainingRuns_deletePrediction", summary="Stop a try-out if it is running, and remove it and its result")
async def delete_prediction(
    run_id: str, prediction_id: str, request: Request,
    job_id: str = Depends(require_run_access), user: User = Depends(get_current_user),
) -> Response:
    """Stops the run when it is active, then removes the record, the picture, the results and the video marker."""
    try:
        await get_prediction_service(request).delete(run_id, job_id, prediction_id, int(user.user_id))
    except PredictionNotFound as exc:
        raise HTTPException(status_code=404, detail="Prediction not found.") from exc
    return Response(status_code=204)
