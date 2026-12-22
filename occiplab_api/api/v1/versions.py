"""``/api/v1/jobs/{jobId}/versions`` and ``/publish-check``: publish the draft as a frozen version, and manage versions.

A version is a frozen snapshot of the job's draft dataset (design contract section 5). ``POST`` checks the publish rules,
records the version as ``publishing`` and builds it in the background (``202``); poll ``GET`` until it is ``ready`` or
``failed``. Training and export read versions, never the draft.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from pydantic import Field, StringConstraints

from cvf_core.domain.models import User
from cvf_core.settings.tunables import get_tunables
from occiplab_api.api.schemas import CamelModel, StrictRequest
from occiplab_api.auth.access import require_job_access
from occiplab_api.dependencies import get_current_user, get_version_service
from occiplab_api.idempotency import IdempotencyStore, fingerprint, validate_key
from occiplab_api.readiness import with_readiness
from occiplab_api.services.version_service import BadPublishTarget, PublishBlocked, VersionInUse

router = APIRouter(prefix="/api/v1/jobs/{job_id}", tags=["Dataset versions"], dependencies=[Depends(require_job_access)])


class SplitIn(StrictRequest):
    val: float = Field(default=0.2, gt=0.0, lt=0.5)
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)


class PublishTarget(StrictRequest):
    """Where to publish: the job's own dataset (``dataset``) or a new one (``newDataset``, the name). Neither: the job's dataset,
    or a new one named after the video on the first publish."""

    dataset: str | None = Field(default=None, max_length=64)
    new_dataset: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)] | None = None


class PublishVersion(StrictRequest):
    target: PublishTarget = Field(default_factory=PublishTarget)
    name: str | None = Field(default=None, max_length=80)
    notes: str = Field(default="", max_length=2000)
    split: SplitIn = Field(default_factory=SplitIn)


class BlockerView(CamelModel):
    code: str
    message: str
    step: str


class PublishCheck(CamelModel):
    ready: bool
    blockers: list[BlockerView]


class ReadinessWarningView(CamelModel):
    code: str
    severity: Literal["info", "warn"]
    reason: str
    next_step: str
    class_ids: list[str] = []


class DatasetVersion(CamelModel):
    version_id: str
    job_id: str
    # The dataset this version belongs to; empty only for a version made before datasets existed and not migrated yet.
    dataset_id: str = ""
    dataset_name: str | None = None
    number: int
    name: str
    notes: str = ""
    created_at: str
    source: str = "draft"
    state: str
    error: str | None = None
    frame_count: int = 0
    class_counts: dict[str, int] = Field(default_factory=dict)
    split: dict[str, Any] = Field(default_factory=dict)
    # The total size of the version's files; null until it is measured.
    size_bytes: int | None = None
    # Only on a ready version read through the version routes: the class names from its manifest (null when unknown) and the
    # advisory readiness warnings (empty when nothing fires). Both are null on a version that is not ready.
    class_names: dict[str, str] | None = None
    # The job's colour for each class id, read live (empty when the job or a class is gone). Only on a ready version.
    class_colors: dict[str, str] | None = None
    readiness: list[ReadinessWarningView] | None = None


class VersionList(CamelModel):
    items: list[DatasetVersion]
    # True when the draft differs from the newest ready version (or nothing has been published yet).
    draft_changed_since: bool


def _view(version: dict[str, Any]) -> dict[str, Any]:
    return {**version, "error": version.get("error") or None}


async def _named(request: Request, version: dict[str, Any]) -> dict[str, Any]:
    """Add the dataset's name to a version view."""
    dataset = await request.app.state.container.services["datasets"].get(version.get("datasetId") or "")
    return {**version, "datasetName": dataset["name"] if dataset else None}


@router.get("/publish-check", response_model=PublishCheck, operation_id="versions_publishCheck",
            summary="What stops this job's dataset from being published")
async def publish_check(job_id: str, request: Request, user: User = Depends(get_current_user)):
    blockers = await get_version_service(request).blockers(job_id)
    return {"ready": not blockers, "blockers": [{"code": b.code, "message": b.message, "step": b.step} for b in blockers]}


@router.post("/versions", status_code=202, response_model=DatasetVersion, operation_id="versions_publish",
             summary="Publish the draft as a new version",
             responses={409: {"description": "Publishing is blocked; the message says what to fix."}})
async def publish_version(
    job_id: str, body: PublishVersion, request: Request, response: Response,
    user: User = Depends(get_current_user),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
):
    """Freezes the draft into the next version (``v1``, ``v2``, ...). With an ``Idempotency-Key`` a retry returns the
    version it already started."""
    service = get_version_service(request)
    key = validate_key(idempotency_key)
    blob = request.app.state.container.blob_client
    store = IdempotencyStore(blob, get_tunables().job_requests_container) if (key and blob) else None
    fp = fingerprint({"jobId": job_id, **body.model_dump()})
    target = {k: v for k, v in (("dataset", body.target.dataset), ("newDataset", body.target.new_dataset)) if v is not None}

    async def start() -> dict[str, Any]:
        try:
            return await service.publish(
                job_id, user.user_id, name=body.name, notes=body.notes, val_share=body.split.val, seed=body.split.seed,
                target=target,
            )
        except PublishBlocked as exc:
            raise HTTPException(status_code=409, detail="Publishing is blocked. " + " ".join(b.message for b in exc.blockers)) from exc
        except BadPublishTarget as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found.") from exc

    version: dict[str, Any] | None
    if store is None:
        version = await start()
    else:
        assert key is not None
        async with store.lock(user.user_id, key):
            known = await store.lookup(user.user_id, key, fp)
            version = (await service.get(job_id, known)) if known else None
            if version is None:
                version = await start()
                await store.remember(user.user_id, key, fp, version["versionId"])
    response.headers["Location"] = f"/api/v1/jobs/{job_id}/versions/{version['versionId']}"
    return await _named(request, (await with_readiness(service, [_view(version)]))[0])


@router.get("/versions", response_model=VersionList, operation_id="versions_list",
            summary="List a job's versions, newest first")
async def list_versions(job_id: str, request: Request, user: User = Depends(get_current_user)):
    service = get_version_service(request)
    versions = await with_readiness(service, [_view(v) for v in await service.list(job_id)])
    return {
        "items": [await _named(request, v) for v in versions],
        "draftChangedSince": await service.draft_changed_since(job_id),
    }


@router.get("/versions/{version_id}", response_model=DatasetVersion, operation_id="versions_get", summary="Get a version")
async def get_version(job_id: str, version_id: str, request: Request, user: User = Depends(get_current_user)):
    version = await get_version_service(request).get(job_id, version_id)
    if version is None:
        raise HTTPException(status_code=404, detail="Version not found.")
    return await _named(request, (await with_readiness(get_version_service(request), [_view(version)]))[0])


@router.delete("/versions/{version_id}", status_code=204, operation_id="versions_delete", summary="Delete a version",
               responses={409: {"description": "A model or run uses this version."}})
async def delete_version(job_id: str, version_id: str, request: Request, user: User = Depends(get_current_user)):
    """Removes the version and its files. Refused while a training run or another output uses it."""
    try:
        found = await get_version_service(request).delete(job_id, version_id)
    except VersionInUse as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not found:
        raise HTTPException(status_code=404, detail="Version not found.")
    return Response(status_code=204)
