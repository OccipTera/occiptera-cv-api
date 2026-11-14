"""Dataset browsing routes (thin): validate -> service -> response.

The dataset artifacts (masks, previews, YOLO labels, objects.json,
annotations.xml, review exclusions) are worker-written files on the uploads
volume — they stay on disk (plan §1.4). ``DatasetService`` isolates the
dataset-dir resolution and file preview.

Path safety: every filesystem access is rooted at the dataset dir and
validated with ``resolve()`` + ``is_relative_to`` (the same guard ``main.py``
uses for ``/uploads``).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field

from foundry_api.auth.access import require_job_access
from foundry_api.auth.ownership import ensure_job_owner, job_ids_for_user
from foundry_api.blob.client import BlobStorageError
from foundry_api.dependencies import get_current_user, get_dataset_service, get_job_service
from foundry_api.models import User

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/datasets")
async def list_datasets(
    job_id: str | None = Query(default=None, alias="jobId"),
    request: Request = None,
    user: User = Depends(get_current_user),
) -> list[dict[str, Any]]:
    """List the caller's datasets: their completed jobs plus any on-disk job
    folders."""
    dataset_service = get_dataset_service(request)
    if job_id is not None:
        # A missing job stays 200 + [] (the pre-scoping contract) WITHOUT
        # touching storage; a job that exists but belongs to another user is
        # 404 (ownership gate).
        job_service = get_job_service(request)
        job = await job_service.get_job(job_id)
        if job is None:
            return []
        await ensure_job_owner(user, job_id, request)
    try:
        datasets = await dataset_service.list_datasets(job_id)
    except BlobStorageError as exc:
        raise HTTPException(status_code=503, detail="Dataset storage is unavailable") from exc
    if job_id is None:
        owned_jobs = await job_ids_for_user(user, request)
        datasets = [d for d in datasets if d.get("id") in owned_jobs]
    return datasets


@router.get("/datasets/{job_id}/tree")
async def dataset_tree(
    job_id: str,
    request: Request,
    user: User = Depends(get_current_user),
) -> list[dict[str, Any]]:
    """Return the nested file tree for a job's dataset (owner only)."""
    await ensure_job_owner(user, job_id, request)
    dataset_service = get_dataset_service(request)
    try:
        tree = await asyncio.to_thread(dataset_service.build_tree, job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except BlobStorageError as exc:
        raise HTTPException(status_code=503, detail="Dataset storage is unavailable") from exc
    if not tree:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return tree


@router.get("/datasets/{job_id}/file")
async def dataset_file(
    job_id: str,
    path: str = Query(...),
    request: Request = None,
    user: User = Depends(get_current_user),
) -> Response:
    """Serve a single dataset file for in-UI preview (images or text only;
    owner only)."""
    await ensure_job_owner(user, job_id, request)
    dataset_service = get_dataset_service(request)
    try:
        resolved = await asyncio.to_thread(dataset_service.read_file, job_id, path)
    except ValueError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except BlobStorageError as exc:
        raise HTTPException(status_code=503, detail="Dataset storage is unavailable") from exc
    if resolved is None:
        raise HTTPException(status_code=404, detail="File not found")
    content, media_type, filename = resolved
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'inline; filename="{filename}"'},
    )


class DatasetLinksRequest(BaseModel):
    paths: list[str] = Field(min_length=1, max_length=200)


@router.post("/api/v1/jobs/{job_id}/dataset-links", tags=["Datasets"], operation_id="datasetLinks_create",
             dependencies=[Depends(require_job_access)],
             summary="Signed links for dataset files")
async def dataset_links(
    job_id: str,
    body: DatasetLinksRequest,
    request: Request,
    user: User = Depends(get_current_user),
) -> dict[str, dict[str, str | None]]:
    """Short-lived read links for dataset files (previews, masks, labels...), so
    images load straight from storage without a bearer header. A path that is not
    a previewable dataset file gets ``null``."""
    dataset_service = get_dataset_service(request)

    def sign() -> dict[str, str | None]:
        return {path: dataset_service.link_for(job_id, path) for path in body.paths}

    try:
        return {"links": await asyncio.to_thread(sign)}
    except BlobStorageError as exc:
        raise HTTPException(status_code=503, detail="Dataset storage is unavailable") from exc
