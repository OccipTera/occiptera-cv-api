"""``/api/v1/jobs/{jobId}/dataset`` — browse what tracking produced, and the job's video.

Replaces ``/datasets``, ``/datasets/{id}/tree``, ``/datasets/{id}/file`` and
``DELETE /frames/{id}``. A job has one dataset, so it is addressed by the job. The
tree is listed one folder at a time (paged) instead of all at once, and a file is
sent only if it is small enough to preview.
"""

from __future__ import annotations

import asyncio
from pathlib import PurePosixPath
from typing import Annotated, Any
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

from foundry_api.api.pagination import decode_cursor, encode_cursor
from foundry_api.api.schemas import CamelModel
from foundry_api.auth.access import require_job_access
from foundry_api.auth.ownership import job_ids_for_user
from foundry_api.blob import keys as blob_keys
from foundry_api.blob.client import BlobStorageError
from foundry_api.dependencies import get_current_user, get_dataset_service, get_video_service
from foundry_api.errors import STORAGE_UNAVAILABLE
from foundry_api.models import TrackingJob, User
from foundry_api.services.tracking_service import ACTIVE_JOB_STATUSES

router = APIRouter(prefix="/api/v1/jobs/{job_id}", tags=["Dataset"], dependencies=[Depends(require_job_access)])

MAX_PAGE = 500


class DatasetSummary(CamelModel):
    job_id: str
    file_count: int
    total_bytes: int
    entries: list[str]


class DatasetEntry(CamelModel):
    name: str
    path: str
    kind: str          # "file" or "directory"
    size_bytes: int
    child_count: int | None = None


class DatasetFilePage(CamelModel):
    path: str
    items: list[DatasetEntry]
    total: int
    next_cursor: str | None = None


async def _tree(request: Request, job_id: str) -> list[dict[str, Any]]:
    try:
        tree = await asyncio.to_thread(get_dataset_service(request).build_tree, job_id)
    except BlobStorageError as exc:
        raise HTTPException(status_code=503, detail=STORAGE_UNAVAILABLE) from exc
    if not tree:
        raise HTTPException(status_code=404, detail="This job has no dataset yet.")
    return tree


def _count_files(nodes: list[dict[str, Any]]) -> int:
    return sum(len(n["children"]) if n["type"] == "dir" else 1 for n in nodes)


@router.get("/dataset", response_model=DatasetSummary, operation_id="dataset_get",
            summary="What the job's dataset contains")
async def get_dataset(job_id: str, request: Request, user: User = Depends(get_current_user)) -> DatasetSummary:
    tree = await _tree(request, job_id)
    return DatasetSummary(
        job_id=job_id, file_count=_count_files(tree), total_bytes=sum(int(n["size"]) for n in tree),
        entries=[n["name"] for n in tree],
    )


@router.get("/dataset/files", response_model=DatasetFilePage, operation_id="dataset_listFiles",
            summary="List one folder of the dataset")
async def list_files(
    job_id: str,
    request: Request,
    path: Annotated[str, Query(max_length=300, description="A folder such as 'masks'; empty for the top level")] = "",
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = 100,
    cursor: str | None = None,
    user: User = Depends(get_current_user),
) -> DatasetFilePage:
    tree = await _tree(request, job_id)
    clean = PurePosixPath(path.replace("\\", "/")).as_posix().strip("/") if path.strip("/ ") else ""
    if ".." in clean.split("/"):
        raise HTTPException(status_code=400, detail="Invalid path.")
    if clean == "":
        entries = [
            DatasetEntry(
                name=n["name"], path=n["path"], kind="directory" if n["type"] == "dir" else "file",
                size_bytes=int(n["size"]), child_count=len(n["children"]) if n["type"] == "dir" else None,
            )
            for n in tree
        ]
    else:
        folder = next((n for n in tree if n["type"] == "dir" and n["path"] == clean), None)
        if folder is None:
            raise HTTPException(status_code=404, detail="Folder not found.")
        entries = [
            DatasetEntry(name=c["name"], path=c["path"], kind="file", size_bytes=int(c["size"]))
            for c in folder["children"]
        ]
    page = decode_cursor(cursor)
    start = (page - 1) * limit
    return DatasetFilePage(
        path=clean, items=entries[start:start + limit], total=len(entries),
        next_cursor=encode_cursor(page + 1) if start + limit < len(entries) else None,
    )


@router.get("/dataset/files/content", operation_id="dataset_getFile",
            summary="Read one small dataset file (image, text, JSON or XML)",
            responses={413: {"description": "The file is too large to preview."},
                       415: {"description": "That kind of file cannot be previewed."}})
async def get_file(
    job_id: str,
    request: Request,
    path: Annotated[str, Query(min_length=1, max_length=300)],
    user: User = Depends(get_current_user),
) -> Response:
    """The file's bytes with its real content type and a safe download name. Large
    files and unsupported types are refused; use a signed link
    (``POST .../dataset-links``) for images shown on a page."""
    try:
        resolved = await asyncio.to_thread(get_dataset_service(request).read_file, job_id, path)
    except ValueError as exc:
        status = 413 if "size limit" in str(exc) else 415
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    except BlobStorageError as exc:
        raise HTTPException(status_code=503, detail=STORAGE_UNAVAILABLE) from exc
    if resolved is None:
        raise HTTPException(status_code=404, detail="File not found.")
    content, media_type, filename = resolved
    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Content-Disposition": f"inline; filename*=UTF-8''{quote(filename)}",
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "private, max-age=60",
        },
    )


class DatasetLinksRequest(BaseModel):
    paths: list[str] = Field(min_length=1, max_length=200)


@router.post("/dataset-links", tags=["Datasets"], operation_id="datasetLinks_create",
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


@router.delete("/video", status_code=204, operation_id="video_delete", summary="Remove the job's video",
               responses={409: {"description": "The job is running."}})
async def delete_video(
    job_id: str,
    request: Request,
    job: TrackingJob = Depends(require_job_access),
    user: User = Depends(get_current_user),
) -> Response:
    """Deletes the stored video, its thumbnail and its record, and clears it from the
    job. Refused while the job is queued or running."""
    if not job.draft and job.status in ACTIVE_JOB_STATUSES:
        raise HTTPException(status_code=409, detail="The job is running. Stop it first.")
    if not job.video_file:
        raise HTTPException(status_code=404, detail="The job has no video.")
    container = request.app.state.container
    bucket = container.settings.blob.video_container
    try:
        await get_video_service(request).delete_video(job.video_file)
        # The record may be gone already; remove the files by their known names too.
        for key in (blob_keys.video_key(job_id, job.video_file), blob_keys.thumbnail_key(job_id, job.video_file)):
            await asyncio.to_thread(container.blob_client.delete, bucket, key)
    except BlobStorageError as exc:
        raise HTTPException(status_code=503, detail=STORAGE_UNAVAILABLE) from exc
    await request.app.state.container.services["job"].upsert_job(job_id, video_file="")
    return Response(status_code=204)


# -- all of your datasets ---------------------------------------------------------------

collection = APIRouter(prefix="/api/v1/datasets", tags=["Dataset"])


@collection.get("", operation_id="datasets_list", summary="Your datasets (jobs that have tracking output)")
async def list_datasets(request: Request, user: User = Depends(get_current_user)) -> list[dict[str, Any]]:
    """One entry per dataset you own, newest first, for choosing a dataset to train on."""
    try:
        datasets = await get_dataset_service(request).list_datasets(None)
    except BlobStorageError as exc:
        raise HTTPException(status_code=503, detail=STORAGE_UNAVAILABLE) from exc
    owned = await job_ids_for_user(user, request)
    return [d for d in datasets if d.get("id") in owned]
