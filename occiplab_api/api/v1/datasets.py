"""``/api/v1/jobs/{jobId}/dataset`` — browse what tracking produced, and the job's video.

Replaces ``/datasets``, ``/datasets/{id}/tree``, ``/datasets/{id}/file`` and
``DELETE /frames/{id}``. A job has one dataset, so it is addressed by the job. The
tree is listed one folder at a time (paged) instead of all at once, and a file is
sent only if it is small enough to preview.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import PurePosixPath
from typing import Annotated, Any
from urllib.parse import quote

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response

from cvf_core.blob import keys as blob_keys
from cvf_core.blob.client import BlobStorageError
from cvf_core.domain.models import TrackingJob, User
from occiplab_api.api.pagination import decode_cursor, encode_cursor
from occiplab_api.api.schemas import CamelModel
from occiplab_api.auth.access import require_job_access
from occiplab_api.dependencies import get_current_user, get_dataset_service, get_video_service
from occiplab_api.errors import STORAGE_UNAVAILABLE
from occiplab_api.services.tracking_service import ACTIVE_JOB_STATUSES

logger = logging.getLogger(__name__)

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


def _etag_matches(header: str, etag: str) -> bool:
    """True when the client's ``If-None-Match`` list contains the ETag (or ``*``).

    A weak ``W/`` prefix and quotes are ignored, as RFC 9110 allows.
    """
    wanted = {part.strip().removeprefix("W/").strip('"') for part in header.split(",")}
    return "*" in wanted or etag in wanted


def _cache_control(etag: str | None, v: str | None) -> str:
    """``immutable`` for a year when the picture URL's ``v`` is the file's current ETag, else revalidate after 60 s."""
    if v is not None and v == etag:
        return "private, max-age=31536000, immutable"
    return "private, max-age=60"


@router.get("/dataset/files/content", operation_id="dataset_getFile",
            summary="Read one small dataset file (image, text, JSON or XML)",
            responses={304: {"description": "The file has not changed since the ETag the client sent."},
                       413: {"description": "The file is too large to preview."},
                       415: {"description": "That kind of file cannot be previewed."}})
async def get_file(
    job_id: str,
    request: Request,
    path: Annotated[str, Query(min_length=1, max_length=300)],
    v: str | None = None,
    if_none_match: Annotated[str | None, Header(alias="If-None-Match")] = None,
    user: User = Depends(get_current_user),
) -> Response:
    """The file's bytes with its real content type and a safe download name. Large
    files and unsupported types are refused. Pictures shown on a page are read from here too, with the user's sign-in.

    Caching: a 200 carries the file's ``ETag``; a request that presents it back as
    ``If-None-Match`` gets ``304`` without reading the file again. The ``v`` query
    parameter (the ETag the picture URL carries) marks the response ``immutable``
    for a year; without it, or with a stale one, the browser revalidates after 60 s.
    """
    service = get_dataset_service(request)
    if if_none_match is not None:
        try:
            etag = await asyncio.to_thread(service.file_etag, job_id, path)
        except ValueError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
        except BlobStorageError as exc:
            raise HTTPException(status_code=503, detail=STORAGE_UNAVAILABLE) from exc
        if etag is None:
            raise HTTPException(status_code=404, detail="File not found.")
        if _etag_matches(if_none_match, etag):
            return Response(
                status_code=304,
                headers={"ETag": f'"{etag}"', "Cache-Control": _cache_control(etag, v)},
            )
    try:
        resolved = await asyncio.to_thread(service.read_file, job_id, path)
    except ValueError as exc:
        status = 413 if "size limit" in str(exc) else 415
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    except BlobStorageError as exc:
        raise HTTPException(status_code=503, detail=STORAGE_UNAVAILABLE) from exc
    if resolved is None:
        raise HTTPException(status_code=404, detail="File not found.")
    content, media_type, filename, etag = resolved
    headers = {
        "Content-Disposition": f"inline; filename*=UTF-8''{quote(filename)}",
        "X-Content-Type-Options": "nosniff",
        "Cache-Control": _cache_control(etag, v),
    }
    if etag is not None:
        headers["ETag"] = f'"{etag}"'
    return Response(content=content, media_type=media_type, headers=headers)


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
    # Results of trying a model on this video are made from it: they are stopped and removed first, found by their markers.
    from occiplab_api.services.prediction_service import service_for as prediction_service_for

    try:
        leftover = await prediction_service_for(container).remove_for_source(job_id)
    except Exception:  # noqa: BLE001
        logger.warning("Failed to remove the predictions on the video of job %s", job_id, exc_info=True)
        leftover = [job_id]
    if leftover:
        raise HTTPException(status_code=503, detail="The results of trying a model on this video could not be removed. Try again.")
    try:
        await get_video_service(request).delete_video(job.video_file)
        # The record may be gone already; remove the files by their known names too.
        for key in (blob_keys.video_key(job_id, job.video_file), blob_keys.thumbnail_key(job_id, job.video_file),
                    blob_keys.playback_copy_key(job_id, job.video_file)):
            await asyncio.to_thread(container.blob_client.delete, bucket, key)
    except BlobStorageError as exc:
        raise HTTPException(status_code=503, detail=STORAGE_UNAVAILABLE) from exc
    await request.app.state.container.services["job"].upsert_job(job_id, video_file="")
    # A start that pinned the video just before it was cleared wrote its marker after the first sweep: look again now the job has none.
    try:
        again = await prediction_service_for(container).remove_for_source(job_id)
    except Exception:  # noqa: BLE001
        again = [job_id]
    if again:
        logger.warning("Predictions on the deleted video of job %s could not be removed", job_id)
    return Response(status_code=204)
