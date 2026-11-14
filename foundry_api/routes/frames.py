"""Video upload / list routes (thin): validate -> service -> response.

Uploaded media metadata lives in the ``videos`` table (via ``VideoService``);
the video *bytes* live in the ``videos`` blob container. The primary upload
path is **presigned direct-to-blob** (the browser PUTs straight to blob, the
API never proxies the bytes):

    POST /frames/upload-session  -> { videoId, uploadUrl, contentType }
    (browser PUTs the file body to uploadUrl)
    POST /frames/upload/{id}/complete  -> FrameInfo (verified + metadata)

"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from foundry_api.config.tunables import get_tunables
from foundry_api.errors import STORAGE_UNAVAILABLE
from foundry_api.auth.ownership import ensure_job_owner, ensure_legacy_access, job_ids_for_user
from foundry_api.blob import keys
from foundry_api.media_links import media_links
from foundry_api.blob.client import BlobStorageError
from foundry_api.dependencies import get_current_user, get_video_service
from foundry_api.models import User

logger = logging.getLogger(__name__)
router = APIRouter()

# Allowed video container extensions (lowercase, with leading dot).
ALLOWED_VIDEO_EXTENSIONS = set(get_tunables().allowed_video_extensions)


def _validate_video_upload(filename: str, size_bytes: int, max_bytes: int) -> str:
    """Validate the uploaded video's extension and size. Returns the extension."""
    if size_bytes <= 0:
        raise HTTPException(status_code=400, detail="Video file must not be empty.")
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_VIDEO_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_VIDEO_EXTENSIONS))
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported video type '{suffix or '(none)'}'. Allowed types: {allowed}.",
        )
    if size_bytes > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Video is too large ({size_bytes} bytes). "
                f"Maximum allowed size is {max_bytes} bytes."
            ),
        )
    return suffix


class UploadSessionRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    sizeBytes: int = Field(gt=0)
    jobId: str = Field(min_length=1, max_length=128)


@router.get("/frames")
async def list_frames(
    request: Request,
    user: User = Depends(get_current_user),
):
    """Return the caller's uploaded videos. Job-less legacy videos predate
    ownership and are listed in ``disabled`` mode only (same rule as
    unowned jobs)."""
    video_service = get_video_service(request)
    videos = await video_service.list_videos()
    owned_jobs = await job_ids_for_user(user, request)
    legacy_visible = request.app.state.container.settings.auth.mode == "disabled"
    videos = [
        video
        for video in videos
        if (video.get("jobId") in owned_jobs)
        or (not video.get("jobId") and legacy_visible)
    ]
    container = request.app.state.container
    links: dict[str, str | None] = {v["fileName"]: None for v in videos}
    anchored = [(v["jobId"], v["fileName"]) for v in videos if v.get("jobId")]
    by_job = await media_links(container, anchored, "video")
    legacy = [v["fileName"] for v in videos if not v.get("jobId")]
    if legacy and container.blob_client is not None:
        bucket = container.settings.blob.video_container
        for name in legacy:
            links[name] = await asyncio.to_thread(
                container.blob_client.generate_download_sas, bucket, keys.legacy_video_key(name)
            )
    result = []
    for video in videos:
        job_id = video.get("jobId")
        # A short-lived signed link straight to storage (no proxy through the API).
        src = by_job.get(job_id) if job_id else links.get(video["fileName"])
        result.append(
            {
                "id": video["fileName"],
                "fileName": video["fileName"],
                "src": src,
                "width": video.get("width"),
                "height": video.get("height"),
                "fps": video.get("fps"),
                "frame_count": video.get("frameCount"),
            }
        )
    return result


@router.get("/frames/health")
async def health_check(request: Request):
    """Health check endpoint (reports table + blob store state)."""
    container = request.app.state.container
    blob_healthy = True
    if container.blob_client is not None:
        try:
            blob_healthy = await asyncio.to_thread(container.blob_client.health_check)
        except BlobStorageError:
            blob_healthy = False
    return {
        "status": "healthy",
        "tableStore": getattr(request.app.state, "table_store_healthy", True),
        "blobStore": blob_healthy,
    }


@router.get("/frames/metadata/{job_id}/{video_file}")
async def get_video_metadata(
    job_id: str,
    video_file: str,
    request: Request,
    user: User = Depends(get_current_user),
):
    """Return source-video frame metadata used to map times to SAM2 frames
    (owner only).

    The video is job-anchored: ``videos/{job_id}/{video_file}``. A missing
    job and a foreign job are both 404.
    """
    await ensure_job_owner(user, job_id, request)
    video_service = get_video_service(request)
    try:
        metadata = video_service.get_metadata(job_id, video_file)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if metadata is None:
        raise HTTPException(status_code=404, detail="Video file not found")
    return metadata


@router.delete("/frames/{frame_id}")
async def delete_frame(
    frame_id: str,
    request: Request,
    user: User = Depends(get_current_user),
):
    """Delete a video from storage (owner of the video's job only).

    An unknown video is 404 (it used to fall through to deleting the legacy
    top-level key). A job-less legacy video is reachable in ``disabled``
    mode only — it has no owner to check.
    """
    video_service = get_video_service(request)
    container = request.app.state.container
    row = await asyncio.to_thread(container.video_repo.get, keys.normalize_video_id(frame_id))
    if row is None:
        raise HTTPException(status_code=404, detail="Video not found")
    job_id = row.get("jobId")
    if job_id:
        await ensure_job_owner(user, str(job_id), request)
    else:
        ensure_legacy_access(request)
    try:
        orphaned = await video_service.delete_video(frame_id)
    except BlobStorageError as exc:
        raise HTTPException(
            status_code=503,
            detail=STORAGE_UNAVAILABLE,
        ) from exc
    return {
        "message": "Frame deleted successfully",
        "frame_id": frame_id,
        "orphanedArtifacts": orphaned,
    }
