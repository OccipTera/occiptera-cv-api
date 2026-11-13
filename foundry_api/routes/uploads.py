"""Upload serving route: stream uploaded videos/thumbnails from blob with
HTTP Range support (needed for video seeking).

Videos are job-anchored: the URL is ``/uploads/{job_id}/{video_file}`` and
the blob key is ``videos/{job_id}/{video_file}``. A single-segment path
(``/uploads/{video_file}``) still resolves to the legacy top-level key
``videos/{video_file}`` for job-less uploads.

The one-time legacy thumbnail backfill (stage video, encode frame 0, upload
JPEG) lives in ``VideoService.backfill_thumbnail``.
"""

from __future__ import annotations

import asyncio
import logging
import mimetypes
import re

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import StreamingResponse

from foundry_api.config.tunables import get_tunables
from foundry_api.errors import STORAGE_UNAVAILABLE
from foundry_api.auth.ownership import ensure_job_owner, ensure_legacy_access
from foundry_api.blob import keys as blob_keys
from foundry_api.blob.client import BlobStorageError
from foundry_api.dependencies import get_current_user, get_video_service
from foundry_api.models import User

logger = logging.getLogger(__name__)
router = APIRouter()


async def _open_stream(container, container_name: str, key: str, start: int, length: int):
    """Return an async iterator over ``length`` bytes from ``start``.

    The first chunk is fetched before returning so a missing blob or an
    unavailable store still maps to 404/503 (once streaming has begun the
    status line is already sent). Memory per request is bounded by the chunk
    size, however large the video is.
    """
    chunk_size = get_tunables().media_stream_chunk_bytes

    def fetch(offset: int, size: int) -> bytes:
        try:
            return container.blob_client.download_range(container_name, key, offset, size)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="File not found")
        except BlobStorageError as exc:
            raise HTTPException(status_code=503, detail=STORAGE_UNAVAILABLE) from exc

    first = await asyncio.to_thread(fetch, start, min(chunk_size, length))

    async def generate():
        yield first
        sent = len(first)
        while sent < length:
            data = await asyncio.to_thread(fetch, start + sent, min(chunk_size, length - sent))
            if not data:
                return
            sent += len(data)
            yield data

    return generate()


@router.api_route("/uploads/{file_path:path}", methods=["GET", "HEAD"])
async def serve_upload(
    file_path: str,
    request: Request,
    user: User = Depends(get_current_user),
):
    container = request.app.state.container
    if container.blob_client is None:
        raise HTTPException(
            status_code=503,
            detail=STORAGE_UNAVAILABLE,
        )
    # Split the path into (job_id, video_file). A single segment is a legacy
    # top-level video (no job); two segments are a job-anchored video.
    # Anything deeper is rejected rather than silently dropping segments.
    segments = file_path.split("/")
    if not segments or len(segments) > 2 or any(
        not seg or seg in (".", "..") or "\\" in seg for seg in segments
    ):
        raise HTTPException(status_code=404, detail="File not found")
    if len(segments) == 2:
        job_id, video_file = segments
        # Ownership gate: only the job's owner may stream its media. A missing
        # job and a foreign job are both 404.
        await ensure_job_owner(user, job_id, request)
        key = blob_keys.video_key(job_id, video_file)
    else:
        # Legacy job-less upload: no owner exists, so it is reachable in
        # ``disabled`` (local dev) mode only.
        ensure_legacy_access(request)
        video_file = segments[0]
        key = blob_keys.legacy_video_key(video_file)
    container_name = container.settings.blob.video_container


    try:
        file_size = await asyncio.to_thread(
            container.blob_client.get_size, container_name, key
        )
    except BlobStorageError as exc:
        raise HTTPException(
            status_code=503,
            detail=STORAGE_UNAVAILABLE,
        ) from exc
    if file_size is None:
        # One-time backfill for legacy jobs: a missing thumbnail whose video
        # exists is generated on the spot, then served from blob.
        video_service = get_video_service(request)
        if await asyncio.to_thread(video_service.backfill_thumbnail, key):
            file_size = await asyncio.to_thread(
                container.blob_client.get_size, container_name, key
            )
    if file_size is None:
        raise HTTPException(status_code=404, detail="File not found")

    content_type = mimetypes.guess_type(video_file)[0] or "application/octet-stream"
    range_header = request.headers.get("range")
    if not range_header:
        # Full download: stream the whole blob.
        if request.method == "HEAD":
            return Response(
                status_code=200,
                headers={"Accept-Ranges": "bytes", "Content-Length": str(file_size)},
                media_type=content_type,
            )

        body = await _open_stream(container, container_name, key, 0, file_size)
        return StreamingResponse(
            body,
            media_type=content_type,
            headers={"Accept-Ranges": "bytes", "Content-Length": str(file_size)},
        )

    match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
    if not match or file_size == 0:
        raise HTTPException(
            status_code=416,
            detail="Range not satisfiable",
            headers={"Content-Range": f"bytes */{file_size}", "Accept-Ranges": "bytes"},
        )

    start_text, end_text = match.groups()
    if start_text:
        start = int(start_text)
        end = int(end_text) if end_text else file_size - 1
    else:
        suffix_length = int(end_text or "0")
        if suffix_length == 0:
            raise HTTPException(
                status_code=416,
                detail="Range not satisfiable",
                headers={"Content-Range": f"bytes */{file_size}", "Accept-Ranges": "bytes"},
            )
        start = max(file_size - suffix_length, 0)
        end = file_size - 1

    if start >= file_size or start > end:
        raise HTTPException(
            status_code=416,
            detail="Range not satisfiable",
            headers={"Content-Range": f"bytes */{file_size}", "Accept-Ranges": "bytes"},
        )

    end = min(end, file_size - 1)
    content_length = end - start + 1
    headers = {
        "Accept-Ranges": "bytes",
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Content-Length": str(content_length),
    }
    if request.method == "HEAD":
        return Response(status_code=206, headers=headers, media_type=content_type)

    body = await _open_stream(container, container_name, key, start, content_length)
    return StreamingResponse(body, status_code=206, headers=headers, media_type=content_type)
