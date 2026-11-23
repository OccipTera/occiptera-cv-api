"""``/api/v1/jobs/{jobId}/video-uploads`` - resumable block uploads (plan 07).

The browser PUTs each block to the API (``PUT .../blocks/{index}``), which
stages it in a staging container; no storage address or signature ever reaches
the browser. On ``complete`` the API commits the block list, checks the result
and hands the file to the media worker.
"""

from __future__ import annotations

from tempfile import SpooledTemporaryFile
from typing import BinaryIO, cast

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import JSONResponse
from pydantic import Field

from cvf_core.domain.models import User
from cvf_core.settings.tunables import get_tunables
from foundry_api.api.schemas import CamelModel, StrictRequest
from foundry_api.auth.access import require_job_access
from foundry_api.auth.ownership import job_ids_for_user
from foundry_api.dependencies import get_current_user
from foundry_api.services.video_upload_service import UploadError, VideoUploadService

router = APIRouter(prefix="/api/v1/jobs/{job_id}/video-uploads", tags=["Video uploads"], dependencies=[Depends(require_job_access)])


def get_upload_service(request: Request) -> VideoUploadService:
    return request.app.state.container.services["video_uploads"]


class CreateUpload(StrictRequest):
    file_name: str = Field(min_length=1, max_length=255)
    size_bytes: int = Field(gt=0)
    content_type: str | None = Field(default=None, max_length=100)


class UploadTicket(CamelModel):
    upload_id: str
    expires_at: str
    block_size_bytes: int
    max_concurrency: int
    size_bytes: int
    resumed: bool


class UploadStatus(CamelModel):
    upload_id: str
    job_id: str | None = None
    status: str | None = None
    reason_code: str | None = None
    reason: str | None = None
    file_name: str | None = None
    size_bytes: int | None = None
    # Indexes of the blocks already stored (uncommitted), so a resumed upload
    # sends only what is missing.
    stored_blocks: list[int] | None = None


@router.post("", response_model=UploadTicket, status_code=201, operation_id="videoUploads_create",
             summary="Start (or resume) a video upload")
async def create_upload(
    job_id: str,
    body: CreateUpload,
    request: Request,
    user: User = Depends(get_current_user),
    service: VideoUploadService = Depends(get_upload_service),
):
    """Returns the block size, the parallelism to use and how long the upload
    can be resumed. Asking again for the same file while an upload is in
    progress returns the existing upload, so a reload or another tab can
    resume it."""
    ticket = await service.create(
        job_id, body.file_name, body.size_bytes, await job_ids_for_user(user, request),
    )
    # 200 for a resumed upload, 201 for a new one.
    if ticket["resumed"]:
        return JSONResponse(UploadTicket(**ticket).model_dump(by_alias=True), status_code=200)
    return ticket


@router.post("/{upload_id}/sas", response_model=UploadTicket, operation_id="videoUploads_renew",
             summary="Renew the upload (its expiry and limits)")
async def renew_upload(
    job_id: str, upload_id: str, request: Request, user: User = Depends(get_current_user),
    service: VideoUploadService = Depends(get_upload_service),
):
    return await service.renew(job_id, upload_id)


@router.get("/{upload_id}", response_model=UploadStatus, operation_id="videoUploads_get",
            summary="Status of an upload")
async def get_upload(
    job_id: str, upload_id: str, request: Request, user: User = Depends(get_current_user),
    service: VideoUploadService = Depends(get_upload_service),
):
    status = await service.status(job_id, upload_id)
    if status.get("status") == "uploading":
        status["storedBlocks"] = await service.stored_blocks(job_id, upload_id)
    return status


@router.put(
    "/{upload_id}/blocks/{index}",
    status_code=204,
    operation_id="videoUploads_putBlock",
    summary="Store one block of the upload",
    responses={413: {"description": "The block is larger than the ticket's block size."}},
)
async def put_block(
    job_id: str,
    upload_id: str,
    index: int,
    request: Request,
    user: User = Depends(get_current_user),
    service: VideoUploadService = Depends(get_upload_service),
):
    """The body is the block's bytes (at most the ticket's block size). The
    same block may be sent again; staging a block is idempotent.

    The body is read in chunks into a spooled buffer (memory up to the block
    size, then disk) so a 16 MiB block never sits fully in RAM; the blob SDK
    then reads it back in its own chunks.
    """
    max_block = get_tunables().upload_block_size_bytes
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            if int(declared) > max_block:
                async for _ in request.stream():  # drain so the connection can be reused
                    pass
                raise UploadError("upload.bad_block", 413)
        except ValueError:
            pass
    buffer: BinaryIO = cast(BinaryIO, SpooledTemporaryFile(max_size=max_block, mode="w+b"))
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > max_block:  # also when no length was declared: stop reading at the cap
            buffer.close()
            raise UploadError("upload.bad_block", 413)
        buffer.write(chunk)
    buffer.seek(0)
    try:
        await service.stage_block(job_id, upload_id, index, buffer, size)
    finally:
        buffer.close()
    return Response(status_code=204)


class CompleteUpload(StrictRequest):
    content_type: str | None = Field(default=None, max_length=100)


@router.post("/{upload_id}/complete", response_model=UploadStatus, status_code=202,
             operation_id="videoUploads_complete", summary="Finish an upload and queue its check")
async def complete_upload(
    job_id: str,
    upload_id: str,
    request: Request,
    body: CompleteUpload | None = None,
    user: User = Depends(get_current_user),
    service: VideoUploadService = Depends(get_upload_service),
):
    """Commits the staged blocks, verifies the committed size, copies the file
    out of the upload container and queues the media check. Poll the status or
    watch the job stream for `upload.ready` / `upload.rejected`."""
    return await service.complete(job_id, upload_id, body.content_type if body else None)


@router.delete("/{upload_id}", status_code=204, operation_id="videoUploads_cancel",
               summary="Cancel an upload")
async def cancel_upload(
    job_id: str, upload_id: str, request: Request, user: User = Depends(get_current_user),
    service: VideoUploadService = Depends(get_upload_service),
):
    await service.cancel(job_id, upload_id)
    return Response(status_code=204)
