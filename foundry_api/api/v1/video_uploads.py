"""``/api/v1/jobs/{jobId}/video-uploads`` - resumable block uploads (plan 07).

The browser PUTs blocks straight to Blob Storage with the returned link and
commits the block list itself; the API only issues links, checks the result and
hands the file to the media worker. No video bytes pass through the API.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi import Response
from fastapi.responses import JSONResponse
from pydantic import Field

from foundry_api.api.schemas import CamelModel, StrictRequest
from foundry_api.auth.ownership import ensure_job_owner, job_ids_for_user
from foundry_api.dependencies import get_current_user
from foundry_api.models import User
from foundry_api.services.video_upload_service import VideoUploadService

router = APIRouter(prefix="/api/v1/jobs/{job_id}/video-uploads", tags=["Video uploads"])


def get_upload_service(request: Request) -> VideoUploadService:
    return request.app.state.container.services["video_uploads"]


class CreateUpload(StrictRequest):
    file_name: str = Field(min_length=1, max_length=255)
    size_bytes: int = Field(gt=0)
    content_type: str | None = Field(default=None, max_length=100)


class UploadTicket(CamelModel):
    upload_id: str
    blob_url: str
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


@router.post("", response_model=UploadTicket, status_code=201, operation_id="videoUploads_create",
             summary="Start (or resume) a video upload")
async def create_upload(
    job_id: str,
    body: CreateUpload,
    request: Request,
    user: User = Depends(get_current_user),
    service: VideoUploadService = Depends(get_upload_service),
):
    """Returns a short-lived link that can create and write one staging blob, the
    block size and the parallelism to use. Asking again for the same file while
    an upload is in progress returns the existing upload, so a reload or another
    tab can resume it."""
    await ensure_job_owner(user, job_id, request)
    ticket = await service.create(
        job_id, body.file_name, body.size_bytes, await job_ids_for_user(user, request),
    )
    # 200 for a resumed upload, 201 for a new one.
    if ticket["resumed"]:
        return JSONResponse(UploadTicket(**ticket).model_dump(by_alias=True), status_code=200)
    return ticket


@router.post("/{upload_id}/sas", response_model=UploadTicket, operation_id="videoUploads_renew",
             summary="Renew the upload link")
async def renew_upload(
    job_id: str, upload_id: str, request: Request, user: User = Depends(get_current_user),
    service: VideoUploadService = Depends(get_upload_service),
):
    await ensure_job_owner(user, job_id, request)
    return await service.renew(job_id, upload_id)


@router.get("/{upload_id}", response_model=UploadStatus, operation_id="videoUploads_get",
            summary="Status of an upload")
async def get_upload(
    job_id: str, upload_id: str, request: Request, user: User = Depends(get_current_user),
    service: VideoUploadService = Depends(get_upload_service),
):
    await ensure_job_owner(user, job_id, request)
    return await service.status(job_id, upload_id)


@router.post("/{upload_id}/complete", response_model=UploadStatus, status_code=202,
             operation_id="videoUploads_complete", summary="Finish an upload and queue its check")
async def complete_upload(
    job_id: str, upload_id: str, request: Request, user: User = Depends(get_current_user),
    service: VideoUploadService = Depends(get_upload_service),
):
    """Verifies the committed size, copies the file out of the upload container
    and queues the media check. Poll the status or watch the job stream for
    `upload.ready` / `upload.rejected`."""
    await ensure_job_owner(user, job_id, request)
    return await service.complete(job_id, upload_id)


@router.delete("/{upload_id}", status_code=204, operation_id="videoUploads_cancel",
               summary="Cancel an upload")
async def cancel_upload(
    job_id: str, upload_id: str, request: Request, user: User = Depends(get_current_user),
    service: VideoUploadService = Depends(get_upload_service),
):
    await ensure_job_owner(user, job_id, request)
    await service.cancel(job_id, upload_id)
    return Response(status_code=204)
