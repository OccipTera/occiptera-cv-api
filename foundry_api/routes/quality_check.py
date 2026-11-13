"""Quality-check routes (thin): validate -> service -> response.

The QC review state lives in the ``jobreannotation`` table (via
``QualityService``). The dataset-dir review files (``exclusions.json``) stay
on disk (plan §2.8) and are accessed through the service. All issue-action
orchestration (issue-list mutation, dataset resolution, exclusion
application, publishing, persistence) lives in ``QualityService``.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from starlette.responses import Response

from foundry_api.auth.ownership import ensure_job_owner
from foundry_api.blob.client import BlobStorageError
from foundry_api.dependencies import (
    get_current_user,
    get_dataset_service,
    get_quality_service,
)
from foundry_api.errors import QUALITY_CHECK_FAILED, log_exception
from foundry_api.models import User

logger = logging.getLogger(__name__)
router = APIRouter()


class QualityCheckRunRequest(BaseModel):
    jobId: str


class QualityCheckRunResponse(BaseModel):
    jobId: str
    summary: dict[str, Any]
    issueCount: int
    issues: list[dict[str, Any]]


class QualityCheckBulkActionRequest(BaseModel):
    jobId: str
    action: str
    frameIds: list[str]
    objectId: int | None = None


class QualityCheckBulkActionResponse(BaseModel):
    jobId: str
    status: str
    applied: list[str]
    skipped: list[str] = []


class QualityCheckRestoreRequest(BaseModel):
    jobId: str
    frameIds: list[str]
    objectId: int | None = None


def _parse_object_id(value: Any) -> int | None:
    """Parse an optional objectId from a raw request body (400 if not an int)."""
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="objectId must be an integer.") from exc


@router.get("/quality-check/preview/{job_id}/{frame_id}")
async def quality_frame_preview(
    job_id: str,
    frame_id: str,
    request: Request,
    user: User = Depends(get_current_user),
) -> Response:
    """Serve one annotated preview directly from the job's Blob dataset
    (owner only)."""
    if not job_id or any(part in job_id for part in ("/", "\\", "..")):
        raise HTTPException(status_code=400, detail="Invalid job id.")
    if not frame_id.isdigit():
        raise HTTPException(status_code=400, detail="Frame id must contain only digits.")

    # A missing job and a foreign job are both 404.
    await ensure_job_owner(user, job_id, request)
    dataset_service = get_dataset_service(request)
    try:
        resolved = await asyncio.to_thread(
            dataset_service.read_file, job_id, f"previews/{frame_id}.jpg"
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except BlobStorageError as exc:
        raise HTTPException(status_code=503, detail="Dataset storage is unavailable") from exc
    if resolved is None:
        raise HTTPException(status_code=404, detail="Frame preview not found.")

    content, media_type, filename = resolved
    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Content-Disposition": f'inline; filename="{filename}"',
            "Cache-Control": "private, max-age=60",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post("/quality-check/run", response_model=QualityCheckRunResponse)
async def run_quality_check(
    payload: QualityCheckRunRequest,
    request: Request,
    user: User = Depends(get_current_user),
) -> QualityCheckRunResponse:
    """Run the dataset quality check for a tracking job (owner only) and
    return the issues."""
    quality_service = get_quality_service(request)
    job_id = payload.jobId.strip()
    await ensure_job_owner(user, job_id, request)
    try:
        result = await quality_service.run_quality_check(job_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        if str(exc) == "running":
            raise HTTPException(status_code=409, detail="A quality check is already running for this job.")
        trace_id = log_exception(logger, "Quality check failed", job_id=job_id)
        raise HTTPException(
            status_code=500, detail=f"{QUALITY_CHECK_FAILED} (ref {trace_id})"
        ) from exc
    return QualityCheckRunResponse(
        jobId=job_id,
        summary=result["summary"],
        issueCount=len(result["issues"]),
        issues=result["issues"],
    )


@router.get("/quality-check/issues")
async def get_quality_issues(
    jobId: str | None = None,
    request: Request = None,
    user: User = Depends(get_current_user),
) -> dict[str, Any]:
    """Return the quality-check state for the caller's job (or empty)."""
    quality_service = get_quality_service(request)
    if jobId:
        await ensure_job_owner(user, jobId, request)
        entry = await quality_service.get_reannotation(jobId)
        if entry is None:
            return {"summary": None, "issues": []}
        return {"summary": entry.get("summary"), "issues": entry.get("issues", [])}
    return {"summary": None, "issues": []}


@router.post("/quality-check/issues/{frame_id}/action")
async def apply_issue_action(
    frame_id: str,
    payload: dict[str, Any],
    request: Request,
    user: User = Depends(get_current_user),
) -> dict[str, str]:
    """Apply a reviewer action to a single flagged frame (owner only)."""
    quality_service = get_quality_service(request)

    action = str(payload.get("action", "")).strip()
    job_id = str(payload.get("jobId", "")).strip()
    if not job_id:
        raise HTTPException(status_code=400, detail="jobId is required.")
    await ensure_job_owner(user, job_id, request)

    try:
        return await quality_service.apply_issue_action(
            job_id, frame_id, action, _parse_object_id(payload.get("objectId"))
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/quality-check/issues/action/bulk", response_model=QualityCheckBulkActionResponse)
async def apply_issue_action_bulk(
    payload: QualityCheckBulkActionRequest,
    request: Request,
    user: User = Depends(get_current_user),
) -> QualityCheckBulkActionResponse:
    """Apply a review action to many frames in a single call (owner only)."""
    quality_service = get_quality_service(request)

    job_id = payload.jobId.strip()
    if not job_id:
        raise HTTPException(status_code=400, detail="jobId is required.")
    await ensure_job_owner(user, job_id, request)

    try:
        result = await quality_service.apply_issue_actions_bulk(
            job_id, payload.action.strip(), payload.frameIds, payload.objectId
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return QualityCheckBulkActionResponse(jobId=job_id, **result)


@router.post("/quality-check/issues/action/restore")
async def restore_issue_action(
    payload: QualityCheckRestoreRequest,
    request: Request,
    user: User = Depends(get_current_user),
) -> dict[str, Any]:
    """Restore reviewer exclusions for one or more frames (back to pending;
    owner only)."""
    quality_service = get_quality_service(request)

    job_id = payload.jobId.strip()
    if not job_id:
        raise HTTPException(status_code=400, detail="jobId is required.")
    await ensure_job_owner(user, job_id, request)

    try:
        return await quality_service.restore_issue_actions(
            job_id, payload.frameIds, payload.objectId
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/quality-check/reset")
async def reset_quality_check(
    payload: QualityCheckRunRequest,
    request: Request,
    user: User = Depends(get_current_user),
) -> dict[str, Any]:
    """Clear the reviewer's exclusions and return every issue to pending
    (owner only)."""
    quality_service = get_quality_service(request)

    job_id = payload.jobId.strip()
    if not job_id:
        raise HTTPException(status_code=400, detail="jobId is required.")
    await ensure_job_owner(user, job_id, request)

    try:
        return await quality_service.reset_quality_check(job_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
