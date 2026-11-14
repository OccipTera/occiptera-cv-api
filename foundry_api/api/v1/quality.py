"""``/api/v1/jobs/{jobId}/quality-checks`` and ``/quality-issues``.

Replaces ``/quality-check/run``, ``/quality-check/issues``, the single, bulk and
restore action endpoints and ``/quality-check/reset``. Starting a check creates
a result (``201``); the flagged frames are read as a filtered, paged list; and
every reviewer action is one ``PATCH`` that names the action and the frames.
"""

from __future__ import annotations

import logging
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import Field

from foundry_api.api.pagination import decode_cursor, encode_cursor
from foundry_api.api.schemas import CamelModel, StrictRequest
from foundry_api.auth.access import require_job_access
from foundry_api.dependencies import get_current_user, get_quality_service
from foundry_api.errors import QUALITY_CHECK_FAILED, log_exception
from foundry_api.models import User

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/jobs/{job_id}", tags=["Quality"], dependencies=[Depends(require_job_access)])

IssueStatus = Literal["pending", "accepted", "reannotated", "ignored", "not_visible"]
MAX_PAGE = 200
MAX_FRAMES_PER_ACTION = 5000


class QualityCheckResult(CamelModel):
    summary: dict[str, Any]
    issue_count: int


class QualityIssuePage(CamelModel):
    summary: dict[str, Any] | None = None
    items: list[dict[str, Any]]
    total: int
    next_cursor: str | None = None


class QualityIssueAction(StrictRequest):
    """What to do with the listed frames."""

    action: Literal["accept", "ignore", "mark-not-visible", "restore", "reset"]
    frame_ids: list[str] = Field(default_factory=list, max_length=MAX_FRAMES_PER_ACTION)
    object_id: int | None = Field(default=None, ge=0)


class QualityIssueChange(CamelModel):
    action: str
    applied: list[str]
    skipped: list[str] = Field(default_factory=list)


@router.post("/quality-checks", status_code=201, response_model=QualityCheckResult,
             operation_id="qualityChecks_start", summary="Run the quality check")
async def run_quality_check(
    job_id: str, request: Request, response: Response, user: User = Depends(get_current_user),
):
    """Checks the job's tracking output frame by frame. The flagged frames are then
    listed at ``quality-issues``."""
    try:
        result = await get_quality_service(request).run_quality_check(job_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        if str(exc) == "running":
            raise HTTPException(status_code=409, detail="A quality check is already running for this job.") from exc
        trace_id = log_exception(logger, "Quality check failed", job_id=job_id)
        raise HTTPException(status_code=500, detail=f"{QUALITY_CHECK_FAILED} (ref {trace_id})") from exc
    response.headers["Location"] = f"/api/v1/jobs/{job_id}/quality-issues"
    return QualityCheckResult(summary=result["summary"], issue_count=len(result["issues"]))


@router.get("/quality-issues", response_model=QualityIssuePage, operation_id="qualityIssues_list",
            summary="List the flagged frames")
async def list_quality_issues(
    job_id: str,
    request: Request,
    status: Annotated[IssueStatus | None, Query(description="Only issues in this state")] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = 50,
    cursor: str | None = None,
    user: User = Depends(get_current_user),
) -> QualityIssuePage:
    entry = await get_quality_service(request).get_reannotation(job_id)
    if entry is None:
        return QualityIssuePage(summary=None, items=[], total=0)
    issues = entry.get("issues") or []
    if status:
        issues = [i for i in issues if i.get("status", "pending") == status]
    page = decode_cursor(cursor)
    start = (page - 1) * limit
    return QualityIssuePage(
        summary=entry.get("summary"),
        items=issues[start:start + limit],
        total=len(issues),
        next_cursor=encode_cursor(page + 1) if start + limit < len(issues) else None,
    )


@router.patch("/quality-issues", response_model=QualityIssueChange, operation_id="qualityIssues_update",
              summary="Accept, ignore, mark not visible, restore or reset flagged frames")
async def change_quality_issues(
    job_id: str, body: QualityIssueAction, request: Request, user: User = Depends(get_current_user),
) -> QualityIssueChange:
    """One endpoint for every reviewer action.

    * ``accept`` / ``ignore`` apply to the listed frames; ``ignore`` removes them from the dataset.
    * ``mark-not-visible`` needs ``objectId``: that object is left out of those frames.
    * ``restore`` puts the listed frames back to pending.
    * ``reset`` clears every exclusion and returns all issues to pending (no frames needed).
    """
    service = get_quality_service(request)
    try:
        if body.action == "reset":
            before = (await service.get_reannotation(job_id) or {}).get("issues") or []
            await service.reset_quality_check(job_id)
            return QualityIssueChange(action="reset", applied=[str(i.get("frameId")) for i in before])
        if not body.frame_ids:
            raise HTTPException(status_code=400, detail="frameIds must not be empty.")
        if body.action == "restore":
            result = await service.restore_issue_actions(job_id, body.frame_ids, body.object_id)
            return QualityIssueChange(action="restore", applied=result["restored"], skipped=result["skipped"])
        legacy = {"accept": "accepted", "ignore": "ignored", "mark-not-visible": "not_visible"}[body.action]
        result = await service.apply_issue_actions_bulk(job_id, legacy, body.frame_ids, body.object_id)
        return QualityIssueChange(action=body.action, applied=result["applied"], skipped=result.get("skipped", []))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
