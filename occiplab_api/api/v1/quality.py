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
from pydantic import ConfigDict, Field, StringConstraints

from cvf_core.domain.models import User
from occiplab_api.api.pagination import decode_cursor, encode_cursor
from occiplab_api.api.schemas import CamelModel, StrictRequest
from occiplab_api.application.job_lock import JobBusy
from occiplab_api.auth.access import require_job_access
from occiplab_api.dependencies import get_current_user, get_quality_service
from occiplab_api.dispatch.runs import utcnow
from occiplab_api.errors import QUALITY_CHECK_FAILED
from occiplab_api.services.quality_findings import with_findings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/jobs/{job_id}", tags=["Quality"], dependencies=[Depends(require_job_access)])

IssueStatus = Literal["pending", "accepted", "reannotated", "ignored", "not_visible"]
MAX_PAGE = 200
MAX_FRAMES_PER_ACTION = 1000
MAX_FINDINGS_PER_ACTION = 1000
FrameId = Annotated[str, StringConstraints(pattern=r"^[0-9]{1,12}$")]
FindingId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9._-]{1,80}$")]


# How long a COMPLETED run may take to have its results stored before the check is called failed.
RESULT_WAIT_SECONDS = 60.0


class QualityCheckRun(CamelModel):
    run_id: str
    state: str
    progress: float | None = None
    # Present once the check has finished.
    summary: dict[str, Any] | None = None
    issue_count: int | None = None
    error: str | None = None


class QualityFinding(CamelModel):
    """One thing the check found. ``id`` is made by the server; ``code`` is from a closed set (``other`` for a sentence it does not know)."""

    id: str
    object_id: int | None = None
    code: str
    severity: Literal["error", "warning"]
    text: str
    status: IssueStatus


class QualityIssueItem(CamelModel):
    """A flagged frame: its findings, and its status (pending until every finding in it is decided)."""

    model_config = ConfigDict(alias_generator=CamelModel.model_config["alias_generator"], populate_by_name=True, extra="allow")

    frame_id: str
    file_name: str | None = None
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    status: IssueStatus = "pending"
    findings: list[QualityFinding] = Field(default_factory=list)


class QualityIssuePage(CamelModel):
    summary: dict[str, Any] | None = None
    items: list[QualityIssueItem]
    total: int
    next_cursor: str | None = None


class QualityIssueAction(StrictRequest):
    """What to do with the listed frames."""

    action: Literal["accept", "ignore", "mark-not-visible", "mark-reannotated", "restore", "reset"]
    frame_ids: list[FrameId] = Field(default_factory=list, max_length=MAX_FRAMES_PER_ACTION)
    # Decide single findings instead of whole frames (send one of the two). Ids come from the listed findings.
    finding_ids: list[FindingId] | None = Field(default=None, max_length=MAX_FINDINGS_PER_ACTION)
    object_id: int | None = Field(default=None, ge=0, le=100000)


class QualityIssueChange(CamelModel):
    action: str
    applied: list[str]
    skipped: list[str] = Field(default_factory=list)  # applied holds finding ids when the request named findingIds


def _view(run, entry: dict[str, Any] | None = None) -> QualityCheckRun:
    failed = run.state.value in ("FAILED", "CANCELLED")
    done = run.state.value == "COMPLETED" and entry is not None
    if done and entry is not None:
        summary: dict[str, Any] | None = entry.get("summary")
        issue_count: int | None = len(entry.get("issues") or [])
    else:
        summary = None
        issue_count = None
    return QualityCheckRun(
        run_id=run.attempt_id, state=run.state.value, progress=run.progress,
        summary=summary,
        issue_count=issue_count,
        error=QUALITY_CHECK_FAILED if failed else None,
    )


@router.post("/quality-checks", status_code=202, response_model=QualityCheckRun,
             operation_id="qualityChecks_start", summary="Start the quality check")
async def start_quality_check(
    job_id: str, request: Request, response: Response, user: User = Depends(get_current_user),
):
    """Queues a check of the job's tracking output, frame by frame, on the media
    worker. Follow the run at the ``Location``; when it completes the flagged frames
    are listed at ``quality-issues``."""
    try:
        run = await get_quality_service(request).start_quality_check(job_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        if str(exc) == "running":
            raise HTTPException(status_code=409, detail="A quality check is already running for this job.") from exc
        if str(exc) == "incomplete":
            raise HTTPException(status_code=409, detail="Tracking has not finished. Run tracking to completion before the quality check.") from exc
        if str(exc) == "dispatch":
            raise HTTPException(status_code=503, detail="Work dispatch is not configured.") from exc
        raise
    response.headers["Location"] = f"/api/v1/jobs/{job_id}/quality-checks/{run.attempt_id}"
    return _view(run)


@router.get("/quality-checks/{check_id}", response_model=QualityCheckRun, response_model_exclude_none=True,
            operation_id="qualityChecks_get", summary="Follow a quality check")
async def get_quality_check(job_id: str, check_id: str, request: Request, user: User = Depends(get_current_user)):
    from cvf_core.queue.messages import JobKind
    from occiplab_api.dispatch.service import RunNotFound

    runs = request.app.state.container.services.get("runs")
    if runs is None:
        raise HTTPException(status_code=503, detail="Work dispatch is not configured.")
    try:
        run = await runs.get(job_id, check_id)
    except RunNotFound as exc:
        raise HTTPException(status_code=404, detail="Quality check not found.") from exc
    if run.kind is not JobKind.QUALITY_RUN:
        raise HTTPException(status_code=404, detail="Quality check not found.")
    entry = None
    if run.state.value == "COMPLETED":
        entry = await get_quality_service(request).get_reannotation(job_id)
        if entry is None or entry.get("runId") != run.attempt_id:
            # The run is marked COMPLETED a moment before its results are stored. Until they are,
            # the check is still finishing (a client that listed the issues now would see none).
            entry = None
            waited = (utcnow() - run.finished_at).total_seconds() if run.finished_at else 0.0
            if waited < RESULT_WAIT_SECONDS:
                return QualityCheckRun(run_id=run.attempt_id, state="RUNNING", progress=run.progress)
            return QualityCheckRun(run_id=run.attempt_id, state="FAILED", progress=run.progress,
                                   error=QUALITY_CHECK_FAILED)
    return _view(run, entry)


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
        items=[QualityIssueItem.model_validate(with_findings(i)) for i in issues[start:start + limit]],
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
    * ``findingIds`` (instead of ``frameIds``) decides single findings: a frame stays pending until every finding in it is decided.
      An unknown finding id is a 404 and nothing is written. ``ignore`` (and its ``restore``) always act on the whole frame.
    * ``mark-not-visible`` needs ``objectId``: that object is left out of those frames.
    * ``mark-reannotated`` records that the listed frames were re-anchored (they leave the to-check list).
    * ``restore`` puts the listed frames back to pending.
    * ``reset`` clears every exclusion and returns all issues to pending (no frames needed).
    """
    service = get_quality_service(request)
    try:
        if body.action == "reset":
            before = (await service.get_reannotation(job_id) or {}).get("issues") or []
            await service.reset_quality_check(job_id)
            return QualityIssueChange(action="reset", applied=[str(i.get("frameId")) for i in before])
        if body.finding_ids is not None and body.frame_ids:
            raise HTTPException(status_code=400, detail="Send frameIds or findingIds, not both.")
        if not body.frame_ids and not body.finding_ids:
            raise HTTPException(status_code=400, detail="frameIds must not be empty.")
        if body.action == "restore":
            result = await service.restore_issue_actions(job_id, body.frame_ids, body.object_id, body.finding_ids)
            return QualityIssueChange(action="restore", applied=result["restored"], skipped=result["skipped"])
        service_action = {"accept": "accepted", "ignore": "ignored", "mark-not-visible": "not_visible", "mark-reannotated": "reannotated"}[body.action]
        result = await service.apply_issue_actions_bulk(job_id, service_action, body.frame_ids, body.object_id, body.finding_ids)
        return QualityIssueChange(action=body.action, applied=result["applied"], skipped=result.get("skipped", []))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except JobBusy as exc:
        raise HTTPException(status_code=429, detail="Another change to this job is in progress; try again.") from exc
