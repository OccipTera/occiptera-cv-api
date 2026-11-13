"""In-app Review step routes (thin): validate -> service -> response.

Box edits are persisted to ``review/box_overrides.json`` under the dataset
directory (a dataset-dir artifact, plan §2.8) and applied to the YOLO labels
at training time. The review *state* (completed / framesReviewed) lives in the
``jobreview`` table (via ``ReviewService``).
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel

from foundry_api.auth.ownership import ensure_job_owner
from foundry_api.dependencies import get_current_user, get_review_service
from foundry_api.models import User

router = APIRouter()


class BoxOverrideRequest(BaseModel):
    jobId: str
    frame: int
    objectId: int
    bbox: list[float] | None = None


class BoxOverridesSyncRequest(BaseModel):
    """Bulk box-override sync (Issue 10D).

    ``frames`` is the on-disk shape restricted to the caller's changes:
    ``{"000007": {"1": [x, y, w, h], "2": null}}``.
    """

    jobId: str
    frames: dict[str, dict[str, list[float] | None]]


class ReviewCompleteRequest(BaseModel):
    jobId: str
    framesReviewed: int
    totalFrames: int


@router.put("/review/box-override", status_code=204)
async def set_box_override(
    payload: BoxOverrideRequest,
    request: Request,
    user: User = Depends(get_current_user),
) -> Response:
    """Persist a box move/resize or a deletion for one object on one frame
    (owner only).

    204 No Content (Issue 10E): the client no longer reads the ack — bulk
    edits go through ``PUT /box-overrides/sync`` (10D), which returns the
    updated/deleted counts.
    """
    review_service = get_review_service(request)
    job_id = payload.jobId.strip()
    if not job_id:
        raise HTTPException(status_code=400, detail="jobId is required.")
    await ensure_job_owner(user, job_id, request)
    try:
        review_service.set_box_override(
            job_id, payload.frame, payload.objectId, payload.bbox
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Dataset not found for this job.")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return Response(status_code=204)


@router.put("/review/box-overrides/sync")
async def sync_box_overrides(
    payload: BoxOverridesSyncRequest,
    request: Request,
    user: User = Depends(get_current_user),
) -> dict[str, Any]:
    """Bulk-apply per-frame box overrides in one write (Issue 10D; owner
    only).

    Replaces N× ``PUT /box-override`` (one round-trip per edit) with a
    single request carrying every changed frame. All-or-nothing: any
    invalid entry rejects the whole sync.
    """
    review_service = get_review_service(request)
    job_id = payload.jobId.strip()
    if not job_id:
        raise HTTPException(status_code=400, detail="jobId is required.")
    await ensure_job_owner(user, job_id, request)
    try:
        return review_service.sync_box_overrides(job_id, payload.frames)
    except KeyError:
        raise HTTPException(status_code=404, detail="Dataset not found for this job.")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/review/box-overrides")
async def get_box_overrides(
    jobId: str = Query(...),
    request: Request = None,
    user: User = Depends(get_current_user),
) -> dict[str, dict[str, Any]]:
    """Return the full override map for view hydration (empty object if
    none; owner only)."""
    review_service = get_review_service(request)
    job_id = jobId.strip()
    if not job_id:
        raise HTTPException(status_code=400, detail="jobId is required.")
    await ensure_job_owner(user, job_id, request)
    try:
        return review_service.get_box_overrides(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Dataset not found for this job.")


@router.get("/review/boxes")
async def get_frame_boxes(
    jobId: str = Query(...),
    frame: int = Query(...),
    request: Request = None,
    user: User = Depends(get_current_user),
) -> list[dict[str, Any]]:
    """Per-object boxes for one frame, mask-anchored (plan D2; owner only)."""
    review_service = get_review_service(request)
    job_id = jobId.strip()
    if not job_id:
        raise HTTPException(status_code=400, detail="jobId is required.")
    await ensure_job_owner(user, job_id, request)
    try:
        return review_service.get_frame_boxes(job_id, frame)
    except KeyError:
        raise HTTPException(status_code=404, detail="Dataset not found for this job.")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/review/frame")
async def get_review_frame(
    jobId: str = Query(...),
    frame: int = Query(...),
    request: Request = None,
    user: User = Depends(get_current_user),
) -> dict[str, Any]:
    """Base boxes + that frame's overrides in one response (Issue 10C;
    owner only).

    Replaces the two-call pattern (``GET /boxes`` + ``GET /box-overrides``)
    with a single round-trip per frame.
    """
    review_service = get_review_service(request)
    job_id = jobId.strip()
    if not job_id:
        raise HTTPException(status_code=400, detail="jobId is required.")
    await ensure_job_owner(user, job_id, request)
    try:
        return review_service.get_frame(job_id, frame)
    except KeyError:
        raise HTTPException(status_code=404, detail="Dataset not found for this job.")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/review/complete")
async def complete_review(
    payload: ReviewCompleteRequest,
    request: Request,
    user: User = Depends(get_current_user),
) -> dict[str, Any]:
    """Mark the review step finished: record ``jobreview`` + the review step
    (owner only)."""
    review_service = get_review_service(request)
    job_id = payload.jobId.strip()
    await ensure_job_owner(user, job_id, request)
    try:
        return await review_service.complete_review(
            job_id, payload.framesReviewed, payload.totalFrames
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Job not found")
