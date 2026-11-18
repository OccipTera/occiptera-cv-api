"""``/api/v1/jobs/{jobId}/review`` — look at a frame, edit its boxes, finish the review.

Replaces ``/review/frame``, ``/review/boxes``, ``/review/box-override`` and
``/review/box-overrides[/sync]``, and ``/review/complete``. The reviewer's edits are
overrides applied to the labels when training starts; nothing is re-tracked.
"""

from __future__ import annotations

import asyncio
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Path, Request
from pydantic import Field

from foundry_api.api.schemas import CamelModel, StrictRequest
from foundry_api.auth.access import require_job_access
from foundry_api.blob.client import BlobStorageError
from foundry_api.dependencies import get_current_user, get_dataset_service, get_review_service
from foundry_api.errors import STORAGE_UNAVAILABLE
from foundry_api.models import User

router = APIRouter(prefix="/api/v1/jobs/{job_id}/review", tags=["Review"], dependencies=[Depends(require_job_access)])

MAX_FRAMES_PER_SAVE = 2000


class ReviewFrame(CamelModel):
    frame: int
    boxes: list[dict[str, Any]]
    overrides: dict[str, Any]
    image_url: str | None = None


class SaveOverrides(StrictRequest):
    """The changed frames only: ``{"000007": {"1": [x, y, w, h], "2": null}}``.

    A box is ``[x, y, w, h]`` in video pixels (the same shape ``GET .../frames/{n}`` returns).
    ``null`` removes the reviewer's edit for that object on that frame, so the box found by
    tracking is used again.
    """

    frames: dict[str, dict[str, list[float] | None]] = Field(max_length=MAX_FRAMES_PER_SAVE)


class ReviewDone(StrictRequest):
    frames_reviewed: int = Field(ge=0)
    total_frames: int = Field(ge=0)


def _dataset_missing() -> HTTPException:
    return HTTPException(status_code=404, detail="Dataset not found for this job.")


@router.get("/frames/{frame_index}", response_model=ReviewFrame, operation_id="review_getFrame",
            summary="One frame's boxes, the reviewer's edits and a link to its image")
async def get_frame(
    job_id: str,
    request: Request,
    frame_index: Annotated[int, Path(ge=0)],
    user: User = Depends(get_current_user),
) -> ReviewFrame:
    """The boxes found for the frame, the reviewer's overrides for it, and a short-lived
    path to the preview image (read it with the same sign-in as any other request)."""
    review = get_review_service(request)
    datasets = get_dataset_service(request)
    try:
        data = await asyncio.to_thread(review.get_frame, job_id, frame_index)
        image = await asyncio.to_thread(datasets.image_path_for, job_id, f"previews/{frame_index:06d}.jpg")
    except KeyError:
        raise _dataset_missing() from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except BlobStorageError as exc:
        raise HTTPException(status_code=503, detail=STORAGE_UNAVAILABLE) from exc
    return ReviewFrame(frame=frame_index, boxes=data["boxes"], overrides=data["overrides"], image_url=image)


@router.get("/overrides", operation_id="review_getOverrides",
            summary="Every edit the reviewer has made, by frame")
async def get_overrides(job_id: str, request: Request, user: User = Depends(get_current_user)) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(get_review_service(request).get_box_overrides, job_id)
    except KeyError:
        raise _dataset_missing() from None


@router.put("/overrides", operation_id="review_saveOverrides",
            summary="Save the reviewer's box edits")
async def save_overrides(
    job_id: str, body: SaveOverrides, request: Request, user: User = Depends(get_current_user),
) -> dict[str, Any]:
    """All-or-nothing: one invalid entry rejects the whole save. Returns how many boxes
    were updated and deleted."""
    try:
        return await asyncio.to_thread(get_review_service(request).sync_box_overrides, job_id, body.frames)
    except KeyError:
        raise _dataset_missing() from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/completion", status_code=201, operation_id="review_complete",
             summary="Mark the review finished")
async def complete_review(
    job_id: str, body: ReviewDone, request: Request, user: User = Depends(get_current_user),
) -> dict[str, Any]:
    """Records that the review step is done so training can start."""
    try:
        return await get_review_service(request).complete_review(job_id, body.frames_reviewed, body.total_frames)
    except KeyError:
        raise HTTPException(status_code=404, detail="Job not found.") from None
