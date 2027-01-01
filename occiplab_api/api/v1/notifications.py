"""``/api/v1/me/notifications``: what happened, per user.

Notifications are stored when they happen and pushed on the live stream (``GET /me/job-updates``, event kind ``notification``); this is
where the panel reads them when it opens or reconnects, and where it marks them read or clears them.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import Field, model_serializer

from cvf_core.domain.models import User
from occiplab_api.api.schemas import CamelModel, StrictRequest
from occiplab_api.dependencies import get_current_user, get_notification_service
from occiplab_api.services.notification_service import NotificationService

router = APIRouter(prefix="/api/v1/me/notifications", tags=["Notifications"])


class NotificationSource(CamelModel):
    job_id: str | None = None
    dataset_id: str | None = None
    version_id: str | None = None
    run_id: str | None = None
    evaluation_id: str | None = None
    prediction_id: str | None = None

    @model_serializer(mode="wrap")
    def _leave_out_an_empty_prediction(self, handler):  # type: ignore[no-untyped-def]
        """``predictionId`` (a try-out of a model, #267) is sent only when there is one, so every other notification reads as before."""
        data = handler(self)
        for key in ("predictionId", "prediction_id"):
            if key in data and data[key] is None:
                del data[key]
        return data


class Notification(CamelModel):
    id: str
    # Dotted, area.outcome: publish.completed, tracking.failed. The web app decides how a type looks and where it goes.
    type: str
    level: str
    title: str
    body: str = ""
    created_at: str
    read_at: str | None = None
    source: NotificationSource = Field(default_factory=NotificationSource)


class NotificationList(CamelModel):
    items: list[Notification]
    unread_count: int
    # Pass as ``before`` for the next page; None at the end.
    next_cursor: str | None = None


class MarkRead(StrictRequest):
    ids: list[str] = Field(default_factory=list, max_length=200)
    all: bool = False


class UnreadCount(CamelModel):
    unread_count: int


@router.get("", response_model=NotificationList, operation_id="notifications_list", summary="Your notifications, newest first")
async def list_notifications(
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
    before: Annotated[str | None, Query(max_length=64)] = None,
    user: User = Depends(get_current_user),
    service: NotificationService = Depends(get_notification_service),
) -> dict[str, Any]:
    return await service.list(user.user_id, limit=limit, before=before)


@router.post("/read", response_model=UnreadCount, operation_id="notifications_read", summary="Mark notifications read")
async def mark_read(
    body: MarkRead, user: User = Depends(get_current_user), service: NotificationService = Depends(get_notification_service),
) -> dict[str, int]:
    """Marks the named ones (``ids``) or every one (``all``) read. Safe to repeat. Returns the unread count after."""
    return {"unreadCount": await service.mark_read(user.user_id, body.ids, all=body.all)}


@router.delete("/{notification_id}", status_code=204, operation_id="notifications_delete", summary="Remove one notification")
async def delete_notification(
    notification_id: str, user: User = Depends(get_current_user), service: NotificationService = Depends(get_notification_service),
) -> Response:
    if not await service.delete(user.user_id, notification_id):
        raise HTTPException(status_code=404, detail="Notification not found.")
    return Response(status_code=204)


@router.delete("", status_code=204, operation_id="notifications_clear", summary="Remove all your notifications")
async def clear_notifications(
    user: User = Depends(get_current_user), service: NotificationService = Depends(get_notification_service),
) -> Response:
    await service.clear(user.user_id)
    return Response(status_code=204)
