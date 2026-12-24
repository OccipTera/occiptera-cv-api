"""Realtime endpoints: live job events, history and card updates.

* ``GET /api/v1/jobs/{jobId}/events``  - SSE for one job (all scopes).
* ``GET /api/v1/jobs/{jobId}/logs``    - history page, newest-last, cursor based.
* ``GET /api/v1/me/job-updates``       - SSE of compact card updates for every
  job the caller owns.

Auth is the normal bearer header (the client reads the stream with ``fetch``),
so no token appears in a URL. Ownership is checked once, at connect.
"""

from __future__ import annotations

import json
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from cvf_core.auth.claims import bearer_token_exp_seconds
from cvf_core.domain.models import TrackingJob, User
from cvf_core.settings.tunables import get_tunables
from occiplab_api.api.schemas import CamelModel
from occiplab_api.auth.access import require_job_access
from occiplab_api.dependencies import get_current_user
from occiplab_api.realtime.hub import stream_events
from occiplab_api.realtime.publisher import job_events_key, user_updates_key
from occiplab_api.realtime.streams import id_key
from occiplab_api.realtime.user_events import for_user

router = APIRouter(prefix="/api/v1", tags=["Realtime"])

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"}
LEVEL_ORDER = {"debug": 0, "info": 1, "warning": 2, "error": 3}
MAX_PAGE = 500


def _realtime(request: Request):
    container = request.app.state.container
    if container.events is None or container.realtime_hub is None:
        raise HTTPException(status_code=503, detail="Live updates are not enabled.")
    return container


def _valid_id(value: str | None) -> str | None:
    if value is None or value == "":
        return None
    try:
        id_key(value)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid event id.") from None
    return value


def _sse(container, request: Request, key: str, after: str | None) -> StreamingResponse:
    t = get_tunables()
    body = stream_events(
        container.realtime_hub, container.events.backend, key, after,
        catchup_max=t.realtime_catchup_max, heartbeat_seconds=t.realtime_heartbeat_seconds,
        # In sign-in mode the stream ends when the token does; local no-auth mode has no expiry.
        expires_at=bearer_token_exp_seconds(request.headers.get("authorization")),
    )
    return StreamingResponse(body, media_type="text/event-stream", headers=SSE_HEADERS)


@router.get("/jobs/{job_id}/events", operation_id="events_stream", summary="Live events for one job (SSE)")
async def job_events(
    job_id: str,
    request: Request,
    after: Annotated[str | None, Query(description="Resume after this event id (also the Last-Event-ID header).")] = None,
    job: TrackingJob = Depends(require_job_access),
    user: User = Depends(get_current_user),
) -> StreamingResponse:
    """Server-sent events for the job: logs, progress and status from every scope.

    Send ``Last-Event-ID`` (or ``after``) to resume: you receive exactly the
    events you missed, then live ones. Without either you only get new events.
    A ``gap`` event means some events were skipped; fetch that range from
    ``/logs``.
    """
    container = _realtime(request)
    resume = _valid_id(request.headers.get("last-event-id") or after)
    return _sse(container, request, job_events_key(container.events.key_prefix, job_id), resume)


@router.get("/me/job-updates", operation_id="jobUpdates_stream", summary="Live card updates for my jobs (SSE)")
async def my_job_updates(
    request: Request,
    after: Annotated[str | None, Query()] = None,
    user: User = Depends(get_current_user),
) -> StreamingResponse:
    container = _realtime(request)
    resume = _valid_id(request.headers.get("last-event-id") or after)
    return _sse(container, request, user_updates_key(container.events.key_prefix, user.user_id), resume)


class LogPage(CamelModel):
    items: list[dict[str, Any]]
    next_cursor: str | None = None   # newest id returned: pass as ``after`` for newer events
    prev_cursor: str | None = None   # oldest id returned: pass as ``before`` for older events
    has_older: bool = False
    source: str = "live"


def _repeats_previous(event: dict[str, Any], last_seen: dict[str, Any]) -> bool:
    """True when this line says what the previous line of its kind said (a retry or a repeated heartbeat).

    Progress lines are compared with the previous progress line and the rest with the previous other line, so a
    progress tick between two identical "model ready" lines does not hide the repeat.
    """
    percent = (event.get("data") or {}).get("percent")
    if event.get("type") == "progress" or str(event.get("event") or "").endswith(".progress"):
        if isinstance(percent, (int, float)) and not isinstance(percent, bool):
            # Lines written before the publisher kept the percent rising: a lower percent in one attempt is dropped.
            mark = (event.get("attemptId"), event.get("scope"))
            if last_seen.get("high", {}).get(mark, -1.0) > percent:
                return True
            last_seen.setdefault("high", {})[mark] = float(percent)
    slot = "progress" if event.get("type") == "progress" else "line"
    key = (event.get("event"), event.get("message"), json.dumps(event.get("data"), sort_keys=True, default=str))
    repeated = last_seen.get(slot) == key
    last_seen[slot] = key
    return repeated


@router.get("/jobs/{job_id}/logs", response_model=LogPage, operation_id="logs_list",
            summary="History of a job's events")
async def job_logs(
    job_id: str,
    request: Request,
    after: str | None = None,
    before: str | None = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = 200,
    min_level: Annotated[str, Query(alias="minLevel")] = "info",
    scopes: str | None = None,
    job: TrackingJob = Depends(require_job_access),
    user: User = Depends(get_current_user),
) -> LogPage:
    """A page of events, oldest first. With neither cursor: the latest ``limit``."""
    container = _realtime(request)
    if after and before:
        raise HTTPException(status_code=400, detail="Use either after or before, not both.")
    if min_level not in LEVEL_ORDER:
        raise HTTPException(status_code=400, detail="minLevel must be debug, info, warning or error.")
    wanted_scopes = {s for s in (scopes or "").split(",") if s}
    key = job_events_key(container.events.key_prefix, job_id)
    backend = container.events.backend

    floor = LEVEL_ORDER[min_level]

    def keep(event: dict[str, Any]) -> bool:
        if LEVEL_ORDER.get(event.get("level", "info"), 1) < floor:
            return False
        return not wanted_scopes or event.get("scope") in wanted_scopes

    after_id, before_id = _valid_id(after), _valid_id(before)
    try:
        if after_id:
            rows = await backend.range_after(key, after_id, limit)
        else:
            rows = await backend.range_before(key, before_id, limit)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail="Live updates are unavailable.") from exc

    items: list[dict[str, Any]] = []
    last_seen: dict[str, Any] = {}   # the previous progress line and the previous other line, to collapse repeats
    for stream_id, fields in rows:
        try:
            event = json.loads(fields.get("d", "{}"))
        except json.JSONDecodeError:
            continue
        event["id"] = stream_id
        event = for_user(event)   # old lines are shown as the gate would have let them through
        if event is not None and keep(event) and not _repeats_previous(event, last_seen):
            items.append(event)

    oldest_in_stream = await backend.first_id(key)
    first_returned = rows[0][0] if rows else None
    has_older = bool(
        first_returned and oldest_in_stream and id_key(first_returned) > id_key(oldest_in_stream)
    )
    source = "live"
    archive = container.services.get("log_archive")
    if archive is not None and not rows:
        # Redis no longer has this range (expired or trimmed): use the copy in Blob Storage.
        try:
            rows = await archive.read(job.user_id, job_id, after=after_id, before=before_id, limit=limit)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=503, detail="History is unavailable.") from exc
        if rows:
            source = "archive"
            last_seen = {}
            for stream_id, event in rows:
                shown = for_user(event)
                if shown is not None and keep(shown) and not _repeats_previous(shown, last_seen):
                    items.append(shown)
            first_returned = rows[0][0]
            first_archived = await archive.first_id(job.user_id, job_id)
            has_older = bool(first_archived and id_key(first_returned) > id_key(first_archived))
    return LogPage(
        items=items,
        next_cursor=rows[-1][0] if rows else None,
        prev_cursor=first_returned,
        has_older=has_older,
        source=source,
    )
