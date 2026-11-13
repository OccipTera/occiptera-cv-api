"""Historical log retrieval routes (plan CENTRALIZED-LOGGING-PLAN.md §3.10).

Read-only, owner-scoped access to a job's archived logs:

- ``GET /api/logs/jobs/{job_id}`` — ULID-cursor-paginated event stream
  (``?cursor=&limit=&level=&service=``). The cursor is an ``event_id``
  (strictly greater-than), so the historical/live handoff is gap-free and
  duplicate-free.
- ``GET /api/logs/jobs/{job_id}/archives`` — the archive index for a job
  (for UI "load older logs" paging).

Both are authenticated + ownership-checked like every other job route: a job
id alone grants nothing. The live stream is the Log Gateway's WS endpoint
(this service owns only the persisted history).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from foundry_api.auth.ownership import ensure_job_owner
from foundry_api.blob.client import BlobStorageError
from foundry_api.dependencies import (
    get_current_user,
    get_log_retrieval_service,
)
from foundry_api.models import User

router = APIRouter()


@router.get("/api/logs/jobs/{job_id}")
async def get_job_logs(
    job_id: str,
    request: Request,
    user: User = Depends(get_current_user),
    retrieval=Depends(get_log_retrieval_service),
    cursor: str | None = Query(default=None, description="ULID event_id; return events after this"),
    limit: int = Query(default=200, ge=1, le=1000),
    level: str | None = Query(default=None, description="Exact level filter (INFO/WARNING/ERROR)"),
    service: str | None = Query(default=None, description="Producer service filter"),
):
    """Return up to ``limit`` archived events with ``event_id > cursor``."""
    await ensure_job_owner(user, job_id, request)
    try:
        return await retrieval.fetch_events(
            job_id, cursor=cursor, limit=limit, level=level, service=service
        )
    except BlobStorageError as exc:
        raise HTTPException(
            status_code=503, detail="Log archive storage is unavailable"
        ) from exc


@router.get("/api/logs/jobs/{job_id}/archives")
async def get_job_log_archives(
    job_id: str,
    request: Request,
    user: User = Depends(get_current_user),
    retrieval=Depends(get_log_retrieval_service),
):
    """The archive index for a job (oldest first) — for UI paging."""
    await ensure_job_owner(user, job_id, request)
    try:
        return {"jobId": job_id, "archives": await retrieval.list_archives(job_id)}
    except BlobStorageError as exc:
        raise HTTPException(
            status_code=503, detail="Log archive storage is unavailable"
        ) from exc


__all__ = ["router"]
