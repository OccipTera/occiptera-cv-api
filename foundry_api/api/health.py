"""Unauthenticated liveness / readiness probes (plan 05 §3)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Health"])


@router.get("/health/live", operation_id="health_live", summary="Liveness probe")
async def live() -> dict[str, str]:
    """The process is up. Does not touch dependencies."""
    return {"status": "ok"}


@router.get("/health/ready", operation_id="health_ready", summary="Readiness probe")
async def ready(request: Request):
    """Ready when the table and blob stores were reachable at startup.

    The answer is public (load balancers call it), so it says ready or not (plus the event-loop lag the benchmarks read); which dependency is down goes to the log.
    """
    state = request.app.state
    table_ok = bool(getattr(state, "table_store_healthy", False))
    blob_ok = bool(getattr(state, "blob_store_healthy", False))
    healthy = table_ok and blob_ok
    if not healthy:
        logger.warning("Not ready: tables=%s blob=%s", table_ok, blob_ok)
    body: dict = {"status": "ok" if healthy else "degraded"}
    probe = getattr(state, "loop_lag", None)
    if probe is not None:
        body["eventLoopLag"] = probe.summary()
    return JSONResponse(status_code=200 if healthy else 503, content=body)
