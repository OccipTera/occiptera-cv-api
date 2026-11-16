"""Unauthenticated liveness / readiness probes (plan 05 §3)."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

router = APIRouter(tags=["Health"])


@router.get("/health/live", operation_id="health_live", summary="Liveness probe")
async def live() -> dict[str, str]:
    """The process is up. Does not touch dependencies."""
    return {"status": "ok"}


@router.get("/health/ready", operation_id="health_ready", summary="Readiness probe")
async def ready(request: Request):
    """Ready when the table and blob stores were reachable at startup."""
    state = request.app.state
    table_ok = bool(getattr(state, "table_store_healthy", False))
    blob_ok = bool(getattr(state, "blob_store_healthy", False))
    body = {"status": "ok" if table_ok and blob_ok else "degraded", "tables": table_ok, "blob": blob_ok}
    probe = getattr(state, "loop_lag", None)
    if probe is not None:
        body["eventLoopLag"] = probe.summary()
    return JSONResponse(status_code=200 if table_ok and blob_ok else 503, content=body)
