"""RFC 9457 ``application/problem+json`` error responses (plan 05).

Every error body keeps the legacy ``detail`` string (the client reads it) and
adds ``type``, ``title``, ``status``, ``code`` and ``traceId``. Exception text
is never echoed: only messages raised deliberately as ``HTTPException`` detail
strings (written for the client) are passed through.
"""

from __future__ import annotations

import logging
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from foundry_api.errors import INTERNAL_ERROR, new_trace_id

logger = logging.getLogger(__name__)

PROBLEM_MEDIA_TYPE = "application/problem+json"


def _title(status: int) -> str:
    try:
        return HTTPStatus(status).phrase
    except ValueError:
        return "Error"


def problem_body(
    status: int,
    detail: str,
    *,
    code: str | None = None,
    trace_id: str | None = None,
    errors: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "type": "about:blank",
        "title": _title(status),
        "status": status,
        "detail": detail,
        "code": code or f"http.{status}",
        "traceId": trace_id or new_trace_id(),
    }
    if errors:
        body["errors"] = errors
    return body


def problem_response(
    status: int,
    detail: str,
    *,
    code: str | None = None,
    errors: list[dict[str, Any]] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content=problem_body(status, detail, code=code, errors=errors),
        media_type=PROBLEM_MEDIA_TYPE,
        headers=headers,
    )


def _validation_errors(exc: RequestValidationError) -> list[dict[str, Any]]:
    # Location, message and error type only — never the submitted input value.
    return [
        {
            "loc": ".".join(str(part) for part in err.get("loc", ())),
            "message": str(err.get("msg", "Invalid value")),
            "type": str(err.get("type", "")),
        }
        for err in exc.errors()[:20]
    ]


def install_problem_handlers(app: FastAPI) -> None:
    @app.exception_handler(StarletteHTTPException)
    async def _http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else _title(exc.status_code)
        if exc.status_code >= 500:
            trace_id = new_trace_id()
            logger.error("HTTP %s on %s %s [traceId=%s]: %s", exc.status_code, request.method,
                         request.url.path, trace_id, detail)
            body = problem_body(exc.status_code, detail, trace_id=trace_id)
            return JSONResponse(status_code=exc.status_code, content=body,
                                media_type=PROBLEM_MEDIA_TYPE, headers=exc.headers)
        return problem_response(exc.status_code, detail, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return problem_response(
            422,
            "The request is invalid.",
            code="request.validation_failed",
            errors=_validation_errors(exc),
        )


def internal_error_response(trace_id: str) -> JSONResponse:
    """The catch-all 500 body (used by the unhandled-exception handler)."""
    return JSONResponse(
        status_code=500,
        content=problem_body(500, INTERNAL_ERROR, code="internal_error", trace_id=trace_id),
        media_type=PROBLEM_MEDIA_TYPE,
    )
