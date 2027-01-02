"""RFC 9457 ``application/problem+json`` error responses.

Every error body keeps the legacy ``detail`` string (the client reads it) and
adds ``type``, ``title``, ``status``, ``code`` and ``traceId``. Exception text
is never echoed: only messages raised deliberately as ``HTTPException`` detail
strings (written for the client) are passed through.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from occiplab_api.errors import INTERNAL_ERROR, new_trace_id

logger = logging.getLogger(__name__)

PROBLEM_MEDIA_TYPE = "application/problem+json"


# Stable machine-readable codes for the errors clients act on, matched on the status and
# a phrase in the message (lower case). First match wins, so specific phrases come first.
# Anything not listed gets ``http.<status>``. docs/api.md lists these.
CODE_RULES: tuple[tuple[int, str, str, str], ...] = (
    (409, "tracking has not finished", "quality.tracking_incomplete", "The quality check needs a tracking run that finished."),
    (404, "job not found", "job.not_found", "The job does not exist or is not yours."),
    (404, "run not found", "run.not_found", "The run does not exist or is not yours."),
    (404, "training run", "run.not_found", "The run does not exist or is not yours."),
    (404, "re-anchor operation", "reanchor.not_found", "The re-anchor operation is unknown for this job."),
    (404, "folder not found", "dataset.folder_not_found", "That dataset folder does not exist."),
    (404, "file not found", "dataset.file_not_found", "That dataset file does not exist."),
    (404, "dataset not found", "dataset.not_found", "The dataset does not exist or is not yours."),
    # Re-anchor causes (POST /jobs/{id}/reanchors): each has its own code.
    # Specific phrases first — they also contain "dataset" / "object".
    (404, "tracked dataset", "reanchor.no_dataset", "The job has no tracked dataset to re-anchor from."),
    (404, "is not part of this job", "reanchor.object_not_found", "An object in the request is not part of the job."),
    (409, "tracking a new object", "reanchor.machine_not_ready", "A new object can be tracked in the cloud, or on a machine with the latest tracking bundle."),
    (404, "dataset", "dataset.not_found", "The job has no dataset (yet)."),
    (404, "frame table", "video.frame_table_missing", "There is no frame table for the job's video (yet)."),
    (404, "no video", "video.not_found", "The job has no video."),
    (409, "playback copy", "video.playback_not_ready", "The playback copy of this video is not ready yet."),
    (404, "object", "object.not_found", "An object in the request is not part of the job."),
    (404, "issue", "quality.issue_not_found", "A flagged frame in the request does not exist."),
    (422, "job name must be", "job.bad_name", "A job's name must be 1 to 80 characters."),
    (400, "publish to", "version.bad_target", "That dataset cannot be published to."),
    (409, "publishing is blocked", "version.blocked", "Something has to be fixed before this job can be published."),
    (409, "this version is used by", "version.in_use", "A model or another output uses this version."),
    (404, "version not found", "version.not_found", "The version does not exist for this job."),
    (404, "export not found", "export.not_found", "The export does not exist for this run or is not yours."),
    (409, "cannot be exported", "export.unsupported", "This model family cannot be exported to that format."),
    (404, "evaluation not found", "evaluation.not_found", "The evaluation does not exist for this version or is not yours."),
    (404, "model not found", "model.not_found", "The model does not exist or is not yours."),
    (409, "cannot be evaluated yet", "evaluation.unsupported", "This model cannot be evaluated yet."),
    (409, "already running", "run.already_running", "A run of this kind is already in progress."),
    (409, "already in progress", "run.already_running", "A run of this kind is already in progress."),
    (409, "training run", "job.training_active", "A training run is still using the job."),
    (409, "job is running", "job.running", "The job is running; stop it first."),
    (412, "", "precondition.failed", "The resource changed since you read it; reload and retry."),
    (413, "", "file.too_large", "The file is too large to preview."),
    (415, "", "file.unsupported_type", "That kind of file cannot be previewed."),
    (428, "", "precondition.required", "Send If-Match with the ETag you last read."),
    (429, "", "limit.reached", "You are over a rate or concurrency limit."),
    (400, "cursor", "request.invalid_cursor", "The page cursor is not valid."),
    (400, "include", "request.invalid_include", "An include value is not recognised."),
    (422, "upload a video", "run.no_video", "Tracking needs a video."),
    (422, "at least one object", "run.no_objects", "Tracking needs at least one object."),
    (502, "queued", "run.queue_failed", "The run could not be queued."),
    # The device pin on a start request: each refusal has its own code.
    (404, "device not found", "compute.device_not_found", "The device does not exist on that machine."),
    (409, "device turned off", "compute.device_disabled", "The device was turned off on the machine."),
    (409, "device busy", "compute.device_busy", "The device is busy; try another or wait."),
    (422, "device too small", "compute.device_too_small", "The device does not have the memory this workload needs."),
    (422, "target not allowed", "compute.target_not_allowed", "This kind of run cannot go to that place."),
    (404, "machine not found", "compute.machine_not_found", "The machine does not exist or is not yours."),
    (409, "no machines are paired", "compute.no_machines", "You have no machine paired yet."),
    (409, "retarget conflict", "compute.retarget_conflict", "The run was picked up on the machine before it could move."),
    (400, "pairing code", "connector.pairing_code_invalid", "The pairing code is wrong, used or expired."),
    (401, "connector revoked", "connector.revoked", "This machine was removed; pair it again."),
    (426, "update required", "connector.update_required", "Update the connector."),
    (404, "connector not found", "connector.not_found", "The machine does not exist."),
    (403, "worker.artifact_scope", "worker.artifact_scope", "The run asked for a blob outside what it may read or write."),
    (401, "run token", "worker.run_token_invalid", "The run token is invalid, expired or the run has ended."),
    (403, "run token scope", "worker.run_token_scope", "The run token does not cover this run."),
    (413, "too large for the api", "dataset.too_large", "The dataset is larger than the API may open (staging byte or file cap)."),
    (503, "dispatch", "dispatch.unavailable", "Work queues are not configured."),
    (503, "storage", "storage.unavailable", "Storage is temporarily unavailable."),
)


def code_for(status: int, detail: str) -> str | None:
    """The stable code for a deliberately raised error, if it has one."""
    text = detail.lower()
    for rule_status, phrase, code, _ in CODE_RULES:
        if rule_status == status and phrase in text:
            return code
    return None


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
    headers: Mapping[str, str] | None = None,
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
            body = problem_body(exc.status_code, detail, code=code_for(exc.status_code, detail), trace_id=trace_id)
            return JSONResponse(status_code=exc.status_code, content=body,
                                media_type=PROBLEM_MEDIA_TYPE, headers=exc.headers)
        return problem_response(exc.status_code, detail, code=code_for(exc.status_code, detail), headers=exc.headers)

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
