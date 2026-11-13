"""Client-safe error messages and helpers (plan 01 S8).

Rule: an HTTP response, a live log event, or a persisted run error shown to
the user never carries raw exception text, stack traces, filesystem paths,
storage endpoints, or emulator/deployment hints. The full detail is logged
server-side (with a correlation id where useful) instead.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from pydantic import ValidationError

STORAGE_UNAVAILABLE = "Storage is temporarily unavailable. Please retry shortly."
INTERNAL_ERROR = "An unexpected error occurred. Please retry; contact support if it persists."
TRACKING_FAILED = "Tracking failed. Check the job's logs and retry; contact support if it persists."
QUALITY_CHECK_FAILED = "The quality check could not be completed. Please retry."
REANCHOR_FAILED = "The re-anchor could not be completed. Please adjust the box and retry."
TRAINING_FAILED = "Training failed. Please retry; contact support if it persists."


# Known worker failure signatures -> (substring, safe actionable message).
_TRAINING_ERROR_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("out of memory", "Training ran out of GPU memory. Reduce the batch size or image size and retry."),
    ("timed out", "Training timed out. Retry with fewer epochs or a smaller image size."),
)


def classify_training_error(raw: object) -> str:
    """Map a raw worker error to a safe, user-facing message.

    The raw text may hold paths or library internals, so only a fixed set of
    known categories is surfaced; anything else becomes the generic message.
    """
    text = str(raw or "").lower()
    for needle, message in _TRAINING_ERROR_CATEGORIES:
        if needle in text:
            return message
    return TRAINING_FAILED


def new_trace_id() -> str:
    """A short opaque id that links a client-visible error to server logs."""
    return uuid.uuid4().hex[:16]


def validation_summary(exc: ValidationError, limit: int = 5) -> str:
    """Summarize a pydantic ``ValidationError`` without echoing input values.

    ``str(exc)`` includes the rejected input and pydantic doc URLs; this
    keeps only the field location and the message, e.g.
    ``"objects.0.initial_bbox: Field required"``.
    """
    parts: list[str] = []
    for err in exc.errors(include_url=False, include_input=False)[:limit]:
        loc = ".".join(str(p) for p in err.get("loc", ()) if p != "__root__")
        msg = str(err.get("msg", "invalid value"))
        parts.append(f"{loc}: {msg}" if loc else msg)
    extra = len(exc.errors()) - limit
    if extra > 0:
        parts.append(f"(+{extra} more)")
    return "; ".join(parts) or "invalid payload"


def payload_error(exc: BaseException) -> str:
    """A client-safe reason for a malformed request payload.

    A ``KeyError`` names the missing field (useful, and the caller sent the
    payload); any other parser error is reduced to a generic reason so no
    interpreter internals (``int() argument must be…``) leak.
    """
    if isinstance(exc, KeyError) and exc.args:
        return f"missing field {str(exc.args[0])!r}"
    return "malformed field value"


def log_exception(logger: logging.Logger, message: str, **context: Any) -> str:
    """Log ``message`` with the active exception and return a trace id."""
    trace_id = new_trace_id()
    ctx = " ".join(f"{k}={v}" for k, v in context.items())
    logger.exception("%s [traceId=%s] %s", message, trace_id, ctx)
    return trace_id


__all__ = [
    "INTERNAL_ERROR",
    "QUALITY_CHECK_FAILED",
    "REANCHOR_FAILED",
    "STORAGE_UNAVAILABLE",
    "TRACKING_FAILED",
    "TRAINING_FAILED",
    "classify_training_error",
    "log_exception",
    "new_trace_id",
    "payload_error",
    "validation_summary",
]
