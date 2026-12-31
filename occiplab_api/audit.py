"""Audit events: who did something sensitive, and what was refused.

Each event is one structured log line on the ``occiplab.audit`` logger. Fields are
opaque identifiers only (internal user id, job id, video id, a reason code): no
names, e-mail addresses, tokens or file names. Operators route the logger to a
separate sink; the call never raises, so auditing can't break a request.

Events: ``auth.signup`` (first sign-in), ``auth.signin`` (a returning user, at most
once per hour), ``auth.suspended`` (a suspended account tried to use the API),
``access.denied`` (a job the caller doesn't own, or that doesn't exist),
``job.deleted``, ``upload.rejected``. Machines add ``compute.machine_paired``, ``compute.machine_removed``,
``compute.run_assigned`` and ``compute.connector_rejected`` (a bad or revoked credential, or a scope violation): opaque
ids and a reason code only, never a credential, token or link. Model exports add ``model_export.started``, ``.completed``,
``.failed`` and ``.downloaded``: the user, run and export ids, the format, the placement and the outcome. Model evaluations add
``model_evaluation.started``, ``.completed``, ``.failed``, ``.cancelled`` and ``.review_opened``: the user, model run, evaluation
and version ids, the split, the placement and the outcome. Trying a model adds ``model_prediction.started``, ``.completed``, ``.failed``,
``.cancelled``, ``.opened``, ``.downloaded`` and ``.deleted``: the user, model run and prediction ids, the source (image or video), the
download format, the placement and the outcome; never a file name, a link or a picture's content. Comparing finished training runs adds
``training_comparison.opened`` (a user opened a comparison, once per user, dataset, version and sorted run ids within five minutes) and
``training_run.completed`` (a run finished for the first time): the user, the run, dataset, version, task and family ids only.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("occiplab.audit")

AUDIT_EVENTS = frozenset({
    "auth.signup", "auth.signin", "auth.suspended", "access.denied", "job.deleted", "upload.rejected",
    "compute.machine_paired", "compute.machine_removed", "compute.run_assigned", "compute.connector_rejected",
    "model_export.started", "model_export.completed", "model_export.failed", "model_export.downloaded",
    "model_evaluation.started", "model_evaluation.completed", "model_evaluation.failed", "model_evaluation.cancelled",
    "model_evaluation.opened", "model_evaluation.review_opened", "model.published",
    "model_prediction.started", "model_prediction.completed", "model_prediction.failed", "model_prediction.cancelled",
    "model_prediction.opened", "model_prediction.downloaded", "model_prediction.deleted",
    "training_comparison.opened", "training_run.completed",
})


def audit(event: str, **fields: Any) -> None:
    """Record ``event`` with its ids. ``None`` fields are left out."""
    try:
        clean = {k: v for k, v in fields.items() if v is not None}
        detail = " ".join(f"{k}={v}" for k, v in clean.items())
        logger.info("audit %s %s", event, detail, extra={"audit_event": event, "audit_fields": clean})
    except Exception:  # noqa: BLE001 - auditing must never break the request
        logger.debug("could not write audit event %s", event, exc_info=True)


__all__ = ["AUDIT_EVENTS", "audit"]
