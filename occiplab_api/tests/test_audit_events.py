"""Audit events: sensitive actions and refusals leave one structured line each."""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from cvf_core.domain.models import User
from occiplab_api.audit import AUDIT_EVENTS, audit
from occiplab_api.auth.ownership import ensure_job_owner


def _events(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == "occiplab.audit"]


def test_audit_writes_one_line_with_only_the_given_ids(caplog):
    caplog.set_level(logging.INFO, logger="occiplab.audit")
    audit("job.deleted", user=1001, job="2002", note=None)
    (record,) = _events(caplog)
    assert record.audit_event == "job.deleted"
    assert record.audit_fields == {"user": 1001, "job": "2002"}
    assert "user=1001" in record.getMessage() and "note" not in record.getMessage()


def test_every_event_name_is_documented():
    assert {
        "auth.signup", "auth.signin", "auth.suspended", "access.denied", "job.deleted", "upload.rejected",
        "compute.machine_paired", "compute.machine_removed", "compute.run_assigned", "compute.connector_rejected",
        "model_export.started", "model_export.completed", "model_export.failed", "model_export.downloaded",
        "model_evaluation.started", "model_evaluation.completed", "model_evaluation.failed", "model_evaluation.cancelled",
        "model_evaluation.opened", "model_evaluation.review_opened", "model.published",
        "model_prediction.started", "model_prediction.completed", "model_prediction.failed", "model_prediction.cancelled",
        "model_prediction.opened", "model_prediction.downloaded", "model_prediction.deleted",
        "training_comparison.opened", "training_run.completed",
    } == AUDIT_EVENTS


def test_audit_never_raises(monkeypatch):
    monkeypatch.setattr("occiplab_api.audit.logger", SimpleNamespace(info=lambda *a, **k: 1 / 0, debug=lambda *a, **k: None))
    audit("job.deleted", user=1)  # must not raise


def test_a_job_the_caller_does_not_own_is_audited_as_denied(caplog):
    caplog.set_level(logging.INFO, logger="occiplab.audit")
    other = SimpleNamespace(job_id="1001", user_id=7)

    class _Jobs:
        async def get_job(self, job_id):
            return other if job_id == "1001" else None

    container = SimpleNamespace(services={"job": _Jobs()}, settings=SimpleNamespace(auth=SimpleNamespace(mode="oidc")))
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(container=container)))
    caller = User(user_id=42, display_name="x", email=None, status="active", created_at="", updated_at="", last_login_at="")

    for job_id, found in (("1001", True), ("9999", False)):
        with pytest.raises(HTTPException) as err:
            asyncio.run(ensure_job_owner(caller, job_id, request))
        assert err.value.status_code == 404

    denied = _events(caplog)
    assert [r.audit_fields for r in denied] == [
        {"user": 42, "job": "1001", "found": True},
        {"user": 42, "job": "9999", "found": False},
    ]
