"""Job-ownership guard — foundry_api adapter.

The pure :func:`user_owns_job` predicate moved to :mod:`auth_core.ownership`
(plan CENTRALIZED-LOGGING-PLAN.md — service split) so the Log Gateway
authorizes subscriptions with the same rule. This module keeps the
request-scoped helpers (``ensure_job_owner`` / ``job_ids_for_user``), which
depend on the Tracking API's ``JobService`` and container.
"""

from __future__ import annotations

from fastapi import HTTPException, Request

from auth_core.ownership import user_owns_job  # noqa: F401  (re-export)
from foundry_api.audit import audit
from foundry_api.models import User


def _disabled_mode(request: Request) -> bool:
    return request.app.state.container.settings.auth.mode == "disabled"


async def ensure_job_owner(user: User, job_id: str, request: Request):
    """Return the job if it belongs to ``user``; raise 404 otherwise.

    The job is resolved via ``JobService`` (the table is the source of
    truth). A missing job and a foreign job are indistinguishable to the
    caller (both 404) by design. See :func:`user_owns_job` for the
    unowned-job rule.
    """
    job_service = request.app.state.container.services["job"]
    job = await job_service.get_job(job_id)
    if job is None or not user_owns_job(user, job, _disabled_mode(request)):
        audit("access.denied", user=user.user_id, job=job_id, found=job is not None)
        raise HTTPException(status_code=404, detail="Job not found")
    return job


def ensure_legacy_access(request: Request) -> None:
    """Gate a job-less (legacy) resource: allowed in ``disabled`` mode only.

    Legacy uploads/datasets predate ownership and carry no owner, so they
    follow the same rule as unowned (``user_id == 0``) jobs: visible to the
    single dev user in ``disabled`` mode, invisible (404) to everyone in
    ``oidc`` mode. Never "skip the check because there is no job row".
    """
    if not _disabled_mode(request):
        raise HTTPException(status_code=404, detail="Not found")


async def job_ids_for_user(user: User, request: Request) -> set[str]:
    """The set of job ids owned by ``user`` (for list-endpoint filtering).

    Used by endpoints that scope a non-job table (videos, training runs)
    through its ``jobId`` reference: the owner is derived via the job, so no
    other table carries a user column. Unowned jobs are included in
    ``disabled`` mode only (same rule as :func:`user_owns_job`).
    """
    job_service = request.app.state.container.services["job"]
    jobs = await job_service.list_jobs()
    disabled = _disabled_mode(request)
    return {
        job.job_id
        for job in jobs
        if user_owns_job(user, job, disabled)
    }


__all__ = ["ensure_job_owner", "ensure_legacy_access", "job_ids_for_user", "user_owns_job"]
