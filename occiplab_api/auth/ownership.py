"""Job-ownership guard — occiplab_api adapter.

The pure :func:`user_owns_job` predicate moved to :mod:`cvf_core.auth.ownership`
for the service split, so the Log Gateway
authorizes subscriptions with the same rule. This module keeps the
request-scoped helpers (``ensure_job_owner`` / ``job_ids_for_user``), which
depend on the Tracking API's ``JobService`` and container.
"""

from __future__ import annotations

from fastapi import HTTPException, Request

from cvf_core.auth.ownership import user_owns_job  # noqa: F401  (re-export)
from cvf_core.domain.models import User
from occiplab_api.audit import audit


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


async def published_source_job_ids(container, user: User) -> set[str]:
    """Job ids that the user's datasets name as sources, including jobs that were deleted with their data kept.

    A training run or export of a kept version still carries its old job id, and nothing else says who owns it. Takes the
    container so a service without a request (a claim-time check) shares the rule.
    """
    datasets = container.services.get("datasets")
    if datasets is None:
        return set()
    return {job_id for d in await datasets.list_for_user(user) for job_id in d["sourceJobIds"]}


async def published_job_ids_for_user(user: User, request: Request) -> set[str]:
    """:func:`published_source_job_ids` for the request's container."""
    return await published_source_job_ids(request.app.state.container, user)


async def user_owns_job_id(container, user: User, job_id: str) -> bool:
    """True when the user owns the job, or (the job being gone) one of the user's datasets names it as a source."""
    job = await container.services["job"].get_job(job_id)
    if job is not None:
        return bool(user_owns_job(user, job, container.settings.auth.mode == "disabled"))
    return job_id in await published_source_job_ids(container, user)


async def ensure_run_numbers(user: User, request: Request) -> None:
    """Give the caller's training runs that have no number theirs (once; repeating changes nothing)."""
    container = request.app.state.container
    await container.services["training"].ensure_numbers(user.user_id, await published_job_ids_for_user(user, request))


async def ensure_run_owner(user: User, run_id: str, request: Request) -> str:
    """The training run's job id when the caller owns it (as the job's owner, or as the owner of a dataset that names the job).

    404 otherwise, with the same message for a missing and a foreign run.
    """
    job_id = await request.app.state.container.services["training"].get_run_job_id(run_id)
    if not job_id:
        raise HTTPException(status_code=404, detail="Training run not found.")
    if await request.app.state.container.services["job"].get_job(job_id) is not None:
        await ensure_job_owner(user, job_id, request)
        return job_id
    if job_id in await published_job_ids_for_user(user, request):
        return job_id
    audit("access.denied", user=user.user_id, job=job_id, found=False)
    raise HTTPException(status_code=404, detail="Training run not found.")


__all__ = [
    "ensure_job_owner", "ensure_run_owner", "job_ids_for_user", "published_job_ids_for_user",
    "published_source_job_ids", "user_owns_job", "user_owns_job_id",
]
