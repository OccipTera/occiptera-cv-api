"""Route-level authorisation: who may touch a job (plan 08 §3.3).

``require_job_access`` is a FastAPI dependency. A router (or route) that carries
it cannot forget the ownership check: the request is refused with 404 before the
handler runs, whether the job is missing or belongs to someone else. A test walks
every ``/api/v1`` route and fails if one with a ``{job_id}`` lacks it.
"""

from __future__ import annotations

from fastapi import Depends, HTTPException, Request

from cvf_core.domain.models import User
from foundry_api.audit import audit
from foundry_api.auth.ownership import ensure_job_owner, ensure_run_owner
from foundry_api.dependencies import get_current_user


async def require_job_access(job_id: str, request: Request, user: User = Depends(get_current_user)):
    """Return the job when the caller owns it; 404 otherwise."""
    return await ensure_job_owner(user, job_id, request)


async def require_run_access(run_id: str, request: Request, user: User = Depends(get_current_user)):
    """A training run belongs to its job's owner (or, once the job is gone, to the owner of the dataset): 404 for anyone else."""
    return await ensure_run_owner(user, run_id, request)


async def require_dataset_access(dataset_id: str, request: Request, user: User = Depends(get_current_user)):
    """Return the dataset record when the caller owns it; 404 otherwise (missing and foreign look the same)."""
    datasets = request.app.state.container.services["datasets"]
    dataset = await datasets.get(dataset_id)
    if dataset is None or not datasets.owned_by(dataset, user):
        audit("access.denied", user=user.user_id, dataset=dataset_id, found=dataset is not None)
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return dataset


async def require_video_access(job_id: str, request: Request):
    """The video route: the owner's sign-in, or (for the ``<video>`` element, which cannot send a token) a signed ticket.

    The route verifies the ticket itself. A ticket is only ever issued after an ownership check and is bound to one job and
    one video, so a request carrying a valid one is allowed to read that video; with a sign-in the ownership check applies as usual.
    """
    user = getattr(request.state, "user", None)
    if user is not None:
        return await ensure_job_owner(user, job_id, request)
    job = await request.app.state.container.services["job"].get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="No video for this job.")
    return job


__all__ = ["require_dataset_access", "require_job_access", "require_run_access", "require_video_access"]
