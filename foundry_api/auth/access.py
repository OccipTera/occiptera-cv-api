"""Route-level authorisation: who may touch a job (plan 08 §3.3).

``require_job_access`` is a FastAPI dependency. A router (or route) that carries
it cannot forget the ownership check: the request is refused with 404 before the
handler runs, whether the job is missing or belongs to someone else. A test walks
every ``/api/v1`` route and fails if one with a ``{job_id}`` lacks it.
"""

from __future__ import annotations

from fastapi import Depends, HTTPException, Request

from foundry_api.auth.ownership import ensure_job_owner
from foundry_api.dependencies import get_current_user
from foundry_api.models import User


async def require_job_access(job_id: str, request: Request, user: User = Depends(get_current_user)):
    """Return the job when the caller owns it; 404 otherwise."""
    return await ensure_job_owner(user, job_id, request)


async def require_run_access(run_id: str, request: Request, user: User = Depends(get_current_user)):
    """A training run belongs to its job's owner: 404 for anyone else (or an unknown run)."""
    job_id = await request.app.state.container.services["training"].get_run_job_id(run_id)
    if not job_id:
        raise HTTPException(status_code=404, detail="Training run not found.")
    return await ensure_job_owner(user, job_id, request)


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


__all__ = ["require_job_access", "require_run_access", "require_video_access"]
