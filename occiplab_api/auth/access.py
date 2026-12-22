"""Route-level authorisation: who may touch a job.

``require_job_access`` is a FastAPI dependency. A router (or route) that carries
it cannot forget the ownership check: the request is refused with 404 before the
handler runs, whether the job is missing or belongs to someone else. A test walks
every ``/api/v1`` route and fails if one with a ``{job_id}`` lacks it.
"""

from __future__ import annotations

from fastapi import Depends, HTTPException, Request

from cvf_core.domain.models import User
from occiplab_api.audit import audit
from occiplab_api.auth.ownership import ensure_job_owner, ensure_run_owner
from occiplab_api.auth.service import UserNotFoundError
from occiplab_api.dependencies import get_current_user
from occiplab_api.services import playback_ticket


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
    """The video route: a playback ticket (the ``<video>`` element cannot send a token), checked against ownership on every read.

    The ticket names the job, the video, the user it was issued to and a rendition. A valid signature is not enough: that user
    must still exist, be active and own the job, and the job must still have that video. Anything else is a 404, never a 403.
    The ticket is left on ``request.state.playback_ticket`` for the route. A signed-in request without a ticket has its ownership
    checked here and is then refused by the route, which serves only ticketed reads.
    """
    token = request.query_params.get("ticket")
    refused = HTTPException(status_code=404, detail="No video for this job.")
    if not token:
        user = getattr(request.state, "user", None)
        if user is None:
            raise refused
        return await ensure_job_owner(user, job_id, request)
    container = request.app.state.container
    ticket = playback_ticket.verify(container.settings.video_ticket_secret, token, job_id)
    if ticket is None:
        raise refused
    try:
        user = await container.services["user"].get(ticket.user_id)
    except UserNotFoundError as exc:
        raise refused from exc
    if not user.is_active:
        audit("access.denied", user=user.user_id, job=job_id, found=True)
        raise refused
    job = await ensure_job_owner(user, job_id, request)
    if job.video_file != ticket.video_file:
        raise refused
    request.state.playback_ticket = ticket
    return job


__all__ = ["require_dataset_access", "require_job_access", "require_run_access", "require_video_access"]
