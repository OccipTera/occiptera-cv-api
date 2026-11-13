"""FastAPI dependency providers for the service layer.

These read the app-wide container off ``request.app.state.container`` (built
at startup in ``main.py``). Both ``main.py`` and the route modules import
from here — keeping the providers in a leaf module avoids the circular import
that would arise if the routes imported them from ``main``.
"""

from __future__ import annotations

from fastapi import HTTPException, Request


def get_container(request: Request):
    return request.app.state.container


async def get_current_user(request: Request):
    """Return the authenticated user for the request (the security boundary).

    The actual authentication happens ONCE in the auth pipeline
    (``foundry_api.auth.pipeline.AuthPipelineMiddleware``), which runs before
    every protected route and stores the resolved user on
    ``request.state.user``. This dependency is a plain read of that state —
    the user always comes from the token, never from the client.

    Raises 401 when the pipeline did not resolve a user (defensive: a
    protected route reached without the pipeline, e.g. a direct TestClient
    call against a bare app).
    """
    user = getattr(request.state, "user", None)
    if user is None:
        raise HTTPException(status_code=401, detail="Unauthorized")
    return user


def get_job_service(request: Request):
    return request.app.state.container.services["job"]


def get_objects_service(request: Request):
    return request.app.state.container.services["objects"]


def get_classes_service(request: Request):
    return request.app.state.container.services["classes"]


def get_steps_service(request: Request):
    return request.app.state.container.services["steps"]


def get_tracking_service(request: Request):
    return request.app.state.container.services["tracking"]


def get_quality_service(request: Request):
    return request.app.state.container.services["quality"]


def get_review_service(request: Request):
    return request.app.state.container.services["review"]


def get_training_service(request: Request):
    return request.app.state.container.services["training"]


def get_dataset_service(request: Request):
    return request.app.state.container.services["dataset"]


def get_video_service(request: Request):
    return request.app.state.container.services["video"]


def get_user_service(request: Request):
    return request.app.state.container.services["user"]


def get_log_retrieval_service(request: Request):
    """The historical log retrieval service (plan CENTRALIZED-LOGGING-PLAN.md).

    Raises 503 when the archive repository / blob client are unavailable
    (e.g. a degraded boot) so the caller gets a clear service-unavailable
    rather than a KeyError.
    """
    service = request.app.state.container.services.get("log_retrieval")
    if service is None:
        raise HTTPException(status_code=503, detail="Log archive storage is unavailable")
    return service


__all__ = [
    "get_container",
    "get_current_user",
    "get_job_service",
    "get_objects_service",
    "get_classes_service",
    "get_steps_service",
    "get_tracking_service",
    "get_quality_service",
    "get_review_service",
    "get_training_service",
    "get_dataset_service",
    "get_video_service",
    "get_user_service",
    "get_log_retrieval_service",
]
