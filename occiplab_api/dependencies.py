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
    (``occiplab_api.auth.pipeline.AuthPipelineMiddleware``), which runs before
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


def get_tracking_service(request: Request):
    return request.app.state.container.services["tracking"]


def get_version_service(request: Request):
    return request.app.state.container.services["versions"]


def get_notification_service(request: Request):
    return request.app.state.container.services["notifications"]


def get_quality_service(request: Request):
    return request.app.state.container.services["quality"]


def get_review_service(request: Request):
    return request.app.state.container.services["review"]


def get_training_service(request: Request):
    return request.app.state.container.services["training"]


def get_package_service(request: Request):
    """The model package service, made on first use and kept on the container."""
    container = request.app.state.container
    service = container.services.get("model_package")
    if service is None:
        from occiplab_api.services.model_package import PackageService

        service = container.services["model_package"] = PackageService(container)
    return service


def get_model_export_service(request: Request):
    """The model export service, made on first use and kept on the container (it shares the package service's hash)."""
    from occiplab_api.services.model_export_service import service_for

    container = request.app.state.container
    return service_for(container, get_package_service(request))


def get_evaluation_service(request: Request):
    """The model evaluation service, made on first use and kept on the container (it shares the package service's hash)."""
    from occiplab_api.services.evaluation_service import service_for

    container = request.app.state.container
    return service_for(container, get_package_service(request))


def get_prediction_service(request: Request):
    """The try-a-model service, made on first use and kept on the container (it shares the package service's hash)."""
    from occiplab_api.services.prediction_service import service_for

    container = request.app.state.container
    return service_for(container, get_package_service(request))


def get_dataset_service(request: Request):
    return request.app.state.container.services["dataset"]


def get_video_service(request: Request):
    return request.app.state.container.services["video"]


def get_user_service(request: Request):
    return request.app.state.container.services["user"]


__all__ = [
    "get_container",
    "get_current_user",
    "get_job_service",
    "get_objects_service",
    "get_classes_service",
    "get_tracking_service",
    "get_quality_service",
    "get_version_service",
    "get_review_service",
    "get_training_service",
    "get_package_service",
    "get_model_export_service",
    "get_evaluation_service",
    "get_prediction_service",
    "get_dataset_service",
    "get_video_service",
    "get_user_service",
]
