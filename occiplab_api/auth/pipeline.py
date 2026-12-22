"""Authentication pipeline (mediator) — occiplab_api adapter.

The pipeline implementation moved to :mod:`cvf_core.auth.pipeline` for the
service split, so the Log Gateway runs the
exact same identity resolution. This module adapts the shared primitives to
the Tracking API's container:

- ``AuthPipelineMiddleware(app)`` — no-arg construction for
  ``app.add_middleware``; per request it reads the auth config and user
  resolver from ``request.app.state.container``.
- ``PUBLIC_ROUTES`` — the Tracking API's exempt paths.

The user resolver is the container's ``UserService.resolve_or_create``; its
``UserSuspendedError`` subclasses the shared
``cvf_core.auth.pipeline.UserSuspendedError`` so the 403 path works unchanged.

The WS log endpoints moved to the independent Log Gateway (which authenticates
via ``cvf_core.auth.pipeline.authenticate_websocket`` directly), so this module no
longer exposes a WebSocket resolver.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from cvf_core.auth.claims import InsufficientScopeError
from cvf_core.auth.pipeline import (
    UserSuspendedError,
)
from cvf_core.auth.pipeline import (
    resolve_headers_user as _shared_resolve_headers_user,
)
from cvf_core.domain.models import User
from occiplab_api.auth.service import (
    UserSuspendedError as _ServiceUserSuspendedError,  # noqa: F401  (re-export)
)

logger = logging.getLogger(__name__)

# Routes exempt from the 401 gate (everything else is protected).
# - ``/``, ``/frames/health``, ``/health/live``, ``/health/ready``: probes.
# - ``/api/auth/mode``: the frontend gates the sign-in screen on it.
# - ``/models`` and ``/training/models``: static model catalogs.
PUBLIC_ROUTES: frozenset[str] = frozenset(
    {
        "/",
        "/frames/health",
        "/health/live",
        "/health/ready",
        "/api/auth/mode",
        "/api/v1/auth/config",
        "/models",
        "/training/models",
    }
)


# The interactive docs are mounted only when ``Settings.docs_enabled`` (local
# dev by default); when they are not mounted these paths simply 404.
DOCS_ROUTES: frozenset[str] = frozenset(
    {"/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"}
)


# Worker-facing routes authenticate with their own credential
# (``api.internal.worker.require_worker``), not a user token.
INTERNAL_PREFIX = "/internal/v1/worker/"
# Connector-facing routes authenticate with the connector's own credential
# (``api.connector.auth.require_connector``), not a user token.
CONNECTOR_PREFIX = "/connector/v1/"


_TICKETED_VIDEO = re.compile(r"^/api/v1/jobs/([^/]+)/video$")


def ticketed_video_job_id(request: Any) -> str | None:
    """The job id when this is a video read that carries a playback ticket, else ``None``."""
    if request.method not in ("GET", "HEAD") or not request.query_params.get("ticket"):
        return None
    match = _TICKETED_VIDEO.match(request.url.path)
    return match.group(1) if match else None


def _is_ticketed_video(request: Any) -> bool:
    """A video read that carries a playback ticket. The ``<video>`` element cannot send a bearer token, so the ticket (signed, bound to
    one job, video and user, short-lived, issued only to the owner) is its credential; ``require_video_access`` verifies it and that
    the user still owns the job, and refuses anything else."""
    return ticketed_video_job_id(request) is not None


def _is_public(path: str) -> bool:
    return (
        path in PUBLIC_ROUTES
        or path in DOCS_ROUTES
        or path.startswith(INTERNAL_PREFIX)
        or path.startswith(CONNECTOR_PREFIX)
    )


def _container_auth_config(container: Any):
    """The container's auth settings as a shared ``AuthConfig``."""
    from occiplab_api.config import auth_config_from_settings

    return auth_config_from_settings(container.settings.auth)


def _container_user_resolver(container: Any):
    return container.services["user"].resolve_or_create


class AuthPipelineMiddleware(BaseHTTPMiddleware):
    """The mediator: authenticate every request before endpoint execution."""

    def __init__(self, app: Any) -> None:
        super().__init__(app)

    async def dispatch(self, request, call_next):
        if _is_public(request.url.path) or _is_ticketed_video(request):
            # Public route: no identity required. ``request.state.user`` is
            # left unset; ``get_current_user`` would 401 if a public route
            # ever tried to read it.
            return await call_next(request)

        try:
            user = await resolve_request_user(request)
        except UserSuspendedError:
            return JSONResponse(
                status_code=403,
                content={"detail": "Account suspended"},
            )
        except InsufficientScopeError:
            return JSONResponse(
                status_code=403,
                content={"detail": "Insufficient scope"},
            )
        if user is None:
            return JSONResponse(
                status_code=401,
                content={"detail": "Unauthorized"},
            )
        request.state.user = user
        request.state.user_id = user.user_id
        return await call_next(request)


async def resolve_request_user(request) -> User | None:
    """Resolve the caller for a request (the pipeline's core step 1+2).

    Returns the :class:`User`, or ``None`` when no valid identity is present
    (missing/invalid/expired token). A suspended account raises
    :class:`UserSuspendedError` (the caller maps it to 403).
    """
    container = request.app.state.container
    return await _shared_resolve_headers_user(
        dict(request.headers),
        lambda: _container_auth_config(container),
        _container_user_resolver(container),
    )


__all__ = [
    "AuthPipelineMiddleware",
    "PUBLIC_ROUTES",
    "UserSuspendedError",
    "resolve_request_user",
    "ticketed_video_job_id",
]
