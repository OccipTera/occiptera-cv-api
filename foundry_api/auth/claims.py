"""Identity-claim validation — re-exported from the shared ``cvf_core.auth``.

The implementation moved to :mod:`cvf_core.auth.claims` (plan
CENTRALIZED-LOGGING-PLAN.md — service split) so the Log Gateway validates
tokens with the same code. This module stays as a compatibility shim:

- Every public symbol is re-exported unchanged.
- The public functions accept EITHER an ``cvf_core.auth.AuthConfig`` OR the
  legacy ``foundry_api.config.AuthSettings`` (mapped automatically), so
  existing call sites and tests keep working untouched.
- The module is re-exported wholesale (``from cvf_core.auth.claims import *``)
  so private helpers (``_fetch_jwks`` / ``_JWKS_CACHE`` / ...) and
  monkeypatching in tests resolve to the real implementation.
"""

from __future__ import annotations

from typing import Any

from cvf_core.auth.claims import (
    _JWKS_CACHE,  # noqa: F401  (shared JWKS cache — same object as cvf_core.auth)
    AuthConfig,
    IdentityValidationError,
    InsufficientScopeError,  # noqa: F401
    _apply_jwks_host_override,  # noqa: F401  (test hook)
    _fetch_jwks,  # noqa: F401  (test hook)
    _fetch_jwks_sync,  # noqa: F401  (test hook)
    end_session_url,  # noqa: F401  (no settings arg; re-export as-is)
)
from cvf_core.auth.claims import (
    bearer_token_exp_seconds as _bearer_token_exp_seconds,
)
from cvf_core.auth.claims import (
    extract_identity as _extract_identity,
)
from cvf_core.auth.claims import (
    validate_bearer as _validate_bearer,
)
from cvf_core.auth.claims import (
    validate_worker_bearer as _validate_worker_bearer,
)


def _as_auth_config(settings: Any) -> AuthConfig:
    """Accept an ``AuthConfig`` or a legacy ``AuthSettings``."""
    if isinstance(settings, AuthConfig):
        return settings
    return AuthConfig(
        mode=settings.mode,
        issuers=tuple(settings.issuers),
        client_id=settings.client_id,
        dev_user=settings.dev_user,
        jwks_host_override=settings.jwks_host_override,
        api_audience=getattr(settings, "api_audience", ""),
        required_scope=getattr(settings, "required_scope", "access_as_user"),
        accept_id_token=getattr(settings, "accept_id_token", False),
        jwks_min_refresh_seconds=getattr(settings, "jwks_min_refresh_seconds", 300),
        clock_skew_seconds=getattr(settings, "clock_skew_seconds", 60),
    )


async def validate_bearer(
    authorization_header: str | None, settings: Any
):
    return await _validate_bearer(authorization_header, _as_auth_config(settings))


async def validate_worker_bearer(authorization_header: str | None, settings: Any) -> dict[str, Any]:
    return await _validate_worker_bearer(authorization_header, _as_auth_config(settings))


async def extract_identity(
    request_headers: dict[str, str], settings: Any
):
    return await _extract_identity(request_headers, _as_auth_config(settings))


def bearer_token_exp_seconds(authorization_header: str | None) -> float | None:
    return _bearer_token_exp_seconds(authorization_header)


__all__ = [
    "AuthConfig",
    "IdentityValidationError",
    "extract_identity",
    "validate_bearer",
    "validate_worker_bearer",
    "end_session_url",
    "bearer_token_exp_seconds",
]
