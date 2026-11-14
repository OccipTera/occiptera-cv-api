"""Authentication & user-management routes (plan AUTH-USER-MANAGEMENT-PLAN.md).

- ``GET /api/auth/mode``   — public; tells the frontend which auth mode is
  active so it can gate the UI (plan §2.3). In ``disabled`` mode the frontend
  skips the sign-in screen entirely.
- ``GET /api/auth/me``     — the authenticated user (the "who am I" endpoint).
- ``GET/PUT /api/auth/profile`` — read / update permitted profile fields.
- ``POST /api/auth/logout`` — end the session (OIDC mode returns the Entra
  end-session URL for the frontend to redirect to).

Every route except ``/mode`` requires a valid identity (``get_current_user``).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, field_validator

from foundry_api.config.container import Container
from foundry_api.dependencies import get_container, get_current_user
from foundry_api.models import User

router = APIRouter()


class AuthMode(BaseModel):
    mode: str


class PublicUser(BaseModel):
    """The safe user projection (no internal timestamps like last login)."""

    user_id: int
    display_name: str
    email: str | None = None
    status: str
    created_at: str | None = None


def _public(user: User) -> PublicUser:
    return PublicUser(**user.to_public_dict())


class ProfileUpdate(BaseModel):
    display_name: str = Field(min_length=1, max_length=200)

    @field_validator("display_name")
    @classmethod
    def _strip_name(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("display_name must not be blank")
        return stripped


class LogoutResponse(BaseModel):
    # In OIDC mode the frontend redirects here to clear the Entra session.
    # In disabled mode this is null (no IdP session to clear).
    end_session_url: str | None = None


@router.get("/api/auth/mode", response_model=AuthMode)
async def auth_mode(container: Container = Depends(get_container)) -> AuthMode:
    """Return the active auth mode (public — used to gate the frontend)."""
    return AuthMode(mode=container.settings.auth.mode)


@router.get("/api/auth/me", response_model=PublicUser)
async def me(user: User = Depends(get_current_user)) -> PublicUser:
    """Return the authenticated user (public fields only)."""
    return _public(user)


@router.get("/api/auth/profile", response_model=PublicUser)
async def get_profile(user: User = Depends(get_current_user)) -> PublicUser:
    """Return the authenticated user's profile (public fields only)."""
    return _public(user)


@router.put("/api/auth/profile", response_model=PublicUser)
async def update_profile(
    body: ProfileUpdate,
    user: User = Depends(get_current_user),
    container: Container = Depends(get_container),
) -> PublicUser:
    """Update the permitted profile fields (display name)."""
    updated = await container.services["user"].update_profile(
        user.user_id, display_name=body.display_name
    )
    return _public(updated)


@router.post("/api/auth/logout", response_model=LogoutResponse)
async def logout(
    user: User = Depends(get_current_user),
    container: Container = Depends(get_container),
) -> LogoutResponse:
    """End the application session.

    The backend holds no server-side session state (identity is per-request),
    so logout is primarily a frontend concern. In OIDC mode we return the
    Entra ``end_session_endpoint`` so the frontend can clear the IdP session.
    """
    if container.settings.auth.mode == "oidc" and container.settings.auth.issuers:
        from foundry_api.auth.claims import end_session_url

        auth = container.settings.auth
        return LogoutResponse(
            end_session_url=end_session_url(auth.issuers[0], auth.jwks_host_override)
        )
    return LogoutResponse(end_session_url=None)
