"""``/api/v1/me`` and ``/api/v1/auth/config`` — who is calling, and how to sign in.

Replaces ``/api/auth/me``, ``/api/auth/profile`` (the same thing twice),
``/api/auth/mode`` and ``POST /tracking/jobs/{id}/access``. Only public fields of
a user are ever returned.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response
from pydantic import Field, field_validator

from foundry_api.api.schemas import CamelModel, StrictRequest
from foundry_api.auth.access import require_job_access
from foundry_api.dependencies import get_current_user, get_job_service
from foundry_api.models import User

router = APIRouter(prefix="/api/v1", tags=["Me"])


class Me(CamelModel):
    user_id: int
    display_name: str
    email: str | None = None
    status: str
    created_at: str | None = None


class UpdateMe(StrictRequest):
    display_name: str = Field(min_length=1, max_length=200)

    @field_validator("display_name")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("display_name must not be blank")
        return stripped


class AuthConfig(CamelModel):
    """What a browser needs to sign in. Nothing here is secret."""

    mode: str
    authority: str | None = None
    client_id: str | None = None
    scopes: list[str] = Field(default_factory=list)


def _me(user: User) -> Me:
    return Me(**user.to_public_dict())


@router.get("/me", response_model=Me, operation_id="me_get", summary="The signed-in user")
async def get_me(user: User = Depends(get_current_user)) -> Me:
    return _me(user)


@router.patch("/me", response_model=Me, operation_id="me_update", summary="Change your display name")
async def update_me(body: UpdateMe, request: Request, user: User = Depends(get_current_user)) -> Me:
    updated = await request.app.state.container.services["user"].update_profile(
        user.user_id, display_name=body.display_name
    )
    return _me(updated)


@router.put("/me/recent-jobs/{job_id}", status_code=204, dependencies=[Depends(require_job_access)],
            operation_id="me_openJob", summary="Record that you opened a job")
async def open_job(job_id: str, request: Request, user: User = Depends(get_current_user)) -> Response:
    """Moves the job to the top of your recent list. Safe to repeat."""
    await get_job_service(request).mark_accessed(job_id)
    return Response(status_code=204)


@router.get("/auth/config", response_model=AuthConfig, response_model_exclude_none=True, operation_id="auth_config",
            summary="How to sign in (public)")
async def auth_config(request: Request) -> AuthConfig:
    """The sign-in mode and, when sign-in is on, the identity provider details the
    browser needs. Public, because the browser asks before it has a token."""
    auth = request.app.state.container.settings.auth
    if auth.mode != "oidc":
        return AuthConfig(mode=auth.mode)
    scope = auth.required_scope
    audience = (auth.api_audience or "").rstrip("/")
    return AuthConfig(
        mode=auth.mode,
        authority=auth.issuers[0] if auth.issuers else None,
        client_id=auth.client_id,
        scopes=[f"{audience}/{scope}" if audience else scope] if scope else [],
    )
