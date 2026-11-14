"""Tests for the auth routes + claim validation (plan AUTH-USER-MANAGEMENT-PLAN.md).

Covers the public ``/api/auth/mode`` endpoint, the authenticated ``/me`` and
profile routes, the 401/403 paths, and the OIDC end-session URL construction
(unit-level, no network — JWKS is stubbed).
"""

from fastapi.testclient import TestClient

from foundry_api.config import AuthSettings


# ---------------------------------------------------------------------------
# /api/auth/mode (public)
# ---------------------------------------------------------------------------

def test_auth_mode_returns_disabled(fake_container):
    with TestClient(_app_for(fake_container)) as client:
        resp = client.get("/api/auth/mode")
    assert resp.status_code == 200
    assert resp.json() == {"mode": "disabled"}


def _app_for(container):
    """Build a fresh FastAPI app wired to the given (fake) container.

    Mirrors production: the auth pipeline middleware runs before the routes
    (``get_current_user`` is a plain read of ``request.state.user``).
    """
    from fastapi import FastAPI
    from foundry_api.auth.pipeline import AuthPipelineMiddleware
    from foundry_api.routes.auth import router as auth_router

    app = FastAPI()
    app.state.container = container
    app.add_middleware(AuthPipelineMiddleware)
    app.include_router(auth_router)
    return app


# ---------------------------------------------------------------------------
# /api/auth/me + profile (authenticated)
# ---------------------------------------------------------------------------

def test_me_returns_dev_user_in_disabled_mode(fake_container):
    app = _app_for(fake_container)
    with TestClient(app) as client:
        resp = client.get("/api/auth/me")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "active"
    assert body["user_id"] >= 1000
    # The dev identity is used.
    assert fake_container.user_identity_repo.get("local-dev", "local-dev") is not None


def test_me_is_stable_across_requests(fake_container):
    app = _app_for(fake_container)
    with TestClient(app) as client:
        first = client.get("/api/auth/me").json()
        second = client.get("/api/auth/me").json()
    assert first["user_id"] == second["user_id"]


def test_update_profile(fake_container):
    app = _app_for(fake_container)
    with TestClient(app) as client:
        user_id = client.get("/api/auth/me").json()["user_id"]
        resp = client.put(
            "/api/auth/profile", json={"display_name": "Renamed Dev"}
        )
    assert resp.status_code == 200
    assert resp.json()["display_name"] == "Renamed Dev"


def test_update_profile_rejects_blank(fake_container):
    app = _app_for(fake_container)
    with TestClient(app) as client:
        client.get("/api/auth/me")
        resp = client.put("/api/auth/profile", json={"display_name": "   "})
    # The service raises ValueError -> FastAPI maps unexpected errors to 500,
    # but the Pydantic min_length=1 rejects it first with 422.
    assert resp.status_code == 422


def test_logout_returns_null_in_disabled_mode(fake_container):
    app = _app_for(fake_container)
    with TestClient(app) as client:
        resp = client.post("/api/auth/logout")
    assert resp.status_code == 200
    assert resp.json() == {"end_session_url": None}


def test_logout_end_session_url_strips_v2_0():
    """The end-session URL is ``{tenant-base}/oauth2/v2.0/logout`` — the issuer
    minus its trailing ``/v2.0`` (no doubled path segment)."""
    from foundry_api.auth.claims import end_session_url

    assert end_session_url("https://login.microsoftonline.com/t/v2.0") == (
        "https://login.microsoftonline.com/t/oauth2/v2.0/logout"
    )


def test_logout_end_session_url_uses_jwks_host_override():
    """For External ID tenants the end-session endpoint is served from the
    custom-domain host — the same override the JWKS fetch uses."""
    from foundry_api.auth.claims import end_session_url

    assert end_session_url(
        "https://70e32804.ciamlogin.com/70e32804/v2.0",
        jwks_host_override="https://custom.ciamlogin.com",
    ) == "https://custom.ciamlogin.com/70e32804/oauth2/v2.0/logout"


# ---------------------------------------------------------------------------
# 401 / 403 paths (mode = oidc, no valid token)
# ---------------------------------------------------------------------------

def _oidc_settings():
    return AuthSettings(
        mode="oidc",
        issuers=("https://login.microsoftonline.com/t/v2.0",),
        client_id="client-123",
        dev_user="local-dev",
        require_production=False,
        jwks_host_override="",
    )


def _use_oidc_mode(container, monkeypatch):
    """Point the (non-frozen) container at oidc-mode settings for a test."""
    import dataclasses

    new_settings = dataclasses.replace(container.settings, auth=_oidc_settings())
    monkeypatch.setattr(container, "settings", new_settings)


def test_me_401_without_token_in_oidc_mode(fake_container, monkeypatch):
    _use_oidc_mode(fake_container, monkeypatch)
    app = _app_for(fake_container)
    with TestClient(app) as client:
        resp = client.get("/api/auth/me")
    assert resp.status_code == 401


def test_me_401_with_malformed_bearer(fake_container, monkeypatch):
    _use_oidc_mode(fake_container, monkeypatch)
    app = _app_for(fake_container)
    with TestClient(app) as client:
        resp = client.get(
            "/api/auth/me", headers={"Authorization": "Bearer not.a.jwt"}
        )
    assert resp.status_code == 401


def test_me_403_for_suspended_user(fake_container, monkeypatch):
    # In disabled mode we get the dev user; suspend it, then /me must 403.
    app = _app_for(fake_container)
    with TestClient(app) as client:
        user_id = client.get("/api/auth/me").json()["user_id"]
        # Suspend via the service directly.
        import asyncio

        asyncio.run(
            fake_container.services["user"].set_status(user_id, "suspended")
        )
        resp = client.get("/api/auth/me")
    assert resp.status_code == 403
