"""AUTH_REQUIRE_PRODUCTION guard + auth config loading (Stage 4).

The guard is the production bypass protection: a deployment that
sets ``AUTH_REQUIRE_PRODUCTION=true`` must refuse to boot in ``disabled`` mode,
so a misconfigured environment cannot silently run with authentication off.
"""

import pytest

from occiplab_api.config import load_settings

_ISSUER = "https://login.microsoftonline.com/t/v2.0"
_CLIENT = "client-123"


def _clear_auth_env(monkeypatch):
    for var in (
        "AUTH_MODE",
        "AUTH_ISSUERS",
        "AUTH_CLIENT_ID",
        "AUTH_JWKS_HOST_OVERRIDE",
        "AUTH_DEV_USER",
        "AUTH_REQUIRE_PRODUCTION",
    ):
        monkeypatch.delenv(var, raising=False)


def test_require_production_refuses_disabled_mode(monkeypatch):
    """AUTH_REQUIRE_PRODUCTION=true + AUTH_MODE=disabled must not boot."""
    _clear_auth_env(monkeypatch)
    monkeypatch.setenv("AUTH_MODE", "disabled")
    monkeypatch.setenv("AUTH_REQUIRE_PRODUCTION", "true")
    with pytest.raises(ValueError, match="AUTH_MODE=disabled"):
        load_settings()


def test_require_production_accepts_oidc(monkeypatch):
    """AUTH_REQUIRE_PRODUCTION=true is fine in oidc mode (a real auth mode)."""
    _clear_auth_env(monkeypatch)
    monkeypatch.setenv("AUTH_MODE", "oidc")
    monkeypatch.setenv("AUTH_ISSUERS", _ISSUER)
    monkeypatch.setenv("AUTH_CLIENT_ID", _CLIENT)
    monkeypatch.setenv("AUTH_REQUIRE_PRODUCTION", "true")
    # The other production guards (managed identity, exact CORS origins) have their own tests.
    for var in ("AZURE_STORAGE_CONNECTION_STRING", "AZURE_BLOB_CONNECTION_STRING", "AZURE_TABLE_AUTH_MODE",
                "AZURE_BLOB_AUTH_MODE", "API_DOCS_ENABLED"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AZURE_TABLE_ACCOUNT_URL", "https://cvfprod.table.core.windows.net")
    monkeypatch.setenv("AZURE_BLOB_ACCOUNT_URL", "https://cvfprod.blob.core.windows.net")
    monkeypatch.setenv("CORS_ORIGINS", "https://app.example.com")
    monkeypatch.setenv("VIDEO_TICKET_SECRET", "v" * 32)
    settings = load_settings()
    assert settings.auth.mode == "oidc"
    assert settings.auth.require_production is True


def test_require_production_defaults_false(monkeypatch):
    """Without the env var, require_production is False (local dev default)."""
    _clear_auth_env(monkeypatch)
    settings = load_settings()
    assert settings.auth.require_production is False
    assert settings.auth.mode == "disabled"


def test_oidc_requires_issuer_and_client(monkeypatch):
    """oidc without an issuer + client id refuses to boot (not open)."""
    _clear_auth_env(monkeypatch)
    monkeypatch.setenv("AUTH_MODE", "oidc")
    with pytest.raises(ValueError, match="requires AUTH_ISSUERS and AUTH_CLIENT_ID"):
        load_settings()


def test_jwks_host_override_loaded_from_env(monkeypatch):
    """AUTH_JWKS_HOST_OVERRIDE is loaded and stripped (External ID tenants)."""
    _clear_auth_env(monkeypatch)
    monkeypatch.setenv("AUTH_MODE", "oidc")
    monkeypatch.setenv("AUTH_ISSUERS", _ISSUER)
    monkeypatch.setenv("AUTH_CLIENT_ID", _CLIENT)
    monkeypatch.setenv("AUTH_JWKS_HOST_OVERRIDE", "  https://custom.ciamlogin.com  ")
    settings = load_settings()
    assert settings.auth.jwks_host_override == "https://custom.ciamlogin.com"


@pytest.mark.parametrize("bad", ["latest", "0.6.0-dev", "\uff10.6.0", "1.2.3.4.5", "9" * 40])
def test_an_unparseable_connector_minimum_version_refuses_to_boot(monkeypatch, bad):
    _clear_auth_env(monkeypatch)
    monkeypatch.setenv("CONNECTOR_MIN_VERSION", bad)
    with pytest.raises(ValueError, match="CONNECTOR_MIN_VERSION"):
        load_settings()


def test_a_dotted_connector_minimum_version_loads(monkeypatch):
    _clear_auth_env(monkeypatch)
    monkeypatch.setenv("CONNECTOR_MIN_VERSION", "0.7.1")
    assert load_settings().connector_min_version == "0.7.1"
