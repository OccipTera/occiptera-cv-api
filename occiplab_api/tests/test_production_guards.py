"""AUTH_REQUIRE_PRODUCTION refuses a development-grade setup."""

import pytest

from occiplab_api.config import load_settings

ACCOUNT = "https://cvfprod.table.core.windows.net"
BLOB = "https://cvfprod.blob.core.windows.net"


@pytest.fixture()
def prod_env(monkeypatch):
    """A configuration that satisfies every production guard."""
    for var in ("AZURE_STORAGE_CONNECTION_STRING", "AZURE_BLOB_CONNECTION_STRING", "AZURE_TABLE_AUTH_MODE",
                "AZURE_BLOB_AUTH_MODE", "WORKER_SHARED_SECRET", "API_DOCS_ENABLED", "COMPUTE_MACHINES_ENABLED"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AUTH_MODE", "oidc")
    monkeypatch.setenv("AUTH_ISSUERS", "https://login.microsoftonline.com/t/v2.0")
    monkeypatch.setenv("AUTH_CLIENT_ID", "client")
    monkeypatch.setenv("AUTH_REQUIRE_PRODUCTION", "true")
    monkeypatch.setenv("AZURE_TABLE_ACCOUNT_URL", ACCOUNT)
    monkeypatch.setenv("AZURE_BLOB_ACCOUNT_URL", BLOB)
    monkeypatch.setenv("CORS_ORIGINS", "https://app.example.com")
    monkeypatch.setenv("VIDEO_TICKET_SECRET", "v" * 32)
    return monkeypatch


def test_a_proper_production_setup_starts(prod_env):
    settings = load_settings()
    assert settings.storage.auth_mode == "managed_identity" and settings.blob.auth_mode == "managed_identity"


@pytest.mark.parametrize(
    "var,value,needle",
    [
        ("AZURE_STORAGE_CONNECTION_STRING", "UseDevelopmentStorage=true", "Tables connection"),
        ("AZURE_BLOB_CONNECTION_STRING", "UseDevelopmentStorage=true", "Blob connection"),
        ("CORS_ORIGINS", "*", "CORS_ORIGINS contains '*'"),
        ("CORS_ORIGINS", "https://app.example.com, *", "CORS_ORIGINS contains '*'"),
        ("WORKER_SHARED_SECRET", "short", "WORKER_SHARED_SECRET is shorter"),
        ("API_DOCS_ENABLED", "true", "API_DOCS_ENABLED"),
        ("AUTH_MODE", "disabled", "AUTH_MODE=disabled"),
    ],
)
def test_each_unsafe_setting_stops_startup_and_names_what_to_change(prod_env, var, value, needle):
    prod_env.setenv(var, value)
    with pytest.raises(ValueError) as error:
        load_settings()
    assert needle in str(error.value)


def test_all_problems_are_reported_together(prod_env):
    prod_env.setenv("CORS_ORIGINS", "*")
    prod_env.setenv("WORKER_SHARED_SECRET", "x")
    with pytest.raises(ValueError) as error:
        load_settings()
    assert "CORS_ORIGINS" in str(error.value) and "WORKER_SHARED_SECRET" in str(error.value)


@pytest.mark.parametrize(
    "secret,needle",
    [
        (None, "VIDEO_TICKET_SECRET is empty"),
        ("", "VIDEO_TICKET_SECRET is empty"),
        ("only-31-bytes-long-abcdefghijkl", "VIDEO_TICKET_SECRET is shorter than 32 bytes"),
    ],
)
def test_production_refuses_a_missing_or_short_video_ticket_secret(prod_env, secret, needle):
    if secret is None:
        prod_env.delenv("VIDEO_TICKET_SECRET")
    else:
        prod_env.setenv("VIDEO_TICKET_SECRET", secret)
    with pytest.raises(ValueError) as error:
        load_settings()
    assert needle in str(error.value)
    if secret:
        assert secret not in str(error.value)  # the message names the setting, never its value


def test_development_settings_are_untouched_without_the_flag(monkeypatch):
    monkeypatch.delenv("AUTH_REQUIRE_PRODUCTION", raising=False)
    monkeypatch.setenv("CORS_ORIGINS", "*")
    monkeypatch.delenv("VIDEO_TICKET_SECRET", raising=False)
    load_settings()  # no error: the guards apply only to production
