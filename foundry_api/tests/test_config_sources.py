"""The API's settings come from a profile file or the settings store, with the process environment on top."""

import pytest

from cvf_core.settings import reset_settings_sources
from cvf_core.settings.source import StoreItem, apply_settings_sources
from foundry_api.config import load_settings

AZURITE_KEY = "Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw=="
TABLES = f"DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;AccountKey={AZURITE_KEY};TableEndpoint=http://127.0.0.1:10002/devstoreaccount1;"
BLOBS = f"DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;AccountKey={AZURITE_KEY};BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1;"
NAMES = (
    "CVF_PROFILE", "CVF_CONFIG_DIR", "CVF_CONFIG_OVERLAYS", "APP_CONFIG_ENDPOINT", "APP_CONFIG_LABEL", "CVF_SETTINGS_LOADED",
    "STORAGE_MIGRATIONS_ENABLED", "AZURE_STORAGE_CONNECTION_STRING", "AZURE_BLOB_CONNECTION_STRING", "AZURE_TABLE_ACCOUNT_URL",
    "AZURE_BLOB_ACCOUNT_URL", "AZURE_TABLE_AUTH_MODE", "AZURE_BLOB_AUTH_MODE", "AUTH_MODE", "AUTH_REQUIRE_PRODUCTION", "CORS_ORIGINS",
    "WORKER_MODE",
)


@pytest.fixture()
def clean_env(monkeypatch):
    for name in NAMES:
        monkeypatch.delenv(name, raising=False)
    reset_settings_sources()
    yield monkeypatch
    reset_settings_sources()


def profile(tmp_path, *lines):
    (tmp_path / "local.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tmp_path


def test_migrations_are_on_unless_a_setting_turns_them_off(clean_env):
    clean_env.setenv("AZURE_STORAGE_CONNECTION_STRING", TABLES)
    clean_env.setenv("AZURE_BLOB_CONNECTION_STRING", BLOBS)
    assert load_settings().storage_migrations_enabled is True


def test_a_profile_file_supplies_settings_the_environment_does_not_set(clean_env, tmp_path):
    folder = profile(
        tmp_path, "STORAGE_MIGRATIONS_ENABLED: false", "AUTH_MODE: disabled", "CORS_ORIGINS: http://localhost:5173",
        f"AZURE_STORAGE_CONNECTION_STRING: '{TABLES}'", f"AZURE_BLOB_CONNECTION_STRING: '{BLOBS}'",
    )
    clean_env.setenv("CVF_PROFILE", "local")
    clean_env.setenv("CVF_CONFIG_DIR", str(folder))
    clean_env.setenv("CORS_ORIGINS", "http://localhost:9999")  # the environment wins
    settings = load_settings()
    assert settings.storage_migrations_enabled is False
    assert settings.auth.mode == "disabled"
    assert settings.cors_origins == ("http://localhost:9999",)


def test_a_profile_cannot_carry_a_real_secret(clean_env, tmp_path):
    folder = profile(tmp_path, "WORKER_SHARED_SECRET: not-for-a-file")
    clean_env.setenv("CVF_PROFILE", "local")
    clean_env.setenv("CVF_CONFIG_DIR", str(folder))
    with pytest.raises(ValueError, match="WORKER_SHARED_SECRET"):
        load_settings()


def test_a_store_value_reaches_the_settings_and_the_profile_overrides_it(clean_env, tmp_path):
    folder = profile(tmp_path, "AUTH_MODE: disabled")
    clean_env.setenv("CVF_PROFILE", "local")
    clean_env.setenv("CVF_CONFIG_DIR", str(folder))
    clean_env.setenv("APP_CONFIG_ENDPOINT", "https://example.azconfig.io")
    clean_env.setenv("APP_CONFIG_LABEL", "dev")
    clean_env.setenv("AZURE_STORAGE_CONNECTION_STRING", TABLES)
    clean_env.setenv("AZURE_BLOB_CONNECTION_STRING", BLOBS)
    items = [StoreItem("AUTH_MODE", "oidc"), StoreItem("CORS_ORIGINS", "http://localhost:5173,https://app.example.net")]
    apply_settings_sources(reader=lambda endpoint, label: items)
    settings = load_settings()
    assert settings.auth.mode == "disabled"  # profile over store
    assert settings.cors_origins == ("http://localhost:5173", "https://app.example.net")  # store value, nothing else set it
