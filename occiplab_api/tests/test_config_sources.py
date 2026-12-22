"""The API's settings come from its appsettings.json, then the settings store, with the process environment on top."""

import json
from pathlib import Path

import pytest

import occiplab_api
from cvf_core.settings import reset_settings_sources
from cvf_core.settings.source import StoreItem, apply_settings_sources, read_defaults
from occiplab_api.config import load_settings

AZURITE_KEY = "Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw=="
CONNECTION = f"DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;AccountKey={AZURITE_KEY};BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1;TableEndpoint=http://127.0.0.1:10002/devstoreaccount1;"
NAMES = (
    "CVF_SETTINGS_FILE", "CVF_SETTINGS_LOADED", "APP_CONFIG_ENDPOINT", "APP_CONFIG_LABEL", "STORAGE_MIGRATIONS_ENABLED",
    "AZURE_STORAGE_CONNECTION_STRING", "AZURE_BLOB_CONNECTION_STRING", "AZURE_TABLE_ACCOUNT_URL", "AZURE_BLOB_ACCOUNT_URL",
    "AZURE_TABLE_AUTH_MODE", "AZURE_BLOB_AUTH_MODE", "AUTH_MODE", "AUTH_REQUIRE_PRODUCTION", "CORS_ORIGINS", "WORKER_MODE",
)


@pytest.fixture()
def clean_env(monkeypatch):
    for name in NAMES:
        monkeypatch.delenv(name, raising=False)
    reset_settings_sources()
    yield monkeypatch
    reset_settings_sources()
    monkeypatch.setenv("CVF_SETTINGS_LOADED", "1")  # what conftest sets for every other test


def write(tmp_path, settings):
    path = tmp_path / "appsettings.json"
    path.write_text(json.dumps({"settings": settings}), encoding="utf-8")
    return path


def test_the_committed_defaults_file_is_valid_and_is_the_one_the_package_registers():
    path = Path(occiplab_api.__file__).parent / "appsettings.json"
    settings = read_defaults(path)
    assert 'register_service(Path(__file__).parent / "appsettings.json", "api")' in Path(occiplab_api.__file__).read_text(encoding="utf-8")
    assert settings["AUTH_MODE"] == "disabled"
    # Emulator values only: the file runs on a bare machine with Azurite and no sign-in.
    assert settings["AZURE_BLOB_ACCOUNT_URL"].startswith("http://127.0.0.1")


def test_the_defaults_file_alone_is_enough_to_load_the_settings(clean_env, tmp_path):
    path = write(tmp_path, {"AZURE_STORAGE_CONNECTION_STRING": CONNECTION, "AZURE_BLOB_CONNECTION_STRING": CONNECTION,
                            "AUTH_MODE": "disabled", "STORAGE_MIGRATIONS_ENABLED": False})
    clean_env.setenv("CVF_SETTINGS_FILE", str(path))
    settings = load_settings()
    assert settings.storage_migrations_enabled is False
    assert settings.auth.mode == "disabled"


def test_the_environment_wins_over_the_file(clean_env, tmp_path):
    path = write(tmp_path, {"AZURE_STORAGE_CONNECTION_STRING": CONNECTION, "AZURE_BLOB_CONNECTION_STRING": CONNECTION,
                            "CORS_ORIGINS": "http://localhost:5173"})
    clean_env.setenv("CVF_SETTINGS_FILE", str(path))
    clean_env.setenv("CORS_ORIGINS", "http://localhost:9999")
    assert load_settings().cors_origins == ("http://localhost:9999",)


def test_the_store_wins_over_the_file_and_the_environment_wins_over_the_store(clean_env, tmp_path):
    path = write(tmp_path, {"AZURE_STORAGE_CONNECTION_STRING": CONNECTION, "AZURE_BLOB_CONNECTION_STRING": CONNECTION,
                            "AUTH_MODE": "disabled", "CORS_ORIGINS": "http://localhost:5173"})
    clean_env.setenv("CVF_SETTINGS_FILE", str(path))
    clean_env.setenv("APP_CONFIG_ENDPOINT", "https://example.azconfig.io")
    clean_env.setenv("APP_CONFIG_LABEL", "api")
    clean_env.setenv("APP_CONFIG_CACHE_SECONDS", "0")
    clean_env.setenv("CORS_ORIGINS", "http://localhost:9999")
    items = [StoreItem("AUTH_MODE", "disabled"), StoreItem("CORS_ORIGINS", "https://app.example.net"), StoreItem("API_DOCS_ENABLED", "true")]
    apply_settings_sources(reader=lambda endpoint, label: items if label == "api" else [])
    settings = load_settings()
    assert settings.docs_enabled is True  # only the store has it
    assert settings.cors_origins == ("http://localhost:9999",)  # the environment beats the store


def test_a_secret_cannot_sit_in_the_file(clean_env, tmp_path):
    path = write(tmp_path, {"WORKER_SHARED_SECRET": "not-for-a-file"})
    clean_env.setenv("CVF_SETTINGS_FILE", str(path))
    with pytest.raises(ValueError, match="WORKER_SHARED_SECRET"):
        load_settings()
