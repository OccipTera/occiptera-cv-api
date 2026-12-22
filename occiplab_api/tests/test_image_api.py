"""The API image build files agree with the code they package."""

import re
from pathlib import Path

from cvf_core.settings.source import apply_settings_sources

BACKEND = Path(__file__).resolve().parents[2]


def _dockerfile() -> Path:
    # The repository root in both layouts: the monorepo's backend/Dockerfile.api and the API repository's Dockerfile.
    return BACKEND / "Dockerfile" if (BACKEND / "Dockerfile").is_file() else BACKEND / "Dockerfile.api"


def test_the_api_image_runs_as_an_unprivileged_user():
    text = _dockerfile().read_text(encoding="utf-8")
    users = re.findall(r"^USER (\S+)$", text, re.M)
    assert users and users[-1] != "root", "the API Dockerfile must end as a non-root user"


def test_the_api_image_installs_only_hashed_exact_versions():
    text = _dockerfile().read_text(encoding="utf-8")
    assert "pip install --require-hashes --no-deps -r /tmp/requirements_api.lock" in text
    body = (BACKEND / "requirements_api.lock").read_text(encoding="utf-8")
    entries = re.findall(r"^([A-Za-z0-9_.-]+)==([0-9A-Za-z.+!_-]+)", body, re.M)
    assert len(entries) > 20 and body.count("--hash=sha256:") >= len(entries)


def test_every_direct_pin_is_in_the_lock_at_the_same_version():
    locked = {name.lower().replace("_", "-"): version
              for name, version in re.findall(r"^([A-Za-z0-9_.-]+)==([0-9A-Za-z.+!_-]+)", (BACKEND / "requirements_api.lock").read_text(encoding="utf-8"), re.M)}
    pins = re.findall(r"^([A-Za-z0-9_.-]+)(?:\[[^\]]*\])?==([0-9A-Za-z.+!_-]+)", (BACKEND / "requirements_api.txt").read_text(encoding="utf-8"), re.M)
    assert pins
    for name, version in pins:
        assert locked.get(name.lower().replace("_", "-")) == version, f"{name}=={version} is not in requirements_api.lock; regenerate it"


# What main.bicep sets on the API app when the environment has no settings store (with example values).
CLOUD_ENV = {
    "CACHE_ENABLED": "true",
    "REDIS_HOST": "cache.example.com",
    "AZURE_TABLE_ACCOUNT_URL": "https://account.table.core.windows.net",
    "AZURE_BLOB_ACCOUNT_URL": "https://account.blob.core.windows.net",
    "AZURE_QUEUE_ACCOUNT_URL": "https://account.queue.core.windows.net",
    "REALTIME_ENABLED": "true",
    "CORS_ORIGINS": "https://app.example.com",
    "AUTH_MODE": "oidc",
    "API_DOCS_ENABLED": "false",
}


def _shipped_settings_file() -> Path:
    """What the build leaves at /opt/occiplab_api/appsettings.json, by the Dockerfile and .dockerignore."""
    copied = re.findall(r"^COPY\s+(\S+)\s+/opt/occiplab_api/appsettings\.json\s*$", _dockerfile().read_text(encoding="utf-8"), re.M)
    return BACKEND / copied[-1] if copied else BACKEND / "occiplab_api" / "appsettings.json"


def test_the_cloud_app_gets_no_emulator_setting_from_the_image():
    environ = dict(CLOUD_ENV)
    apply_settings_sources(environ, defaults_file=_shipped_settings_file())
    local = {key: value for key, value in environ.items()
             if any(mark in value for mark in ("127.0.0.1", "localhost", "devstoreaccount1"))}
    assert not local, f"the image's settings file gives the app local values: {sorted(local)}"
    assert not [key for key in environ if key.endswith("CONNECTION_STRING")]
    assert "connection_string" not in environ.values()


def test_the_developer_defaults_file_is_left_out_of_the_build():
    ignored = (BACKEND / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert "**/appsettings.json" in ignored
