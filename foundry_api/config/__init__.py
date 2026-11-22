"""Centralized application settings.

Single source of truth for every tunable the API needs. Values are layered:

1. ``settings.json`` (committed defaults, **no secrets**) — the baseline.
2. Environment variables — override the file (12-factor: env wins).

The Azure Table connection string (which embeds the account key) is **never**
stored in the JSON file. It is read from the environment variable named by
``storage.accountKeyEnv`` (default ``AZURE_STORAGE_CONNECTION_STRING``).
Local emulator credentials must also be supplied through the environment.

``Settings`` is a frozen dataclass loaded once at startup and injected into
the dependency container — no module reads ``os.environ`` for these values
directly, so tests can build their own ``Settings`` with fakes.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from auth_core.claims import AuthConfig

_DEFAULT_SETTINGS_PATH = Path(__file__).parent / "settings.json"


def _load_json_defaults(path: Path) -> dict[str, Any]:
    """Read the committed defaults file (best-effort; missing -> empty)."""
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from None


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class StorageSettings:
    """Azure Table Storage connection + retry policy."""

    account_url: str
    account_key: str | None
    connection_string: str | None
    retry_max_attempts: int
    retry_backoff_seconds: float
    auth_mode: str = "connection_string"


@dataclass(frozen=True)
class BlobSettings:
    """Azure Blob Storage connection + container layout + staging knobs.

    The connection string (which embeds the account key) is **never** stored in
    the JSON file. It is read from the environment variable named by
    ``accountKeyEnv`` (default ``AZURE_BLOB_CONNECTION_STRING``). When that
    variable is absent the settings fall back to the Azurite development
    account key so local development works out of the box — the exact pattern
    of :class:`StorageSettings`.
    """

    account_url: str
    # Browser-reachable account URL used to mint presigned (SAS) URLs. Inside
    # Docker the API reaches the store via the internal host (e.g. ``azurite``),
    # but the browser must PUT to a host it can resolve (e.g. 127.0.0.1). The
    # SAS signature depends on the account *name* in the path, not the host, so
    # swapping the host keeps the URL valid. Defaults to ``account_url``.
    public_account_url: str
    account_key: str | None
    connection_string: str | None
    video_container: str
    dataset_container: str
    training_container: str
    # Centralized logging (plan CENTRALIZED-LOGGING-PLAN.md §3.9): the
    # container the Log Archiver writes compressed log segments to.
    logs_container: str
    signed_url_ttl_seconds: int
    staging_max_age_hours: int
    cors_origins: tuple[str, ...]
    retry_max_attempts: int
    retry_backoff_seconds: float
    auth_mode: str = "connection_string"
    # Frozen dataset versions (design contract section 5) live apart from the editable draft.
    dataset_version_container: str = "dataset-versions"


@dataclass(frozen=True)
class CacheSettings:
    """Redis cache (Stage 2). ``enabled=False`` keeps the NullCache no-op path."""

    enabled: bool
    host: str
    port: int
    db: int
    default_ttl_seconds: int
    # Azure Cache for Redis only accepts TLS (port 6380) and a key.
    ssl: bool = False
    password: str | None = None


@dataclass(frozen=True)
class AuthSettings:
    """Authentication mode + identity-provider configuration.

    ``mode``:
    - ``disabled``   — local dev default; the API runs as the fixed
      ``dev_user`` identity. No sign-in, no tokens.
    - ``oidc``       — frontend-driven OIDC (PKCE); the API validates the
      Bearer JWT against the issuer's JWKS.

    Secrets are never stored here: issuer/client id are not secrets and no
    client secret is needed (public-client PKCE).
    """

    mode: str
    # Allowed token issuers (comma-separated env). In ``disabled`` mode this
    # is unused; the dev identity uses the synthetic issuer ``local-dev``.
    issuers: tuple[str, ...]
    # Expected ``aud`` claim (the Entra application/client id).
    client_id: str
    # Fixed local dev identity used when mode == "disabled".
    dev_user: str
    # When True, the API refuses to start in ``disabled`` mode (production
    # deployments set this so a misconfigured env cannot run open).
    require_production: bool
    # Optional host override for the JWKS (signing-keys) fetch. Entra
    # **External ID** tenants sign tokens with the default-host issuer
    # (``{tenant}.ciamlogin.com``) but only serve the JWKS from the
    # custom-domain host (``{custom}.ciamlogin.com``); the default-host JWKS
    # endpoint 404s. When set, the JWKS fetch swaps the issuer's host for
    # this one (scheme + netloc only; the path and ``appid`` are preserved).
    # Empty for standard tenants (JWKS is served from the issuer host).
    jwks_host_override: str
    # API audience (Application ID URI) carried by access tokens.
    api_audience: str = ""
    required_scope: str = "access_as_user"
    # Transitional: accept the SPA's id_token as the bearer (plan 08).
    accept_id_token: bool = False
    jwks_min_refresh_seconds: int = 300
    clock_skew_seconds: int = 60


@dataclass(frozen=True)
class Settings:
    """The full application configuration (frozen, injected into the container)."""

    storage: StorageSettings
    blob: BlobSettings
    cache: CacheSettings
    auth: AuthSettings
    # Existing filesystem / network tunables folded in from env vars.
    upload_dir: str
    cors_origins: tuple[str, ...]
    max_video_upload_bytes: int
    # Serve the interactive OpenAPI docs (/docs, /redoc, /openapi.json).
    # Off by default outside local dev; refused when AUTH_REQUIRE_PRODUCTION.
    docs_enabled: bool = False
    # Bind address for ``python -m foundry_api.main`` and the background log archiver switch.
    host: str = "0.0.0.0"
    port: int = 8000
    # Durable dispatch (plan 03). Empty = dispatch disabled: the run endpoints
    # answer 503.
    queue_connection_string: str = ""
    queue_account_url: str = ""
    # Shared secret the workers present to /internal/v1/worker (local/dev; the
    # cloud uses the Worker app role instead). Empty disables the worker API.
    worker_shared_secret: str = ""
    # Live logs/progress over Redis Streams + SSE (plan 04). Uses the same
    # Redis as the cache (REDIS_HOST/PORT/DB). Off by default.
    realtime_enabled: bool = False
    # Where the realtime streams live: "redis" (default, needed for more than one API replica and to survive a restart) or
    # "memory" (this process only: one replica, events are lost on a restart; no Redis needed).
    realtime_backend: str = "redis"
    # HMAC secret for short-lived video playback tickets (Q26). Empty means a
    # per-process random secret (local dev; tickets do not survive a restart).
    video_ticket_secret: str = ""


def _check_production(storage, blob, cors_origins, worker_secret: str) -> None:
    """Refuse to start a production deployment with a development-grade setup.

    Runs only when ``AUTH_REQUIRE_PRODUCTION`` is set. Every message names the
    setting to change, so a failed start tells the operator exactly what to fix.
    """
    problems: list[str] = []
    if storage.auth_mode != "managed_identity":
        problems.append(
            f"the Tables connection uses {storage.auth_mode!r}; production must use managed identity "
            "(leave AZURE_STORAGE_CONNECTION_STRING unset and set AZURE_TABLE_ACCOUNT_URL to the real account)"
        )
    if blob.auth_mode != "managed_identity":
        problems.append(
            f"the Blob connection uses {blob.auth_mode!r}; production must use managed identity "
            "(leave AZURE_BLOB_CONNECTION_STRING unset and set the real blob account URL)"
        )
    if not cors_origins:
        problems.append("CORS_ORIGINS is empty; list the exact browser origins")
    elif any(origin.strip() == "*" for origin in cors_origins):
        problems.append("CORS_ORIGINS contains '*'; list the exact browser origins")
    if worker_secret and len(worker_secret) < 32:
        problems.append("WORKER_SHARED_SECRET is shorter than 32 characters")
    if problems:
        raise ValueError(
            "AUTH_REQUIRE_PRODUCTION is set but this configuration is not production-safe:\n  - "
            + "\n  - ".join(problems)
        )


def load_settings(path: Path | None = None) -> Settings:
    """Build the ``Settings`` object from the defaults file + environment."""
    defaults = _load_json_defaults(path or _DEFAULT_SETTINGS_PATH)
    storage_cfg = defaults.get("storage", {}) if isinstance(defaults, dict) else {}
    blob_cfg = defaults.get("blob", {}) if isinstance(defaults, dict) else {}
    cache_cfg = defaults.get("cache", {}) if isinstance(defaults, dict) else {}

    account_url = _env_str(
        "AZURE_TABLE_ACCOUNT_URL",
        str(storage_cfg.get("accountUrl", "http://127.0.0.1:10002/devstoreaccount1")),
    )
    key_env_name = str(storage_cfg.get("accountKeyEnv", "AZURE_STORAGE_CONNECTION_STRING"))

    # Real Azure endpoints use managed identity unless a connection string is
    # explicitly supplied. Local emulator credentials must come from env too.
    explicit_connection = os.environ.get(key_env_name)
    requested_table_auth = _env_str("AZURE_TABLE_AUTH_MODE", "").strip().lower()
    if requested_table_auth not in {
        "",
        "connection_string",
        "managed_identity",
        "disabled",
    }:
        raise ValueError(
            "AZURE_TABLE_AUTH_MODE must be 'connection_string', "
            "'managed_identity', or 'disabled'"
        )
    if requested_table_auth == "disabled":
        table_auth_mode = "disabled"
        connection_string = None
        account_key = None
    elif requested_table_auth == "managed_identity" or (
        not requested_table_auth and account_url.lower().startswith("https://")
        and not (explicit_connection and explicit_connection.strip())
    ):
        table_auth_mode = "managed_identity"
        connection_string = None
        account_key = None
    elif explicit_connection and explicit_connection.strip():
        table_auth_mode = "connection_string"
        connection_string = explicit_connection.strip()
        account_key = ""
    else:
        raise ValueError(
            f"Set {key_env_name} for local Table Storage or "
            "AZURE_TABLE_AUTH_MODE=managed_identity for Azure."
        )

    storage = StorageSettings(
        account_url=account_url,
        account_key=account_key,
        connection_string=connection_string,
        auth_mode=table_auth_mode,
        retry_max_attempts=_env_int(
            "AZURE_TABLE_RETRY_MAX_ATTEMPTS",
            int(storage_cfg.get("retryMaxAttempts", 3)),
        ),
        retry_backoff_seconds=float(
            _env_str(
                "AZURE_TABLE_RETRY_BACKOFF_SECONDS",
                str(storage_cfg.get("retryBackoffSeconds", 0.5)),
            )
        ),
    )

    blob_account_url = _env_str(
        "AZURE_BLOB_ACCOUNT_URL",
        str(blob_cfg.get("accountUrl", "http://127.0.0.1:10000/devstoreaccount1")),
    )
    blob_key_env = str(blob_cfg.get("accountKeyEnv", "AZURE_BLOB_CONNECTION_STRING"))
    explicit_blob_connection = os.environ.get(blob_key_env)
    requested_blob_auth = _env_str("AZURE_BLOB_AUTH_MODE", "").strip().lower()
    if requested_blob_auth not in {"", "connection_string", "managed_identity"}:
        raise ValueError(
            "AZURE_BLOB_AUTH_MODE must be 'connection_string' or 'managed_identity'"
        )
    if requested_blob_auth == "managed_identity" or (
        not requested_blob_auth and blob_account_url.lower().startswith("https://")
        and not (explicit_blob_connection and explicit_blob_connection.strip())
    ):
        blob_auth_mode = "managed_identity"
        blob_connection_string = None
        blob_account_key = None
    elif explicit_blob_connection and explicit_blob_connection.strip():
        blob_auth_mode = "connection_string"
        blob_connection_string = explicit_blob_connection.strip()
        blob_account_key = ""
    else:
        raise ValueError(
            f"Set {blob_key_env} for local Blob Storage or "
            "AZURE_BLOB_AUTH_MODE=managed_identity for Azure."
        )

    blob = BlobSettings(
        account_url=blob_account_url,
        # Browser-reachable URL for presigned uploads; defaults to the internal
        # account URL (correct for non-Docker / same-host setups).
        public_account_url=_env_str("BLOB_PUBLIC_ACCOUNT_URL", blob_account_url),
        account_key=blob_account_key,
        connection_string=blob_connection_string,
        auth_mode=blob_auth_mode,
        video_container=_env_str(
            "BLOB_VIDEO_CONTAINER",
            str(blob_cfg.get("videoContainer", "source-videos")),
        ),
        dataset_container=_env_str(
            "BLOB_DATASET_CONTAINER",
            str(blob_cfg.get("datasetContainer", "tracking-datasets")),
        ),
        training_container=_env_str(
            "BLOB_TRAINING_CONTAINER",
            str(blob_cfg.get("trainingContainer", "training-artifacts")),
        ),
        dataset_version_container=_env_str(
            "BLOB_DATASET_VERSION_CONTAINER",
            str(blob_cfg.get("datasetVersionContainer", "dataset-versions")),
        ),
        logs_container=_env_str(
            "BLOB_LOGS_CONTAINER",
            str(blob_cfg.get("logsContainer", "job-logs")),
        ),
        signed_url_ttl_seconds=max(
            60,
            min(
                900,
                _env_int(
                    "BLOB_SIGNED_URL_TTL_SECONDS",
                    int(blob_cfg.get("signedUrlTtlSeconds", 900)),
                ),
            ),
        ),
        staging_max_age_hours=_env_int(
            "BLOB_STAGING_MAX_AGE_HOURS", int(blob_cfg.get("stagingMaxAgeHours", 24))
        ),
        # The browser PUTs the video body straight to blob (presigned upload),
        # so the blob container must allow the frontend origin(s). Reuse the
        # app's CORS_ORIGINS (the frontend origins) — no separate config.
        cors_origins=tuple(
            o.strip()
            for o in _env_str("CORS_ORIGINS", "http://localhost:5173").split(",")
            if o.strip()
        ),
        retry_max_attempts=_env_int(
            "AZURE_BLOB_RETRY_MAX_ATTEMPTS", int(blob_cfg.get("retryMaxAttempts", 3))
        ),
        retry_backoff_seconds=float(
            _env_str(
                "AZURE_BLOB_RETRY_BACKOFF_SECONDS",
                str(blob_cfg.get("retryBackoffSeconds", 0.5)),
            )
        ),
    )

    cache = CacheSettings(
        enabled=_env_bool("CACHE_ENABLED", bool(cache_cfg.get("enabled", False))),
        host=_env_str("REDIS_HOST", str(cache_cfg.get("host", "127.0.0.1"))),
        port=_env_int("REDIS_PORT", int(cache_cfg.get("port", 6379))),
        db=_env_int("REDIS_DB", int(cache_cfg.get("db", 0))),
        default_ttl_seconds=_env_int(
            "CACHE_DEFAULT_TTL_SECONDS", int(cache_cfg.get("defaultTtlSeconds", 300))
        ),
        ssl=_env_bool("REDIS_SSL", False),
        password=os.environ.get("REDIS_PASSWORD") or None,
    )

    cors_raw = _env_str("CORS_ORIGINS", "http://localhost:5173")
    cors_origins = tuple(o.strip() for o in cors_raw.split(",") if o.strip())

    # Authentication (plan AUTH-USER-MANAGEMENT-PLAN.md §2.3). Default is
    # ``disabled`` (local dev, no Azure dependency). ``oidc`` requires an
    # issuer + client id; refuse to start misconfigured rather than silently
    # running open.
    auth_cfg = defaults.get("auth", {}) if isinstance(defaults, dict) else {}
    auth_mode = _env_str("AUTH_MODE", str(auth_cfg.get("mode", "disabled"))).strip().lower()
    if auth_mode not in {"disabled", "oidc"}:
        raise ValueError("AUTH_MODE must be 'disabled' or 'oidc'")
    auth_issuers = tuple(
        o.strip()
        for o in _env_str(
            "AUTH_ISSUERS", str(auth_cfg.get("issuers", ""))
        ).split(",")
        if o.strip()
    )
    auth_client_id = _env_str("AUTH_CLIENT_ID", str(auth_cfg.get("clientId", "")))
    if auth_mode == "oidc" and (not auth_issuers or not auth_client_id):
        raise ValueError(
            f"AUTH_MODE={auth_mode} requires AUTH_ISSUERS and AUTH_CLIENT_ID."
        )

    require_production = _env_bool(
        "AUTH_REQUIRE_PRODUCTION", bool(auth_cfg.get("requireProduction", False))
    )
    # Production deployments set AUTH_REQUIRE_PRODUCTION=true so a
    # misconfigured environment cannot silently run with auth disabled
    # (plan §2.3 "local dev cannot become a production bypass").
    if require_production and auth_mode == "disabled":
        raise ValueError(
            "AUTH_REQUIRE_PRODUCTION is set but AUTH_MODE=disabled. "
            "Production must run with AUTH_MODE=oidc."
        )

    auth = AuthSettings(
        mode=auth_mode,
        issuers=auth_issuers,
        client_id=auth_client_id,
        dev_user=_env_str("AUTH_DEV_USER", str(auth_cfg.get("devUser", "local-dev"))),
        require_production=require_production,
        jwks_host_override=_env_str(
            "AUTH_JWKS_HOST_OVERRIDE", str(auth_cfg.get("jwksHostOverride", ""))
        ).strip(),
        api_audience=_env_str("AUTH_API_AUDIENCE", "").strip(),
        required_scope=_env_str("AUTH_REQUIRED_SCOPE", "access_as_user").strip(),
        accept_id_token=_env_bool("AUTH_ACCEPT_ID_TOKEN", False),
        jwks_min_refresh_seconds=_env_int("AUTH_JWKS_MIN_REFRESH_SECONDS", 300),
        clock_skew_seconds=_env_int("AUTH_CLOCK_SKEW_SECONDS", 60),
    )

    # API docs expose the full route surface, so they default to on only for
    # local development (auth disabled). ``API_DOCS_ENABLED`` overrides;
    # production (AUTH_REQUIRE_PRODUCTION) refuses to run with docs on.
    docs_enabled = _env_bool("API_DOCS_ENABLED", auth_mode == "disabled")
    if require_production and docs_enabled:
        raise ValueError(
            "AUTH_REQUIRE_PRODUCTION is set but API_DOCS_ENABLED=true. "
            "Production must not publish the interactive API docs."
        )

    if require_production:
        _check_production(storage, blob, cors_origins, os.environ.get("WORKER_SHARED_SECRET", ""))

    return Settings(
        storage=storage,
        blob=blob,
        cache=cache,
        auth=auth,
        docs_enabled=docs_enabled,
        upload_dir=_env_str("UPLOAD_DIR", "/opt/uploads"),
        cors_origins=cors_origins,
        max_video_upload_bytes=_env_int(
            "MAX_VIDEO_UPLOAD_BYTES", 2 * 1024 * 1024 * 1024
        ),
        host=_env_str("API_HOST", "0.0.0.0"),
        port=_env_int("API_PORT", 8000),
        queue_connection_string=os.environ.get("AZURE_QUEUE_CONNECTION_STRING", ""),
        queue_account_url=os.environ.get("AZURE_QUEUE_ACCOUNT_URL", ""),
        worker_shared_secret=os.environ.get("WORKER_SHARED_SECRET", ""),
        realtime_enabled=_env_bool("REALTIME_ENABLED", False),
        realtime_backend="memory" if _env_str("REALTIME_BACKEND", "redis").strip().lower() == "memory" else "redis",
        video_ticket_secret=os.environ.get("VIDEO_TICKET_SECRET", ""),
    )


def auth_config_from_settings(auth: AuthSettings) -> "AuthConfig":
    """Map the Tracking API's ``AuthSettings`` onto the shared
    :class:`auth_core.claims.AuthConfig` (plain values).

    The shared auth pipeline (``auth_core``) is service-agnostic and takes
    plain values; this is the Tracking API's adapter. The Log Gateway builds
    its own ``AuthConfig`` from its own env.
    """
    from auth_core.claims import AuthConfig

    return AuthConfig(
        mode=auth.mode,
        issuers=tuple(auth.issuers),
        client_id=auth.client_id,
        dev_user=auth.dev_user,
        jwks_host_override=auth.jwks_host_override,
        api_audience=auth.api_audience,
        required_scope=auth.required_scope,
        accept_id_token=auth.accept_id_token,
        jwks_min_refresh_seconds=auth.jwks_min_refresh_seconds,
        clock_skew_seconds=auth.clock_skew_seconds,
    )


__all__ = [
    "Settings",
    "StorageSettings",
    "BlobSettings",
    "CacheSettings",
    "NatsSettings",
    "auth_config_from_settings",
    "load_settings",
]
