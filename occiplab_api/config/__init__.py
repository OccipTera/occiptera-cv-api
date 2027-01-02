"""Centralized application settings.

Single source of truth for every tunable the API needs. Values are layered (lowest first):

1. ``occiplab_api/appsettings.json`` (committed defaults, **no secrets**), registered with core when the package is imported.
2. The environment's App Configuration store (its endpoint is in that file or ``APP_CONFIG_ENDPOINT``; keys labelled ``api`` and the
   shared keys): both are merged into the process environment by core (``cvf_core.settings.source``) the first time a setting is read.
3. Environment variables — override everything above (12-factor: env wins).

The Azure Table connection string (which embeds the account key) is **never**
stored in the JSON file. It is read from the environment variable named by
``storage.accountKeyEnv`` (default ``AZURE_STORAGE_CONNECTION_STRING``).
Local emulator credentials must also be supplied through the environment.

``Settings`` is a frozen dataclass loaded once at startup and injected into
the dependency container — no module reads ``os.environ`` for these values
directly, so tests can build their own ``Settings`` with fakes.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from cvf_core.settings import (
    BlobSettings,
    StorageSettings,
    ensure_settings_sources,
    env_bool,
    env_int,
    env_str,
    load_blob_settings,
    load_storage_settings,
)

if TYPE_CHECKING:
    from cvf_core.auth.claims import AuthConfig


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
    # Transitional: accept the SPA's id_token as the bearer.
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
    # Bind address for ``python -m occiplab_api.main`` and the background log archiver switch.
    host: str = "0.0.0.0"
    port: int = 8000
    # Durable dispatch. Empty = dispatch disabled: the run endpoints
    # answer 503.
    queue_connection_string: str = ""
    queue_account_url: str = ""
    # Shared secret the workers present to /internal/v1/worker (local/dev; the
    # cloud uses the Worker app role instead). Empty disables the worker API.
    worker_shared_secret: str = ""
    # Live logs/progress over Redis Streams + SSE. Uses the same
    # Redis as the cache (REDIS_HOST/PORT/DB). Off by default.
    realtime_enabled: bool = False
    # Where the realtime streams live: "redis" (default, needed for more than one API replica and to survive a restart) or
    # "memory" (this process only: one replica, events are lost on a restart; no Redis needed).
    realtime_backend: str = "redis"
    # HMAC secret for short-lived video playback tickets (Q26). At least 32 bytes and required when
    # AUTH_REQUIRE_PRODUCTION is set. Empty means a per-process random secret (local dev; tickets do not survive a restart).
    video_ticket_secret: str = ""
    # Run on the user's own machines (the connector API, run tokens, machines). Off by default.
    compute_machines_enabled: bool = False
    # Signs the run tokens a connector's worker uses (HS256). At least 32 bytes; required when machines are enabled
    # and AUTH_REQUIRE_PRODUCTION is set.
    run_token_signing_key: str = ""
    # The oldest connector version the server still hands work to.
    connector_min_version: str = "0.6.0"
    # The address a connector and its workers reach this API on (given to a machine when it pairs). Required to pair.
    api_public_url: str = ""
    # The address of the web app, given to a connector when it pairs so its tray can open it. An https address; empty = not given.
    web_app_url: str = ""
    # Blob account URL a connector is given links for (bundles). Empty = the API's own blob account.
    blob_connector_account_url: str = ""
    # Copy rows from an old table layout to the new one at start-up. Off for a developer's API with unmerged code on shared dev
    # tables (STORAGE_MIGRATIONS_ENABLED=false): only the deployed API moves the data.
    storage_migrations_enabled: bool = True


def _check_production(
    storage, blob, cors_origins, worker_secret: str, *, machines_enabled: bool = False, run_token_key: str = "",
    video_ticket_secret: str = "",
) -> None:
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
    if not video_ticket_secret:
        problems.append("VIDEO_TICKET_SECRET is empty; every replica and restart needs the same secret to verify playback tickets")
    elif len(video_ticket_secret.encode("utf-8")) < 32:
        problems.append("VIDEO_TICKET_SECRET is shorter than 32 bytes")
    if machines_enabled:
        if not run_token_key:
            problems.append("COMPUTE_MACHINES_ENABLED is set but RUN_TOKEN_SIGNING_KEY is empty")
        elif len(run_token_key.encode("utf-8")) < 32:
            problems.append("RUN_TOKEN_SIGNING_KEY is shorter than 32 bytes")
    if problems:
        raise ValueError(
            "AUTH_REQUIRE_PRODUCTION is set but this configuration is not production-safe:\n  - "
            + "\n  - ".join(problems)
        )


# One ASCII pattern for every connector version the API reads or stores: one to four dotted
# groups of at most nine digits (no Unicode digits, no huge integers). The longest match is 39.
VERSION_RE = re.compile(r"[0-9]{1,9}(\.[0-9]{1,9}){0,3}")
MAX_VERSION_LENGTH = 39
# Bounds on object ids and on box values (source-video pixels), shared by the routes and the services that take them.
MAX_OBJECT_ID = 100_000
MAX_BOX_VALUE = 1_000_000.0


def load_settings() -> Settings:
    """Build the ``Settings`` object from the defaults file, the store and the environment."""
    # Merge the defaults file and the settings store into the environment first (once per process; a no-op when nothing is
    # registered and no store is named). The reads below, including the direct ones, then see the merged values.
    ensure_settings_sources()

    storage = load_storage_settings()
    blob = load_blob_settings()

    cache = CacheSettings(
        enabled=env_bool("CACHE_ENABLED", False),
        host=env_str("REDIS_HOST", "127.0.0.1"),
        port=env_int("REDIS_PORT", 6379),
        db=env_int("REDIS_DB", 0),
        default_ttl_seconds=env_int("CACHE_DEFAULT_TTL_SECONDS", 300),
        ssl=env_bool("REDIS_SSL", False),
        password=os.environ.get("REDIS_PASSWORD") or None,
    )

    cors_raw = env_str("CORS_ORIGINS", "http://localhost:5173")
    cors_origins = tuple(o.strip() for o in cors_raw.split(",") if o.strip())

    # Authentication. Default is
    # ``disabled`` (local dev, no Azure dependency). ``oidc`` requires an
    # issuer + client id; refuse to start misconfigured rather than silently
    # running open.
    auth_mode = env_str("AUTH_MODE", "disabled").strip().lower()
    if auth_mode not in {"disabled", "oidc"}:
        raise ValueError("AUTH_MODE must be 'disabled' or 'oidc'")
    auth_issuers = tuple(
        o.strip()
        for o in env_str(
            "AUTH_ISSUERS", ""
        ).split(",")
        if o.strip()
    )
    auth_client_id = env_str("AUTH_CLIENT_ID", "")
    if auth_mode == "oidc" and (not auth_issuers or not auth_client_id):
        raise ValueError(
            f"AUTH_MODE={auth_mode} requires AUTH_ISSUERS and AUTH_CLIENT_ID."
        )

    require_production = env_bool(
        "AUTH_REQUIRE_PRODUCTION", False
    )
    # Production deployments set AUTH_REQUIRE_PRODUCTION=true so a
    # misconfigured environment cannot silently run with auth disabled:
    # local development cannot become a production bypass.
    if require_production and auth_mode == "disabled":
        raise ValueError(
            "AUTH_REQUIRE_PRODUCTION is set but AUTH_MODE=disabled. "
            "Production must run with AUTH_MODE=oidc."
        )

    auth = AuthSettings(
        mode=auth_mode,
        issuers=auth_issuers,
        client_id=auth_client_id,
        dev_user=env_str("AUTH_DEV_USER", "local-dev"),
        require_production=require_production,
        jwks_host_override=env_str(
            "AUTH_JWKS_HOST_OVERRIDE", ""
        ).strip(),
        api_audience=env_str("AUTH_API_AUDIENCE", "").strip(),
        required_scope=env_str("AUTH_REQUIRED_SCOPE", "access_as_user").strip(),
        accept_id_token=env_bool("AUTH_ACCEPT_ID_TOKEN", False),
        jwks_min_refresh_seconds=env_int("AUTH_JWKS_MIN_REFRESH_SECONDS", 300),
        clock_skew_seconds=env_int("AUTH_CLOCK_SKEW_SECONDS", 60),
    )

    # API docs expose the full route surface, so they default to on only for
    # local development (auth disabled). ``API_DOCS_ENABLED`` overrides;
    # production (AUTH_REQUIRE_PRODUCTION) refuses to run with docs on.
    connector_min_version = env_str("CONNECTOR_MIN_VERSION", "0.6.0").strip() or "0.6.0"
    if len(connector_min_version) > MAX_VERSION_LENGTH or not VERSION_RE.fullmatch(connector_min_version):
        raise ValueError(
            "CONNECTOR_MIN_VERSION must be dotted numbers such as 0.6.0 "
            "(one to four groups of up to nine digits)"
        )

    docs_enabled = env_bool("API_DOCS_ENABLED", auth_mode == "disabled")
    if require_production and docs_enabled:
        raise ValueError(
            "AUTH_REQUIRE_PRODUCTION is set but API_DOCS_ENABLED=true. "
            "Production must not publish the interactive API docs."
        )

    if require_production:
        _check_production(
            storage, blob, cors_origins, os.environ.get("WORKER_SHARED_SECRET", ""),
            machines_enabled=env_bool("COMPUTE_MACHINES_ENABLED", False),
            run_token_key=os.environ.get("RUN_TOKEN_SIGNING_KEY", ""),
            video_ticket_secret=os.environ.get("VIDEO_TICKET_SECRET", ""),
        )

    return Settings(
        storage=storage,
        blob=blob,
        cache=cache,
        auth=auth,
        docs_enabled=docs_enabled,
        upload_dir=env_str("UPLOAD_DIR", "/opt/uploads"),
        cors_origins=cors_origins,
        max_video_upload_bytes=env_int(
            "MAX_VIDEO_UPLOAD_BYTES", 2 * 1024 * 1024 * 1024
        ),
        host=env_str("API_HOST", "0.0.0.0"),
        port=env_int("API_PORT", 8000),
        queue_connection_string=os.environ.get("AZURE_QUEUE_CONNECTION_STRING", ""),
        queue_account_url=os.environ.get("AZURE_QUEUE_ACCOUNT_URL", ""),
        worker_shared_secret=os.environ.get("WORKER_SHARED_SECRET", ""),
        realtime_enabled=env_bool("REALTIME_ENABLED", False),
        realtime_backend="memory" if env_str("REALTIME_BACKEND", "redis").strip().lower() == "memory" else "redis",
        video_ticket_secret=os.environ.get("VIDEO_TICKET_SECRET", ""),
        compute_machines_enabled=env_bool("COMPUTE_MACHINES_ENABLED", False),
        run_token_signing_key=os.environ.get("RUN_TOKEN_SIGNING_KEY", ""),
        api_public_url=os.environ.get("API_PUBLIC_URL", "").strip().rstrip("/"),
        web_app_url=os.environ.get("WEB_APP_URL", "").strip(),
        connector_min_version=connector_min_version,
        blob_connector_account_url=os.environ.get("BLOB_CONNECTOR_ACCOUNT_URL", "").strip(),
        storage_migrations_enabled=env_bool("STORAGE_MIGRATIONS_ENABLED", True),
    )


def auth_config_from_settings(auth: AuthSettings) -> "AuthConfig":
    """Map the Tracking API's ``AuthSettings`` onto the shared
    :class:`cvf_core.auth.claims.AuthConfig` (plain values).

    The shared auth pipeline (``cvf_core.auth``) is service-agnostic and takes
    plain values; this is the Tracking API's adapter. The Log Gateway builds
    its own ``AuthConfig`` from its own env.
    """
    from cvf_core.auth.claims import AuthConfig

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
