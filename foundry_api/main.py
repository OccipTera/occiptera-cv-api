import asyncio
import time
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from azure.core.exceptions import ServiceRequestError
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from foundry_api.auth.pipeline import AuthPipelineMiddleware
from foundry_api.blob.fake import FakeBlobClient
from foundry_api.config import load_settings
from foundry_api.config.container import build_container
from foundry_api.api.hardening import BodySizeLimitMiddleware, RateLimitMiddleware, SecurityHeadersMiddleware
from foundry_api.config.tunables import get_tunables
from foundry_api.api.problem import install_problem_handlers, internal_error_response, problem_response
from foundry_api.errors import INTERNAL_ERROR, STORAGE_UNAVAILABLE, new_trace_id
from foundry_api import dependencies  # noqa: F401  (re-exported for route use)

# Settings are loaded lazily in the lifespan (not at import time) so that
# tests can set environment variables (e.g. UPLOAD_DIR) before the app starts.
_DEFAULT_SETTINGS = load_settings()
# The uploads volume now holds only the ephemeral staging cache (blob is the
# source of truth); create the staging root at import time.
os.makedirs(Path(_DEFAULT_SETTINGS.upload_dir) / "staging", exist_ok=True)

# Import our routes using relative paths
try:
    from .routes.auth import router as auth_router
    from .routes.datasets import router as datasets_router
    from .routes.frames import router as frames_router
    from .routes.logs import router as logs_router
    from .routes.models import router as models_router
    from .routes.quality_check import router as quality_check_router
    from .routes.review import router as review_router
    from .routes.tracking import router as tracking_router
    from .routes.training import router as training_router
    from .routes.uploads import router as uploads_router
except ImportError as e:
    print(f"Failed to import routes: {e}")
    raise

logger = logging.getLogger(__name__)


async def _start_log_archiver(settings, container):
    """Connect to NATS and build + return the Log Archiver (or ``None``).

    The archiver owns its own NATS connection (separate from the publisher's)
    because it needs a JetStream durable consumer. A connection failure
    propagates to the caller, which degrades boot without crashing.
    """
    import nats  # lazy: only needed when the archiver is enabled

    from foundry_api.services.log_archiver import (
        ArchiverSettings,
        build_log_archiver,
    )

    # nats-py's ``nats.connect(servers, **options)`` takes the connect options
    # as keyword arguments directly (no top-level ``nats.Options``).
    # ``connect_timeout`` is in seconds; the auth token is the ``token`` kwarg.
    kwargs: dict = {"connect_timeout": 3}
    if settings.nats.auth_token:
        kwargs["token"] = settings.nats.auth_token
    client = await nats.connect(settings.nats.url, **kwargs)
    archiver_settings = ArchiverSettings(
        container=settings.blob.logs_container,
    )
    archiver = build_log_archiver(
        client,
        container.blob_client,
        container.log_archive_repo,
        stream=settings.nats.stream_name,
        settings=archiver_settings,
    )
    # Store the NATS client so shutdown can drain it.
    archiver._nats_client = client
    return archiver


# Initialize the FastAPI app. The interactive docs + schema are only mounted
# when enabled (local dev by default) — production does not publish them.
_DOCS_ENABLED = _DEFAULT_SETTINGS.docs_enabled
app = FastAPI(
    title="CV Foundry API",
    description="Backend API for video annotation, tracking, dataset review and training",
    version="0.1.0",
    docs_url="/docs" if _DOCS_ENABLED else None,
    redoc_url="/redoc" if _DOCS_ENABLED else None,
    openapi_url="/openapi.json" if _DOCS_ENABLED else None,
)

# Auth pipeline (mediator): resolves the caller for every protected route
# BEFORE endpoint execution and stores the user on request.state. Registered
# first so the CORS middleware added below stays outermost — 401/403
# responses must still carry the CORS headers for the browser to read them.
_TUNABLES = get_tunables()
# Innermost first: rate limiting needs the caller resolved by the auth step.
app.add_middleware(
    RateLimitMiddleware,
    read_per_minute=_TUNABLES.rate_limit_read_per_minute,
    write_per_minute=_TUNABLES.rate_limit_write_per_minute,
)
app.add_middleware(AuthPipelineMiddleware)
app.add_middleware(BodySizeLimitMiddleware, max_bytes=_TUNABLES.max_request_body_bytes)
app.add_middleware(SecurityHeadersMiddleware)

# CORS is outermost so 401/403/413/429 responses still carry the CORS headers
# the browser needs to read them. Origins, methods and headers are explicit
# (a wildcard origin with credentials is an anti-pattern).
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(_DEFAULT_SETTINGS.cors_origins),
    allow_methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "If-Match", "Idempotency-Key", "Last-Event-ID"],
    expose_headers=["ETag", "Location", "Retry-After"],
)


install_problem_handlers(app)


@app.exception_handler(ServiceRequestError)
async def table_store_unavailable_handler(request: Request, exc: ServiceRequestError):
    """Return 503 (not 500) when a table operation fails at the transport level.

    This is the degraded-mode contract: if the table store (e.g. Azurite) is
    down, table-backed endpoints report a clear service-unavailable error
    instead of crashing the request with a raw SDK traceback.
    """
    logger.error("Table storage request failed: %s", exc)
    return problem_response(503, STORAGE_UNAVAILABLE, code="storage.unavailable")


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """Last-resort 500: log the details server-side, return a generic body.

    Without this, only the server's default handler runs; this guarantees
    that no exception text or traceback ever reaches the client.
    """
    trace_id = new_trace_id()
    logger.error(
        "Unhandled error on %s %s [traceId=%s]",
        request.method,
        request.url.path,
        trace_id,
        exc_info=exc,
    )
    return internal_error_response(trace_id)


# Dependency providers live in foundry_api.dependencies (imported above) so the
# route modules can import them without a circular import through main.

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: build the container and initialize Azure storage.

    A table store that is unreachable (e.g. Azurite not started) must not
    prevent the API from booting: the failure is logged and the app starts
    degraded — table-backed requests return 503 until the store is back.
    """
    settings = load_settings()
    os.makedirs(settings.upload_dir, exist_ok=True)
    container = build_container(settings)
    app.state.container = container
    app.state.table_store_healthy = True
    app.state.blob_store_healthy = True
    # Create every table (idempotent).
    # ``table_factory`` is None when the container is wired with in-memory
    # fakes (unit tests) — skip table creation in that case.
    if container.table_factory is not None:
        try:
            container.table_factory.ensure_tables()
            # Mark any job that was mid-run when the API last exited as FAILED.
            interrupted = container.services["job"].mark_interrupted()
            if interrupted:
                logger.warning("Marked %d interrupted job(s) as FAILED after restore", interrupted)
            training = container.services.get("training")
            if training is not None:
                stale_runs = training.mark_interrupted()
                if stale_runs:
                    logger.warning("Marked %d interrupted training run(s) after restore", stale_runs)
        except Exception as exc:  # noqa: BLE001 - degraded boot, never crash startup
            app.state.table_store_healthy = False
            logger.error(
                "Table storage is unreachable at startup (%s: %s). The API is "
                "starting in a degraded state: table-backed requests will "
                "return 503 until the store (e.g. Azurite) is reachable.",
                type(exc).__name__,
                exc,
            )
    # Durable dispatch (plan 03): make sure every job queue and its poison
    # queue exists. Idempotent; a failure degrades dispatch, not the API.
    if container.job_queue is not None:
        try:
            from foundry_api.dispatch.messages import QUEUE_FOR_KIND, poison_queue_for

            names = sorted(set(QUEUE_FOR_KIND.values()))
            container.job_queue.ensure_queues(names + [poison_queue_for(n) for n in names])
        except Exception as exc:  # noqa: BLE001 - never block API boot
            logger.error("Could not ensure dispatch queues (%s: %s)", type(exc).__name__, exc)

    # Create every blob container (idempotent) and clean up expired staging.
    # ``blob_client`` is a fake in unit tests — skip container creation there.
    if container.blob_client is not None and not isinstance(container.blob_client, FakeBlobClient):
        try:
            container.blob_client.ensure_containers(
                (
                    settings.blob.video_container,
                    settings.blob.dataset_container,
                    settings.blob.training_container,
                    settings.blob.logs_container,
                    get_tunables().job_requests_container,
                    get_tunables().uploads_staging_container,
                )
            )
            # Best-effort CORS for the presigned direct-to-blob upload (the
            # browser PUTs the video body straight to the videos container).
            container.blob_client.ensure_cors(
                settings.blob.video_container, settings.blob.cors_origins
            )
            # Best-effort staging cleanup (never blocks boot).
            container.staging.cleanup_expired()
        except Exception as exc:  # noqa: BLE001 - degraded boot, never crash startup
            app.state.blob_store_healthy = False
            logger.error(
                "Blob storage is unreachable at startup (%s: %s). The API is "
                "starting in a degraded state: blob-backed requests will "
                "return 503 until the store (e.g. Azurite) is reachable.",
                type(exc).__name__,
                exc,
            )
    # Centralized logging (plan CENTRALIZED-LOGGING-PLAN.md): start the
    # process-wide log publisher (NATS) + the stdlib logging bridge, then
    # the WS log gateway. A NATS outage must not block API boot — the
    # publisher is lazy-connecting and the gateway degrades (WS auth still
    # works, no live events) and reconnects on its own.
    publisher_started = False
    archiver = None
    if settings.nats.enabled:
        try:
            from common_logging import install_stdlib_bridge, start_publisher

            publisher = await start_publisher()
            install_stdlib_bridge(publisher, "tracking-api")
            publisher_started = True
        except Exception as exc:  # noqa: BLE001 - degraded boot, never crash startup
            logger.error(
                "Central log publisher failed to start (%s: %s). API logging "
                "is local-only until NATS is reachable.",
                type(exc).__name__,
                exc,
            )
        # Log Archiver (plan CENTRALIZED-LOGGING-PLAN.md §3.9): a durable
        # JetStream consumer that persists log segments to blob + table.
        # Guarded by LOG_ARCHIVER_ENABLED (default true; off in unit tests).
        # A NATS/blob outage must not block API boot — the archiver degrades
        # (events stay in JetStream) and the API keeps serving.
        if settings.log_archiver_enabled and container.log_archive_repo is not None:
            try:
                archiver = await _start_log_archiver(settings, container)
                if archiver is not None:
                    await archiver.start()
            except Exception as exc:  # noqa: BLE001 - degraded boot, never crash
                archiver = None
                logger.error(
                    "Log archiver failed to start (%s: %s). Archived logs are "
                    "degraded until NATS/blob are reachable; live streaming "
                    "is unaffected.",
                    type(exc).__name__,
                    exc,
                )
    app.state.log_archiver = archiver
    if container.services.get("runs") is None:
        logger.warning(
            "Durable job dispatch is not configured (set AZURE_QUEUE_CONNECTION_STRING or "
            "AZURE_QUEUE_ACCOUNT_URL). Falling back to the deprecated shared-volume handoff, "
            "which loses queued work on restart and cannot scale workers."
        )
    elif settings.dispatch_mode == "file":
        logger.warning("DISPATCH_MODE=file is deprecated; set DISPATCH_MODE=queue.")
    # Dispatch reconciler (plan 03): repairs expired leases and lost messages.
    reconciler_task = None
    runs_service = container.services.get("runs")
    interval = get_tunables().dispatch_reconcile_interval_seconds
    if runs_service is not None and interval > 0:
        from foundry_api.background import spawn

        lock_container = get_tunables().job_requests_container
        lock_key = "locks/reconciler"
        lock_seconds = max(15, min(60, interval * 3))

        async def _reconcile_forever() -> None:
            # Only the replica holding the blob lease repairs runs, so several
            # API replicas never fight over the same transitions.
            lease_id: str | None = None
            last_pass = 0.0
            blob = container.blob_client
            try:
                while True:
                    await asyncio.sleep(min(interval, lock_seconds // 3))
                    try:
                        if blob is not None:
                            if lease_id is not None:
                                if not await asyncio.to_thread(blob.renew_lock, lock_container, lock_key, lease_id):
                                    lease_id = None
                            if lease_id is None:
                                lease_id = await asyncio.to_thread(
                                    blob.acquire_lock, lock_container, lock_key, lock_seconds
                                )
                            if lease_id is None:
                                continue
                        if time.monotonic() - last_pass < interval:
                            continue
                        last_pass = time.monotonic()
                        repaired = await runs_service.reconcile()
                        if repaired:
                            logger.info("Reconciler repaired %d run(s)", len(repaired))
                    except Exception:  # noqa: BLE001 - keep the loop alive
                        logger.exception("Reconciler pass failed")
            finally:
                if lease_id is not None and blob is not None:
                    await asyncio.to_thread(blob.release_lock, lock_container, lock_key, lease_id)

        reconciler_task = spawn(_reconcile_forever(), name="dispatch-reconciler")
    if settings.auth.mode == "disabled":
        logger.warning(
            "AUTH_MODE=disabled — authentication is OFF. The API is running "
            "as the fixed local-dev user and accepts unauthenticated requests. "
            "This is for LOCAL DEVELOPMENT ONLY; production must use "
            "oidc (and set AUTH_REQUIRE_PRODUCTION=true)."
        )
    logger.info("CV Foundry API ready (auth mode: %s)", settings.auth.mode)
    yield
    if reconciler_task is not None:
        reconciler_task.cancel()
    # Stop the Log Archiver (flush open segments + close the consumer) before
    # the publisher so in-flight events are persisted. Best-effort: a failure
    # here must not block shutdown.
    if archiver is not None:
        try:
            await archiver.stop()
        except Exception:  # noqa: BLE001 - best-effort shutdown
            pass
        nats_client = getattr(archiver, "_nats_client", None)
        if nats_client is not None:
            try:
                # nats-py has no ``drain_timeout``; bound the drain with
                # ``asyncio.wait_for`` so shutdown stays time-limited.
                await asyncio.wait_for(nats_client.drain(), timeout=2.0)
            except Exception:  # noqa: BLE001 - best-effort shutdown
                pass
    # Stop the process-wide log publisher (bounded flush + transport close)
    # before the container is released. Must run even when NATS is disabled
    # so a publisher started by an earlier app instance (tests) does not leak.
    try:
        from common_logging import stop_publisher

        if publisher_started:
            await stop_publisher()
    except Exception:  # noqa: BLE001 - best-effort shutdown
        pass
    # Detach the stdlib bridge handler so a later app instance (e.g. another
    # TestClient in a test suite) does not inherit a handler bound to this
    # instance's now-stopped publisher.
    try:
        import logging

        from common_logging.stdlib_handler import CommonLoggingHandler

        _api_logger = logging.getLogger("foundry_api")
        _api_logger.handlers = [
            h for h in _api_logger.handlers if not isinstance(h, CommonLoggingHandler)
        ]
    except Exception:  # noqa: BLE001 - best-effort shutdown
        pass
    if container.realtime_hub is not None:
        try:
            await container.realtime_hub.close()
        except Exception:  # noqa: BLE001 - best-effort shutdown
            pass
    # Release the cache connection pool (no-op for the NullCache path).
    try:
        await container.cache.close()
    except Exception:  # noqa: BLE001 - best-effort shutdown
        pass
    app.state.container = None


app.router.lifespan_context = lifespan


# Root endpoint for API health check
@app.get("/")
async def root():
    return {"message": "CV Foundry API"}

# Include our routes
from foundry_api.api.health import router as health_router  # noqa: E402
from foundry_api.api.v1.jobs import router as v1_jobs_router  # noqa: E402

app.include_router(health_router)
from foundry_api.api.v1.video_uploads import router as v1_video_uploads_router  # noqa: E402
from foundry_api.services.video_upload_service import UploadError  # noqa: E402

app.include_router(v1_video_uploads_router)


@app.exception_handler(UploadError)
async def upload_error_handler(request: Request, exc: UploadError):
    return problem_response(exc.status, exc.message, code=exc.code)

from foundry_api.api.v1.realtime import router as v1_realtime_router  # noqa: E402

app.include_router(v1_realtime_router)
from foundry_api.api.internal.worker import router as worker_router  # noqa: E402

app.include_router(worker_router)
app.include_router(v1_jobs_router)
from foundry_api.api.v1.runs import router as v1_runs_router  # noqa: E402

app.include_router(v1_runs_router)
from foundry_api.api.v1.training import router as v1_training_router  # noqa: E402

app.include_router(v1_training_router)
from foundry_api.api.v1.reanchors import router as v1_reanchors_router  # noqa: E402

app.include_router(v1_reanchors_router)
app.include_router(auth_router, tags=["Auth"])
app.include_router(datasets_router, tags=["Datasets"])
app.include_router(frames_router, tags=["Frames"])
app.include_router(logs_router, tags=["Logs"])
app.include_router(models_router, tags=["Models"])
app.include_router(quality_check_router, tags=["Quality Check"])
app.include_router(review_router, tags=["Review"])
app.include_router(tracking_router, tags=["Tracking"])
app.include_router(training_router, tags=["Training"])
app.include_router(uploads_router, tags=["Uploads"])


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=_DEFAULT_SETTINGS.host, port=_DEFAULT_SETTINGS.port)
