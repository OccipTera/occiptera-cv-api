import asyncio
import logging
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path

from azure.core.exceptions import ServiceRequestError
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from cvf_core.blob import StagingLimitExceeded
from cvf_core.settings.tunables import get_tunables
from occiplab_api import dependencies  # noqa: F401  (re-exported for route use)
from occiplab_api.api.hardening import (
    BodySizeLimitMiddleware,
    RateLimitMiddleware,
    SecurityHeadersMiddleware,
    UnhandledErrorMiddleware,
)
from occiplab_api.api.problem import install_problem_handlers, internal_error_response, problem_response
from occiplab_api.auth.pipeline import AuthPipelineMiddleware
from occiplab_api.config import load_settings
from occiplab_api.config.container import build_container
from occiplab_api.errors import STORAGE_UNAVAILABLE, new_trace_id

# Settings are loaded lazily in the lifespan (not at import time) so that
# tests can set environment variables (e.g. UPLOAD_DIR) before the app starts.
_DEFAULT_SETTINGS = load_settings()
# The uploads volume now holds only the ephemeral staging cache (blob is the
# source of truth); create the staging root at import time.
os.makedirs(Path(_DEFAULT_SETTINGS.upload_dir) / "staging", exist_ok=True)

logger = logging.getLogger(__name__)


def _unhandled_response(method: str, path: str, exc: Exception):
    """Last-resort 500: log the details server-side, return a generic body.

    No exception text or traceback ever reaches the client.
    """
    trace_id = new_trace_id()
    logger.error("Unhandled error on %s %s [traceId=%s]", method, path, trace_id, exc_info=exc)
    return internal_error_response(trace_id)


# Initialize the FastAPI app. The interactive docs + schema are only mounted
# when enabled (local dev by default) — production does not publish them.
_DOCS_ENABLED = _DEFAULT_SETTINGS.docs_enabled
app = FastAPI(
    title="OccipLab API",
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
    video_per_minute=_TUNABLES.rate_limit_video_per_minute,
)
app.add_middleware(AuthPipelineMiddleware)
# Video block uploads (``.../video-uploads/{id}/blocks/{n}``) carry one block,
# up to the ticket's block size, which may exceed the JSON body limit; the
# route caps the size itself.
_BLOCK_UPLOAD_PATH = re.compile(r"^/api/v1/jobs/[^/]+/video-uploads/[^/]+/blocks/\d+$")
app.add_middleware(
    BodySizeLimitMiddleware,
    max_bytes=_TUNABLES.max_request_body_bytes,
    exempt=lambda path: bool(_BLOCK_UPLOAD_PATH.match(path)),
)
# Inside the security-header and CORS layers, so a 500 carries their headers
# and the browser can read the problem body.
app.add_middleware(
    UnhandledErrorMiddleware,
    respond=lambda scope, exc: _unhandled_response(scope["method"], scope["path"], exc),
)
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


@app.exception_handler(StagingLimitExceeded)
async def staging_limit_exceeded_handler(request: Request, exc: StagingLimitExceeded):
    """413 (not 500) when a dataset is larger than the API may stage onto its scratch disk."""
    logger.warning("Dataset staging refused: %s", exc)
    return problem_response(
        413,
        "This dataset is too large for the API to open: "
        f"{exc.file_count} files, {exc.total_bytes / 1024**2:.0f} MiB "
        f"(limits: {exc.max_files or 'none'} files, "
        f"{'none' if not exc.max_bytes else f'{exc.max_bytes / 1024**2:.0f} MiB'}).",
        code="dataset.too_large",
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """The same 500 for an error raised outside ``UnhandledErrorMiddleware``."""
    return _unhandled_response(request.method, request.url.path, exc)


# Dependency providers live in occiplab_api.dependencies (imported above) so the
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
            try:
                if settings.storage_migrations_enabled:
                    # Copy rows from an old table layout to the new one (idempotent; the old tables are only read).
                    from occiplab_api.storage.migrations import run_migrations

                    await asyncio.to_thread(run_migrations, container.table_factory)
                else:
                    logger.info("Storage migrations are off (STORAGE_MIGRATIONS_ENABLED=false)")
            except Exception:  # noqa: BLE001 - a failed copy must not stop the API; reads fall back to the old table
                logger.exception("Storage migration failed; continuing with the old tables as a fallback")
            # Repair the jobs the previous process left behind (Q30) BEFORE the
            # interrupt sweep: a run that finished while the API was down (or
            # whose listener never ran) must end in the status its run ended
            # in, not a blanket FAILED. Runs that are still active are left
            # alone — the listeners and the reconciler own them.
            repaired_jobs = await container.services["tracking"].repair_jobs()
            if repaired_jobs:
                logger.warning("Repaired %d job(s) left behind by the previous process", repaired_jobs)
            # No blanket "interrupted -> FAILED" sweep any more: a run is a queue message that a worker owns, so it keeps going
            # while the API restarts. The repair above ends what finished or was lost, the reconciler repairs the rest, and a job
            # whose run is still active stays in its running state with its progress.
        except Exception as exc:  # noqa: BLE001 - degraded boot, never crash startup
            app.state.table_store_healthy = False
            logger.error(
                "Table storage is unreachable at startup (%s: %s). The API is "
                "starting in a degraded state: table-backed requests will "
                "return 503 until the store (e.g. Azurite) is reachable.",
                type(exc).__name__,
                exc,
            )
    # Durable dispatch: make sure every job queue and its poison
    # queue exists. Idempotent; a failure degrades dispatch, not the API.
    if container.job_queue is not None:
        try:
            from cvf_core.queue.messages import QUEUE_FOR_KIND, poison_queue_for

            names = sorted(set(QUEUE_FOR_KIND.values()))
            container.job_queue.ensure_queues(names + [poison_queue_for(n) for n in names])
        except Exception as exc:  # noqa: BLE001 - never block API boot
            logger.error("Could not ensure dispatch queues (%s: %s)", type(exc).__name__, exc)

    # Create every blob container (idempotent) and clean up expired staging.
    # Unit tests inject stand-ins and turn provisioning off.
    if container.blob_client is not None and container.provision_storage:
        try:
            container.blob_client.ensure_containers(
                (
                    settings.blob.video_container,
                    settings.blob.dataset_container,
                    settings.blob.training_container,
                    settings.blob.dataset_version_container,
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
            if container.staging is not None:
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
    if container.services.get("runs") is None:
        logger.warning(
            "Durable job dispatch is not configured (set AZURE_QUEUE_CONNECTION_STRING or "
            "AZURE_QUEUE_ACCOUNT_URL). Tracking, re-anchor and training runs will answer 503."
        )
    # Dispatch reconciler: repairs expired leases and lost messages.
    reconciler_task = None
    runs_service = container.services.get("runs")
    interval = get_tunables().dispatch_reconcile_interval_seconds
    if runs_service is not None and interval > 0:
        from occiplab_api.background import spawn

        lock_container = get_tunables().job_requests_container
        # One lease per queue prefix: an API with its own prefix (a developer's, on shared dev storage) must not take the lease of the
        # deployed API, or neither reconciler would run for the other's runs. Without a prefix the key is the one used before.
        lock_key = f"locks/{get_tunables().dispatch_queue_prefix}reconciler"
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
                        # The same replica that repairs runs also repairs the
                        # jobs those runs left behind (Q30): a run that ended
                        # without its listener running (an API restart in
                        # between) must not keep its job in-flight forever.
                        repaired_jobs = await container.services["tracking"].repair_jobs()
                        if repaired_jobs:
                            logger.warning("Reconciler repaired %d abandoned job(s)", repaired_jobs)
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
    logger.info("OccipLab API ready (auth mode: %s)", settings.auth.mode)
    import asyncio as _asyncio
    from concurrent.futures import ThreadPoolExecutor

    from occiplab_api.background import spawn as spawn_task

    # Blocking storage calls run through asyncio.to_thread; size that pool from
    # settings instead of the CPU count.
    _asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(max_workers=get_tunables().api_io_threads, thread_name_prefix="api-io")
    )
    from occiplab_api.loop_lag import LoopLagProbe

    app.state.loop_lag = LoopLagProbe()
    lag_task = spawn_task(app.state.loop_lag.run(), name="loop-lag-probe")
    yield
    lag_task.cancel()
    if reconciler_task is not None:
        reconciler_task.cancel()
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
    return {"message": "OccipLab API"}

# Include our routes
from occiplab_api.api.health import router as health_router  # noqa: E402
from occiplab_api.api.v1.jobs import router as v1_jobs_router  # noqa: E402

app.include_router(health_router)
from occiplab_api.api.v1.video_uploads import router as v1_video_uploads_router  # noqa: E402
from occiplab_api.services.video_upload_service import UploadError  # noqa: E402

app.include_router(v1_video_uploads_router)


@app.exception_handler(UploadError)
async def upload_error_handler(request: Request, exc: UploadError):
    return problem_response(exc.status, exc.message, code=exc.code)

from occiplab_api.api.v1.realtime import router as v1_realtime_router  # noqa: E402

app.include_router(v1_realtime_router)
from occiplab_api.api.internal.worker import router as worker_router  # noqa: E402

app.include_router(worker_router)
# The artifact broker routes serve only machine runs, so they are mounted with
# the rest of the local-compute surface (COMPUTE_MACHINES_ENABLED).
if _DEFAULT_SETTINGS.compute_machines_enabled:
    from occiplab_api.api.internal.artifacts import router as artifacts_router  # noqa: E402

    app.include_router(artifacts_router)
app.include_router(v1_jobs_router)
from occiplab_api.api.v1.runs import retarget_router as v1_runs_retarget_router  # noqa: E402
from occiplab_api.api.v1.runs import router as v1_runs_router  # noqa: E402

app.include_router(v1_runs_router)
app.include_router(v1_runs_retarget_router)
from occiplab_api.api.v1.job_runs import router as v1_job_runs_router  # noqa: E402

app.include_router(v1_job_runs_router)
from occiplab_api.api.v1.all_runs import router as v1_all_runs_router  # noqa: E402

app.include_router(v1_all_runs_router)
from occiplab_api.api.v1.versions import router as v1_versions_router  # noqa: E402

app.include_router(v1_versions_router)
from occiplab_api.api.v1.outputs import router as v1_outputs_router  # noqa: E402

app.include_router(v1_outputs_router)
from occiplab_api.api.v1.training import router as v1_training_router  # noqa: E402

app.include_router(v1_training_router)
from occiplab_api.api.v1.reanchors import router as v1_reanchors_router  # noqa: E402

app.include_router(v1_reanchors_router)
from occiplab_api.api.v1.quality import router as v1_quality_router  # noqa: E402

app.include_router(v1_quality_router)
from occiplab_api.api.v1.review import router as v1_review_router  # noqa: E402

app.include_router(v1_review_router)
from occiplab_api.api.v1.me import router as v1_me_router  # noqa: E402

app.include_router(v1_me_router)
from occiplab_api.api.v1.notifications import router as v1_notifications_router  # noqa: E402

app.include_router(v1_notifications_router)
from occiplab_api.api.v1.datasets import router as v1_datasets_router  # noqa: E402

app.include_router(v1_datasets_router)
from occiplab_api.api.v1.published import router as v1_published_router  # noqa: E402

app.include_router(v1_published_router)

# Local compute. The public routes (machines, targets, workloads, the pairing code) are always part of the contract: whether
# machines are available is decided per request (targets then lists only the cloud, the others answer 503 "not enabled"), so the
# web app's typed client is the same on every server. The connector API authenticates with the connector's own credential and is
# never part of the contract; it is mounted only when machines are enabled (COMPUTE_MACHINES_ENABLED). The auth pipeline treats
# /connector/v1/ as non-user routes either way.
from occiplab_api.api.v1.compute import router as v1_compute_router  # noqa: E402

app.include_router(v1_compute_router)
if _DEFAULT_SETTINGS.compute_machines_enabled:
    from occiplab_api.api.connector.router import router as connector_router  # noqa: E402

    app.include_router(connector_router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=_DEFAULT_SETTINGS.host, port=_DEFAULT_SETTINGS.port)
