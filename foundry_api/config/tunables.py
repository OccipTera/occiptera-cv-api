"""Validated, documented tunables (plan 09).

Every deployment-dependent or business-tunable value that used to be a literal
in the code is declared once here: environment variable, type, default, bounds
and description. ``get_tunables()`` reads the environment (failing fast with the
variable name on a bad or out-of-range value). ``render_reference()`` builds
``docs/configuration.md`` from the same list, so the docs cannot drift.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable


@dataclass(frozen=True)
class Tunable:
    key: str  # attribute name on ``Tunables``
    env: str
    kind: str  # "int" | "float" | "csv"
    default: Any
    doc: str
    minimum: float | None = None
    maximum: float | None = None
    used_by: str = "api"


TUNABLES: tuple[Tunable, ...] = (
    Tunable("first_job_id", "JOBS_FIRST_ID", "int", 1001,
            "First numeric job id handed out by the job counter.", 1, None, "api"),
    Tunable("jobs_page_default", "JOBS_PAGE_DEFAULT", "int", 20,
            "Default page size of the job list.", 1, 1000, "api"),
    Tunable("jobs_page_max", "JOBS_PAGE_MAX", "int", 100,
            "Largest page size the job list accepts.", 1, 1000, "api"),
    Tunable("reanchor_max_span_frames", "REANCHOR_MAX_SPAN_FRAMES", "int", 0,
            "Re-track at most this many frames after a re-anchor's start frame (0 = to the end of the video).",
            0, None, "worker"),
    Tunable("api_io_threads", "API_IO_THREADS", "int", 64,
            "Threads for the API's blocking storage calls. Python's default is tied to the CPU count (6 on a 2-CPU replica), "
            "which a few slow storage calls can exhaust.", 4, 512, "api"),
    Tunable("qc_wait_timeout_seconds", "QC_WAIT_TIMEOUT_SECONDS", "float", 900.0,
            "How long a request that waits for a quality check (the older endpoint, the check after tracking) gives the worker.",
            10, 7200, "api"),
    Tunable("qc_min_mask_pixels", "QC_MIN_MASK_PIXELS", "int", 200,
            "Quality check: masks smaller than this many pixels are suspect.", 1, None, "api"),
    Tunable("qc_max_mask_area_ratio", "QC_MAX_MASK_AREA_RATIO", "float", 0.70,
            "Quality check: a single mask covering more of the frame than this is suspect.", 0.01, 1.0, "api"),
    Tunable("qc_center_jump_ratio", "QC_CENTER_JUMP_RATIO", "float", 0.35,
            "Quality check: centre movement above this fraction of the frame diagonal is a jump.", 0.01, 1.0, "api"),
    Tunable("qc_area_change_ratio", "QC_AREA_CHANGE_RATIO", "float", 0.60,
            "Quality check: area change above this fraction between frames is a jump.", 0.01, 10.0, "api"),
    Tunable("thumbnail_max_width", "THUMBNAIL_MAX_WIDTH", "int", 640,
            "Maximum width of generated video thumbnails (pixels).", 64, 4096, "worker"),
    Tunable("scrub_tile_width", "SCRUB_TILE_WIDTH", "int", 160,
            "Width of each preview picture shown while dragging the video timeline (pixels).", 32, 640, "worker"),
    Tunable("scrub_max_tiles", "SCRUB_MAX_TILES", "int", 100,
            "Most preview pictures cut from one video (they are spread evenly over its length).", 10, 400, "worker"),
    Tunable("scrub_max_source_bytes", "SCRUB_MAX_SOURCE_BYTES", "int", 2 * 1024**3,
            "Videos larger than this get no timeline previews (cutting them reads the whole file).", 1024**2, 100 * 1024**3, "worker"),
    Tunable("user_cache_ttl_seconds", "AUTH_USER_CACHE_TTL_SECONDS", "int", 60,
            "How long a resolved user is cached per API process. A suspension takes effect within this time (0 disables the cache).", 0, 3600, "api"),
    Tunable("redis_pool_size", "REDIS_POOL_SIZE", "int", 8,
            "Connections the API keeps to Redis for caching. Raise it for many replicas' worth of traffic per process.", 1, 256, "api"),
    Tunable("redis_connect_timeout_seconds", "REDIS_CONNECT_TIMEOUT_SECONDS", "float", 2.0,
            "How long to wait to connect to Redis before treating it as down (the API keeps working without it).", 0.1, 60.0, "api"),
    Tunable("redis_socket_timeout_seconds", "REDIS_SOCKET_TIMEOUT_SECONDS", "float", 2.0,
            "How long a cache read or write may take before it is skipped.", 0.1, 60.0, "api"),
    Tunable("blob_copy_timeout_seconds", "BLOB_COPY_TIMEOUT_SECONDS", "int", 3600,
            "How long to wait for a server-side blob copy (moving a finished upload into place) before failing.", 5, 86400, "api"),
    Tunable("dataset_preview_max_bytes", "DATASET_PREVIEW_MAX_BYTES", "int", 10 * 1024 * 1024,
            "Largest dataset file the API will send for in-page preview (bigger files get 413).", 1024, 256 * 1024 * 1024, "api"),
    Tunable("training_val_fraction", "TRAINING_VAL_FRACTION", "float", 0.2,
            "Share of annotated frames held out to validate a training run.", 0.05, 0.5, "worker"),
    Tunable("training_split_seed", "TRAINING_SPLIT_SEED", "int", 42,
            "Seed for the train/validation split, so the same dataset always splits the same way.", 0, 2**31 - 1, "worker"),
    Tunable("training_max_dataloader_workers", "TRAINING_MAX_DATALOADER_WORKERS", "int", 4,
            "Most data-loading processes the training worker starts (it uses fewer when CPUs or shared memory are scarce).", 0, 64, "worker"),
    Tunable("dispatch_lease_seconds", "DISPATCH_LEASE_SECONDS", "int", 300,
            "How long a worker owns a job (queue visibility timeout and run lease) between heartbeats.", 30, 3600, "api,worker"),
    Tunable("dispatch_heartbeat_seconds", "DISPATCH_HEARTBEAT_SECONDS", "int", 10,
            "How often a running worker extends its lease and reports progress (the run's percent moves at this pace). Must be well below the lease.", 5, 600, "api,worker"),
    Tunable("dispatch_max_dequeue", "DISPATCH_MAX_DEQUEUE", "int", 3,
            "Attempts before a job is failed and its message moved to the poison queue.", 1, 20, "api,worker"),
    Tunable("dispatch_cancel_timeout_seconds", "DISPATCH_CANCEL_TIMEOUT_SECONDS", "int", 120,
            "A cancel the worker has not acknowledged after this long is forced to CANCELLED.", 10, 3600, "api"),
    Tunable("dispatch_requeue_after_seconds", "DISPATCH_REQUEUE_AFTER_SECONDS", "int", 900,
            "A QUEUED run unclaimed for this long gets its message sent again (lost enqueue recovery).", 60, 86400, "api"),
    Tunable("dispatch_max_active_runs_per_user", "DISPATCH_MAX_ACTIVE_RUNS_PER_USER", "int", 3,
            "Most tracking, re-anchor and training runs one user can have queued or running at once. 0 means no limit.", 0, 1000, "api"),
    Tunable("publish_max_concurrent_per_user", "PUBLISH_MAX_CONCURRENT_PER_USER", "int", 1,
            "Most dataset-version builds one user can have running at once; further publishes wait in a queue. "
            "Other users are not delayed by this limit. 0 means no limit.", 0, 1000, "api"),
    Tunable("publish_copy_workers", "PUBLISH_COPY_WORKERS", "int", 16,
            "Storage requests a dataset-version build runs side by side (one per frame: read, write and copy its masks). "
            "The build waits on storage, not the CPU, so more is faster until the storage account throttles.", 1, 64, "api"),
    Tunable("dispatch_reconcile_interval_seconds", "DISPATCH_RECONCILE_INTERVAL_SECONDS", "int", 60,
            "How often the reconciler repairs expired leases and lost messages. 0 disables it.", 0, 3600, "api"),
    Tunable("job_requests_container", "JOB_REQUESTS_CONTAINER", "str", "job-requests",
            "Blob container holding the full request document of each dispatched run.", None, None, "api,worker"),
    Tunable("dispatch_queue_prefix", "DISPATCH_QUEUE_PREFIX", "str", "",
            "Prefix for storage queue names (separates environments sharing one account).", None, None, "api,worker"),
    Tunable("realtime_stream_maxlen", "REALTIME_STREAM_MAXLEN", "int", 20000,
            "Events kept per job stream (approximate trim). Bounds Redis memory per active job.", 100, 1000000, "api"),
    Tunable("realtime_user_stream_maxlen", "REALTIME_USER_STREAM_MAXLEN", "int", 1000,
            "Card-update events kept per user.", 50, 100000, "api"),
    Tunable("realtime_retention_seconds", "REALTIME_RETENTION_SECONDS", "int", 72 * 3600,
            "How long a finished job's stream and progress snapshot stay in Redis.", 60, 90 * 86400, "api"),
    Tunable("realtime_subscriber_queue", "REALTIME_SUBSCRIBER_QUEUE", "int", 500,
            "Per-connection buffer of the live stream; overflow is reported as a gap, never dropped silently.", 10, 100000, "api"),
    Tunable("realtime_heartbeat_seconds", "REALTIME_HEARTBEAT_SECONDS", "float", 15.0,
            "Interval of SSE keep-alive comments (keep below any proxy idle timeout).", 1, 120, "api"),
    Tunable("realtime_catchup_max", "REALTIME_CATCHUP_MAX", "int", 2000,
            "Most events replayed to a reconnecting client; beyond this it is told to page through /logs.", 10, 100000, "api"),
    Tunable("realtime_key_prefix", "REALTIME_KEY_PREFIX", "str", "cvf:",
            "Prefix for realtime keys in Redis.", None, None, "api"),
    Tunable("uploads_staging_container", "UPLOADS_STAGING_CONTAINER", "str", "uploads-staging",
            "Blob container browsers upload into (the only one upload links can write). Verified uploads are copied out to the video container.", None, None, "api"),
    Tunable("upload_max_bytes", "UPLOAD_MAX_BYTES", "int", 20 * 1024**3,
            "Largest video accepted by the block upload API (default 20 GiB).", 1024, 200 * 1024**3, "api"),
    Tunable("upload_block_size_bytes", "UPLOAD_BLOCK_SIZE_BYTES", "int", 16 * 1024**2,
            "Size of each uploaded block. Azure allows at most 50,000 blocks per file.", 1024**2, 100 * 1024**2, "api"),
    Tunable("upload_max_concurrency", "UPLOAD_MAX_CONCURRENCY", "int", 6,
            "How many blocks a browser uploads in parallel.", 1, 32, "api"),
    Tunable("upload_sas_ttl_minutes", "UPLOAD_SAS_TTL_MINUTES", "int", 60,
            "Lifetime of an upload link. The browser renews it while an upload is in progress.", 5, 1440, "api"),
    Tunable("upload_max_pending_bytes", "UPLOAD_MAX_PENDING_BYTES", "int", 100 * 1024**3,
            "Most bytes one user can have in unfinished uploads at once. New uploads beyond this are refused until others finish or expire.", 1024, 10 * 1024**4, "api"),
    Tunable("upload_max_hours", "UPLOAD_MAX_HOURS", "int", 48,
            "How long an unfinished upload can be resumed.", 1, 720, "api"),
    Tunable("media_allowed_codecs", "MEDIA_ALLOWED_CODECS", "list", ("h264", "hevc", "vp9", "av1", "mpeg4", "vp8", "mjpeg"),
            "Video codecs the probe accepts.", None, None, "api,worker"),
    Tunable("media_allowed_containers", "MEDIA_ALLOWED_CONTAINERS", "list",
            ("mov", "mp4", "m4a", "3gp", "3g2", "mj2", "matroska", "webm", "avi"),
            "Container formats (ffprobe format names) the probe accepts.", None, None, "api,worker"),
    Tunable("media_max_duration_seconds", "MEDIA_MAX_DURATION_SECONDS", "int", 4 * 3600,
            "Longest accepted video.", 1, 7 * 86400, "api,worker"),
    Tunable("media_max_dimension", "MEDIA_MAX_DIMENSION", "int", 8192,
            "Largest accepted width or height in pixels.", 16, 65536, "api,worker"),
    Tunable("media_max_frames", "MEDIA_MAX_FRAMES", "int", 2_000_000,
            "Most frames accepted in one video.", 1, 100_000_000, "api,worker"),
    Tunable("media_probe_timeout_seconds", "MEDIA_PROBE_TIMEOUT_SECONDS", "int", 120,
            "Time limit for each ffprobe / ffmpeg call.", 5, 3600, "worker"),
    Tunable("max_request_body_bytes", "MAX_REQUEST_BODY_BYTES", "int", 10 * 1024 * 1024,
            "Largest accepted request body (all API requests are JSON; videos upload straight to blob). 0 disables.", 0, 1024 * 1024 * 1024, "api"),
    Tunable("rate_limit_read_per_minute", "RATE_LIMIT_READ_PER_MINUTE", "int", 1200,
            "Per-user (else per-IP) read requests allowed per minute. 0 disables the limit.", 0, 1000000, "api"),
    Tunable("rate_limit_write_per_minute", "RATE_LIMIT_WRITE_PER_MINUTE", "int", 600,
            "Per-user (else per-IP) command requests (POST/PUT/PATCH/DELETE) allowed per minute. 0 disables the limit.", 0, 1000000, "api"),
    Tunable("allowed_video_extensions", "ALLOWED_VIDEO_EXTENSIONS", "csv", (".mp4", ".webm", ".mov"),
            "Comma-separated video file extensions accepted for upload.", None, None, "api"),
)


class Tunables:
    """Attribute access to the resolved values (``tunables.thumbnail_max_width``)."""

    def __init__(self, values: dict[str, Any]) -> None:
        self.__dict__.update(values)

    def __getattr__(self, name: str) -> Any:
        """Tells the type checker that the registry's names exist (they are set in ``__init__``).

        Only reached when normal lookup fails, so an unknown name still raises ``AttributeError`` as before.
        """
        raise AttributeError(name)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Tunables({self.__dict__!r})"


def _parse(spec: Tunable, raw: str) -> Any:
    convert: Callable[[str], Any]
    if spec.kind == "int":
        convert = int
    elif spec.kind == "float":
        convert = float
    elif spec.kind == "str":
        return raw.strip()
    elif spec.kind == "list":
        items = tuple(p.strip().lower() for p in raw.split(",") if p.strip())
        if not items:
            raise ValueError(f"Environment variable {spec.env} must list at least one value")
        return items
    elif spec.kind == "csv":
        items = tuple(
            ("." + p.strip().lstrip(".")).lower() for p in raw.split(",") if p.strip()
        )
        if not items:
            raise ValueError(f"Environment variable {spec.env} must list at least one value")
        return items
    else:  # pragma: no cover - programming error
        raise ValueError(f"Unknown tunable kind {spec.kind!r}")
    try:
        value = convert(raw.strip())
    except ValueError:
        raise ValueError(f"Environment variable {spec.env} must be a {spec.kind}, got {raw!r}") from None
    if spec.minimum is not None and value < spec.minimum:
        raise ValueError(f"Environment variable {spec.env}={value} is below the minimum {spec.minimum}")
    if spec.maximum is not None and value > spec.maximum:
        raise ValueError(f"Environment variable {spec.env}={value} is above the maximum {spec.maximum}")
    return value


def load_tunables(environ: dict[str, str] | None = None) -> Tunables:
    env = os.environ if environ is None else environ
    values: dict[str, Any] = {}
    for spec in TUNABLES:
        raw = env.get(spec.env)
        values[spec.key] = spec.default if raw in (None, "") else _parse(spec, raw)
    if values["jobs_page_default"] > values["jobs_page_max"]:
        raise ValueError("JOBS_PAGE_DEFAULT must not exceed JOBS_PAGE_MAX")
    return Tunables(values)


@lru_cache(maxsize=1)
def get_tunables() -> Tunables:
    return load_tunables()


def reset_tunables_cache() -> None:
    get_tunables.cache_clear()


def _default_text(spec: Tunable) -> str:
    if spec.kind in ("csv", "list"):
        return ",".join(spec.default)
    if spec.kind == "str" and spec.default == "":
        return "(empty)"
    return str(spec.default)


def render_reference() -> str:
    lines = [
        "# Configuration reference (tunables)",
        "",
        "Generated by `python -m foundry_api.config.tunables` — do not edit by hand.",
        "Connection, auth and storage variables are documented in `backend/.env.example`.",
        "",
        "| Environment variable | Type | Default | Allowed range | Description |",
        "|---|---|---|---|---|",
    ]
    for s in TUNABLES:
        lo = "" if s.minimum is None else f"≥ {s.minimum:g}"
        hi = "" if s.maximum is None else f"≤ {s.maximum:g}"
        rng = " and ".join(p for p in (lo, hi) if p) or "—"
        lines.append(f"| `{s.env}` | {s.kind} | `{_default_text(s)}` | {rng} | {s.doc} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":  # pragma: no cover
    import sys
    from pathlib import Path

    target = Path(__file__).resolve().parents[3] / "docs" / "configuration.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_reference(), encoding="utf-8")
    sys.stdout.write(f"Wrote {target}\n")
