"""TrackingService: SAM 2 run orchestration (behavior-preserving extraction).

Holds the run orchestration that was in ``routes/tracking.py``: writing the
worker request file, the progress-based watchdog, the log curator, and the
automated quality check after a run completes. The worker **file contract**
(``/opt/tracking_jobs/{id}.job.json`` etc.) is unchanged — it is the
cross-container hot path and is deliberately not migrated.

All job state reads/writes go through ``JobService`` (the table-backed
aggregate). Log events are forwarded to the common pipeline (NATS) via
``publish_log``; the Log Gateway and the archiver are the consumers (the old
in-memory stream + WS endpoints were removed in Phase 6).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from common_logging import build_event, get_publisher
from foundry_api.config.tunables import get_tunables
from foundry_api.dispatch.messages import JobKind
from foundry_api.jsonl_tail import JsonlTail
from foundry_api.blob import keys as blob_keys
from foundry_api.blob.client import BlobStorageError
from foundry_api.config.container import Container
from foundry_api.errors import QUALITY_CHECK_FAILED, REANCHOR_FAILED, TRACKING_FAILED
from foundry_api.models import ObjectTrack, TrackingJob, TrackingJobStatus
from foundry_api.services.quality_service import perform_quality_check

logger = logging.getLogger(__name__)

# The API's own log events (job lifecycle + quality check) carry this service
# tag in the common pipeline. Worker-originated lines (source "tracking-worker")
# are NOT forwarded here — the worker poller already publishes the curated
# tracking.* events to NATS (plan §3.6), so forwarding them again would
# duplicate.
# Statuses in which a worker may be running (or about to claim) the job.
ACTIVE_JOB_STATUSES = _ACTIVE_STATUSES = frozenset(
    {
        TrackingJobStatus.QUEUED,
        TrackingJobStatus.INITIALIZING,
        TrackingJobStatus.PROMPTING,
        TrackingJobStatus.TRACKING,
        TrackingJobStatus.QUALITY_CHECK,
        TrackingJobStatus.EXPORTING,
    }
)
_API_LOG_SERVICE = "tracking-api"
_API_SOURCES = frozenset({"tracking-api", "tracking-api-quality-check"})
_LEVEL_TO_NATS = {
    "debug": "debug",
    "info": "info",
    "success": "info",
    "warn": "warning",
    "warning": "warning",
    "error": "error",
}


def _nats_event_name(level: str, message: str, extra: dict[str, Any]) -> str:
    """Map one API ``publish_log`` call to a stable catalogue event name.

    The dual-run window keeps the in-memory stream (old WS endpoints) and
    forwards the *same* event to NATS (gateway + archiver). The catalogue
    (plan §4) is strict, so this is a small, deterministic heuristic over the
    level + message + payload flags — not a free-form passthrough.
    """
    if extra.get("quality_check_started"):
        return "quality.started"
    if extra.get("quality") is not None:
        return "quality.completed"
    msg = message.lower()
    if "quality check" in msg:
        # "complete" (success or warn) vs "failed" (error) — the real call
        # sites use warn for flagged frames, success for clean.
        return "quality.failed" if "failed" in msg else "quality.completed"
    if "manually stopped" in msg:
        return "job.stopped"
    if level == "error":
        return "job.failed"
    if "completed" in msg:
        return "job.completed"
    if "using video file" in msg or "queued tracking worker" in msg:
        return "job.started"
    return "job.started"


_STATUS_FOR_EVENT = {"job.completed": "COMPLETED", "job.failed": "FAILED", "job.stopped": "CANCELLED"}


def _realtime_event(
    job: TrackingJob, job_id: str, level: str, message: str, done: bool, progress_only: bool,
    extra: dict[str, Any],
) -> dict[str, Any]:
    """Shape one API ``publish_log`` call as a realtime event (plan 04 §4.1)."""
    name = _nats_event_name(level, message, extra)
    data: dict[str, Any] = {
        "percent": round(float(job.progress), 1),
        "currentFrame": job.current_frame,
        "totalFrames": job.total_frames,
        "framesPerSecond": job.frames_per_second,
    }
    quality = extra.get("quality")
    if isinstance(quality, dict):
        data["qualityStatus"] = str(quality.get("status", ""))
        for key in ("totalFrames", "goodFrames", "flaggedFrames"):
            if key in quality:
                data[f"quality_{key}"] = quality[key]
    event_type = "log"
    if progress_only:
        event_type = "progress"
        data["stage"] = "quality" if name.startswith("quality") else "tracking"
    elif done:
        event_type = "status"
        data["status"] = _STATUS_FOR_EVENT.get(name, "COMPLETED" if level != "error" else "FAILED")
    scope = "quality" if name.startswith("quality") else "tracking"
    return {
        "jobId": job_id, "scope": scope, "type": event_type, "level": level, "event": name,
        "message": message, "data": {k: v for k, v in data.items() if v is not None},
    }


def _forward_to_nats(
    job_id: str,
    level: str,
    message: str,
    source: str,
    *,
    tenant_id: str | None,
    extra: dict[str, Any],
) -> None:
    """Forward one API-originated log event to the common pipeline (NATS).

    No-op when the publisher is not running (NATS disabled / unit tests) or
    the event came from the worker (already published by the worker poller).
    Never raises — logging must not take the API down.
    """
    if source not in _API_SOURCES:
        return
    publisher = get_publisher()
    if publisher is None:
        return
    try:
        event = _nats_event_name(level, message, extra)
        nats_level = _LEVEL_TO_NATS.get(level.lower(), "info")
        metadata: dict[str, Any] = {"source": source}
        if extra.get("quality_check_started"):
            metadata["frame_count"] = extra.get("totalFrames")
        # The terminal ``job.completed`` event carries the automated
        # quality-check outcome so the frontend (Log Gateway consumer) can
        # render it without a second round-trip (plan Phase 6). Flattened to
        # scalars — the metadata allowlist rejects nested structures.
        quality = extra.get("quality")
        if isinstance(quality, dict):
            metadata["quality_status"] = str(quality.get("status", ""))
            for key in ("totalFrames", "goodFrames", "flaggedFrames"):
                if key in quality:
                    metadata[f"quality_{key}"] = quality[key]
        ev = build_event(
            _API_LOG_SERVICE, nats_level, event, message,
            job_id=job_id, tenant_id=tenant_id, **metadata,
        )
        publisher.enqueue(ev)
    except Exception:  # noqa: BLE001 - logging must never take the API down
        pass


# ---------------------------------------------------------------------------
# Log curation (moved verbatim from routes/tracking.py)
# ---------------------------------------------------------------------------

_RE_VIDEO_INFO = re.compile(r"^Video:\s*(\d+)\s+frames,\s*(\d+)x(\d+)\s+at\s*([\d.]+)\s*FPS")
_RE_FRAME_LINE = re.compile(r"^Frame\s+(\d+)\s*:")
_RE_COMPLETED = re.compile(r"^Completed\s+(\d+)/(\d+)\s+frames\.")
_RE_TQDM = re.compile(
    r"^(?P<label>.+?):\s*(?P<pct>\d+)%\s*\|"
    r".*?\|\s*(?P<cur>\d+)/(?P<tot>\d+)\s*\["
)
_RE_WARNING = re.compile(r"^(Warning|WARNING|Warn)\s*:")
_RE_ERROR = re.compile(r"^(Error|ERROR|Exception)\s*:|^Traceback")
_RE_WORKER_EXITED = re.compile(r"^Worker process exited with code (\d+)")


@dataclass
class _CuratedLine:
    message: str
    level: str = "info"


class _LogCurator:
    """Turns raw worker/service log lines into user-facing status lines."""

    PROGRESS_TICK_INTERVAL = 0.4
    PROGRESS_TICK_MIN_DELTA = 0.5

    def __init__(self, job: TrackingJob) -> None:
        self.job = job
        self.total_frames: int | None = None
        self.frames_per_sec: float | None = None
        self._last_frame_idx: int | None = None
        self._last_frame_time: float | None = None
        self._tqdm_label: str | None = None
        self._last_emit_time = 0.0
        self._last_emitted_percent = -1.0

    def _update_progress(self, current: int, total: int | None) -> None:
        if total:
            self.total_frames = total
            self.job.total_frames = total
        self.job.current_frame = current
        if total and current >= 0:
            self.job.progress = max(0.0, min(100.0, 100.0 * current / total))

    def _note_frame(self, frame_idx: int, ts: float | None = None) -> None:
        now = ts if ts is not None else time.time()
        if (
            self._last_frame_idx is not None
            and self._last_frame_time is not None
            and frame_idx > self._last_frame_idx
            and now > self._last_frame_time
        ):
            dt = now - self._last_frame_time
            inst = (frame_idx - self._last_frame_idx) / dt
            if inst < 2000.0:
                self.frames_per_sec = (
                    inst
                    if self.frames_per_sec is None
                    else 0.7 * self.frames_per_sec + 0.3 * inst
                )
        self._last_frame_idx = frame_idx
        self._last_frame_time = now
        self.job.frames_per_second = self.frames_per_sec

    def mark_progress_emitted(self) -> None:
        self._last_emit_time = time.monotonic()
        self._last_emitted_percent = self.job.progress

    def progress_tick_due(self) -> bool:
        now = time.monotonic()
        percent = self.job.progress
        if now - self._last_emit_time < self.PROGRESS_TICK_INTERVAL:
            return False
        if abs(percent - self._last_emitted_percent) < self.PROGRESS_TICK_MIN_DELTA:
            return False
        self._last_emit_time = now
        self._last_emitted_percent = percent
        return True

    def process(self, message: str, level: str = "info", ts: float | None = None) -> list[_CuratedLine]:
        line = message.strip()
        if not line:
            return []

        tqdm_match = _RE_TQDM.match(line)
        if tqdm_match:
            label = tqdm_match.group("label").strip()
            pct = float(tqdm_match.group("pct"))
            cur = int(tqdm_match.group("cur"))
            tot = int(tqdm_match.group("tot"))
            if pct >= 99.5 or cur >= tot:
                return [_CuratedLine(f"{label} complete.")]
            self._tqdm_label = label
            return []

        self._tqdm_label = None

        video_match = _RE_VIDEO_INFO.match(line)
        if video_match:
            total = int(video_match.group(1))
            width, height = video_match.group(2), video_match.group(3)
            fps = float(video_match.group(4))
            self._update_progress(0, total)
            return [_CuratedLine(f"Processing started — {total} frames ({width}×{height} video @ {fps:g} fps).")]

        frame_match = _RE_FRAME_LINE.match(line)
        if frame_match:
            frame_idx = int(frame_match.group(1))
            self._note_frame(frame_idx, ts)
            self._update_progress(frame_idx + 1, self.total_frames)
            return []

        completed_match = _RE_COMPLETED.match(line)
        if completed_match:
            current, total = int(completed_match.group(1)), int(completed_match.group(2))
            self._note_frame(current, ts)
            self._update_progress(current, total)
            speed = f" · {self.frames_per_sec:.1f} frames/s" if self.frames_per_sec else ""
            percent = round(100.0 * current / total) if total else 0
            return [_CuratedLine(f"Progress: {current}/{total} frames ({percent}%){speed}.")]

        if _RE_ERROR.match(line):
            return [_CuratedLine(line, "error")]
        if _RE_WARNING.match(line) or level == "warning":
            return [_CuratedLine(line, "warn")]

        if line.startswith("Worker process starting"):
            return [_CuratedLine("Worker process starting.")]
        exited = _RE_WORKER_EXITED.match(line)
        if exited:
            code = int(exited.group(1))
            if code == 0:
                return []
            return [_CuratedLine(f"Worker process exited with code {code}.", "error")]
        if line.startswith("Tracking job stopped by user.") or (
            line.startswith("Job") and "interrupted by signal" in line
        ):
            return [_CuratedLine(line, "warn")]
        if line.startswith("Job abandoned") or line.startswith("Tracking service error"):
            return [_CuratedLine(line, "warn" if line.startswith("Job abandoned") else "error")]

        if line.startswith("Objects:"):
            return [_CuratedLine(line)]
        if line.startswith("Device:") or line.startswith("GPU:"):
            return [_CuratedLine(line)]
        if line.startswith("Loading SAM2"):
            return [_CuratedLine("Loading SAM2 model…")]
        if line.startswith("SAM2 video predictor loaded"):
            return [_CuratedLine("Model ready — starting object tracking.")]
        if line.startswith("Starting tracking in chunks"):
            return [_CuratedLine(line)]
        if line.startswith("Generating annotations"):
            return [_CuratedLine("Generating annotations…")]
        if line.startswith(("Dataset:", "YOLO labels:", "Annotations:", "Total annotations:")):
            level_out = "success" if line.startswith("Total annotations:") else "info"
            return [_CuratedLine(line, level_out)]

        return []


def _class_manifest(objects: list[ObjectTrack], classes: list[dict[str, Any]] | None = None) -> dict[str, str]:
    manifest: dict[str, str] = {}
    for obj in objects:
        name = ""
        if classes and 0 <= obj.class_id < len(classes):
            name = str(classes[obj.class_id].get("name") or "")
        manifest[str(obj.class_id)] = name or obj.class_name
    return manifest


def _worker_objects_payload(objects: list[ObjectTrack]) -> list[dict[str, Any]]:
    return [
        {
            "id": obj.object_id,
            "box": [
                min(obj.initial_bbox.x1, obj.initial_bbox.x2),
                min(obj.initial_bbox.y1, obj.initial_bbox.y2),
                max(obj.initial_bbox.x1, obj.initial_bbox.x2),
                max(obj.initial_bbox.y1, obj.initial_bbox.y2),
            ],
            "class_id": obj.class_id,
            "start_frame": obj.start_frame,
            "start_time": obj.start_time,
            "reanchors": [
                {
                    "frame": anchor.frame,
                    "box": [
                        min(anchor.bbox.x1, anchor.bbox.x2),
                        min(anchor.bbox.y1, anchor.bbox.y2),
                        max(anchor.bbox.x1, anchor.bbox.x2),
                        max(anchor.bbox.y1, anchor.bbox.y2),
                    ],
                }
                for anchor in obj.reanchors
            ],
        }
        for obj in objects
    ]


class _QualityCheckProgress:
    """Throttled per-frame progress reporter for the automated quality check."""

    MIN_PERCENT_DELTA = 5

    def __init__(self, job_id: str, publish) -> None:
        self.job_id = job_id
        self._publish = publish
        self.loop = asyncio.get_running_loop()
        self._last_percent = -1

    def __call__(self, done: int, total: int) -> None:
        percent = int(100 * done / max(1, total))
        if done != total and percent - self._last_percent < self.MIN_PERCENT_DELTA:
            return
        self._last_percent = percent
        asyncio.run_coroutine_threadsafe(
            self._publish(
                self.job_id,
                f"Quality check: {done}/{total} frames checked ({percent}%)",
                "info",
                source="tracking-api-quality-check",
                quality_percent=percent,
            ),
            self.loop,
        )


def _write_atomic(path: Path, text: str) -> None:
    """Write ``text`` so readers see either nothing or the whole file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# ``reanchor-<26-char attempt id>-<job id>``: queue-dispatched re-anchors.
_QUEUE_OPERATION = re.compile(r"reanchor-([0-9A-HJKMNP-TV-Z]{26})-(.+)")


class _TrackingRunListener:
    """Adapts RunService lifecycle hooks to TrackingService (queue dispatch)."""

    def __init__(self, service: "TrackingService") -> None:
        self._service = service

    async def on_progress(self, run) -> None:
        await self._service._on_run_progress(run)

    async def on_completed(self, run) -> None:
        await self._service._on_run_completed(run)

    async def on_failed(self, run) -> None:
        await self._service._on_run_failed(run)


class TrackingService:
    def __init__(self, container: Container) -> None:
        self._c = container
        self._last_progress_persist: dict[str, float] = {}
        self._jobs = container.services["job"]
        self._quality = container.services["quality"]
        self._dataset = container.services["dataset"]
        self._objects = container.services["objects"]
        self._classes = container.services["classes"]
        self._steps = container.services["steps"]

    # -- log stream ---------------------------------------------------------

    async def publish_log(
        self,
        job_id: str,
        message: str,
        level: str = "info",
        done: bool = False,
        source: str = "tracking-api",
        timestamp: str | None = None,
        progress_only: bool = False,
        **extra: Any,
    ) -> None:
        """Forward one API-originated log event to the common pipeline (NATS).

        The Log Gateway (and the archiver) are the consumers — there is no
        in-memory stream anymore (the old WS endpoints were removed in Phase 6).
        Worker-originated lines are not forwarded here: the worker poller
        already publishes the curated tracking.* events (plan §3.6).
        """
        job = self._jobs.get_live(job_id)
        if job is None:
            logger.warning("Job %s not in working set, skipping log publish", job_id)
            return
        _forward_to_nats(
            job_id, level, message, source,
            tenant_id=str(job.user_id) if job.user_id else None,
            extra=extra,
        )
        events = self._c.events
        if events is not None and source in _API_SOURCES:
            await events.publish(
                job.user_id or None,
                _realtime_event(job, job_id, level, message, done, progress_only, extra),
            )

    # -- orchestration ------------------------------------------------------

    async def start_tracking(
        self,
        job_id: str,
        video_file: str,
        output_dir: str,
        objects: list[ObjectTrack],
        model_id: str = "-1",
    ) -> None:
        """Background task: dispatch the worker and stream its progress."""
        job = self._jobs.get_live(job_id)
        if job is None:
            return

        curator = _LogCurator(job)
        worker_dir = Path(self._c.settings.tracking_jobs_dir)

        # Objects/classes now live in their own tables (jobs-endpoint
        # decomposition): load them via the services before building the
        # worker request file (the file contract itself is unchanged).
        # Fall back to the caller-supplied list if the table read comes up
        # empty (e.g. the rows were just written and a read replica lagged).
        table_objects = await self._objects.list(job_id)
        if table_objects:
            objects = table_objects
        table_classes = await self._classes.list(job_id)
        if table_classes:
            job.classes = table_classes

        try:
            logger.info("Starting tracking job", extra={"job_id": job_id, "video_file": video_file})
            # The video lives in blob at ``videos/{job_id}/{video_file}``; the
            # worker request carries that blob key (plus the container) and the
            # GPU worker downloads the video to its local cache before running.
            if not video_file:
                raise FileNotFoundError(f"Job {job_id} has no video file")

            job.status = TrackingJobStatus.INITIALIZING
            job.modified = False
            await self._steps.invalidate_steps_from(job_id, "tracking")
            await self.publish_log(job_id, f"Using video file: {video_file}")

            request_payload = {
                "job_id": job_id,
                # Owning user (plan CENTRALIZED-LOGGING-PLAN.md §3.1): the
                # worker stamps this on its NATS events. Server-derived — the
                # worker never invents it. Backward-compatible: workers ignore
                # unknown keys.
                "tenant_id": str(job.user_id) if job.user_id else None,
                "video_key": blob_keys.video_key(job_id, video_file),
                # The version the media check validated; the worker refuses a changed file.
                "video_etag": await self._video_etag(video_file),
                "video_container": self._c.settings.blob.video_container,
                "dataset_container": self._c.settings.blob.dataset_container,
                "output_dir": output_dir,
                "objects": _worker_objects_payload(objects),
                "classes": _class_manifest(objects, job.classes),
                "modelId": model_id,
            }
            job.status = TrackingJobStatus.TRACKING
            job.updated_at = datetime.now(timezone.utc).isoformat()
            await self._jobs.persist(job)
            await self.publish_log(job_id, f"Queued tracking worker with model '{model_id}' in tracking container")

            if self._queue_dispatch_enabled():
                # Durable dispatch (plan 03): hand the request to the queue and
                # return. Progress, completion and failure arrive through the
                # worker API and the run listener below; this task holds no state.
                await self._c.services["runs"].start_run(
                    job_id, JobKind.TRACKING_RUN, job.user_id, request_payload
                )
                return

            worker_dir.mkdir(parents=True, exist_ok=True)
            job_file = worker_dir / f"{job_id}.job.json"
            result_file = worker_dir / f"{job_id}.result.json"
            log_file = worker_dir / f"{job_id}.log.jsonl"
            # A previous attempt may have left a stop signal / stale output
            # behind (D15); clear them so this run is not cancelled on arrival.
            for stale in (".stop", ".result.json", ".log.jsonl"):
                (worker_dir / f"{job_id}{stale}").unlink(missing_ok=True)
            _write_atomic(job_file, json.dumps(request_payload))

            STALL_TIMEOUT = get_tunables().tracking_stall_timeout_seconds
            ABSOLUTE_TIMEOUT = get_tunables().tracking_max_run_seconds
            loop = asyncio.get_running_loop()
            started_at = loop.time()
            last_progress_at = started_at
            published_log_lines = 0
            log_tail = JsonlTail(log_file)

            async def track_worker_progress() -> None:
                """Read the worker's JSONL and update the job's progress.

                The worker poller already publishes the curated tracking.*
                events to NATS (plan §3.6), so this loop does NOT re-forward
                them — it only advances ``job.progress`` (the curator's
                side-effect) and emits throttled API-side progress ticks.
                """
                nonlocal published_log_lines
                new_lines = log_tail.read_new_lines()
                if not new_lines:
                    return
                published_log_lines += len(new_lines)

                emitted_a_line = False
                for raw in new_lines:
                    try:
                        log_entry = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    record_ts: float | None = None
                    raw_ts = log_entry.get("timestamp")
                    if raw_ts:
                        try:
                            record_ts = datetime.fromisoformat(raw_ts).timestamp()
                        except ValueError:
                            record_ts = None
                    # curator.process() updates job.progress as a side-effect;
                    # the curated lines it returns are NOT re-published (the
                    # worker poller already sent them to NATS).
                    if curator.process(
                        log_entry.get("message", ""),
                        log_entry.get("level", "info"),
                        ts=record_ts,
                    ):
                        curator.mark_progress_emitted()
                        emitted_a_line = True

                if not emitted_a_line and curator.progress_tick_due():
                    await self.publish_log(job_id, "", progress_only=True)

            while not result_file.exists():
                lines_before = published_log_lines
                await track_worker_progress()
                now = loop.time()
                if published_log_lines > lines_before:
                    last_progress_at = now
                if now - last_progress_at >= STALL_TIMEOUT:
                    raise RuntimeError(f"Tracking worker stalled: no progress for {int(STALL_TIMEOUT)}s")
                if now - started_at >= ABSOLUTE_TIMEOUT:
                    raise RuntimeError(f"Tracking run exceeded the {int(ABSOLUTE_TIMEOUT // 3600)}h safety cap")

                stored = self._jobs.get_live(job_id)
                if stored is None or stored.status == TrackingJobStatus.CANCELLED:
                    logger.info("Job %s was manually stopped, exiting tracking process", job_id)
                    return

                await asyncio.sleep(0.5)
            await track_worker_progress()

            if job_id in self._jobs.live_ids() and self._jobs.get_live(job_id).status != TrackingJobStatus.CANCELLED:
                worker_result = json.loads(result_file.read_text(encoding="utf-8"))
                result_file.unlink(missing_ok=True)
                if worker_result.get("returncode") != 0:
                    error_msg = worker_result.get("stderr") or worker_result.get("stdout") or "Tracking worker exited with an error"
                    raise RuntimeError(f"Worker failed (exit code {worker_result.get('returncode')}): {error_msg}")

                await self._finish_success(job_id)
            else:
                logger.info("Job was stopped manually before completion", job_id)

        except Exception as e:  # noqa: BLE001
            logger.exception("Tracking job failed", extra={"job_id": job_id})
            # D15: the API has given up on this run (stall, timeout, crash).
            # Tell the worker to stop and drop any unclaimed request so a GPU
            # is not left running for a job the UI shows as FAILED.
            try:
                self._signal_worker_stop(job_id)
            except OSError:
                logger.warning("Could not signal worker stop for job %s", job_id, exc_info=True)
            await self._finish_failure(job_id)

    # -- completion handling shared by the file and queue paths -----------------

    async def _video_etag(self, video_file: str) -> str | None:
        """ETag recorded when the video passed the media check (None for videos
        uploaded before checks existed)."""
        try:
            row = await asyncio.to_thread(self._c.video_repo.get, blob_keys.normalize_video_id(video_file))
        except Exception:  # noqa: BLE001 - pinning is defence in depth, never a reason to fail a start
            return None
        return (row or {}).get("etag") or None

    async def _finish_success(self, job_id: str) -> None:
        """Mark the job COMPLETED and run the automated quality check."""
        job = self._jobs.get_live(job_id)
        if job is None or job.status == TrackingJobStatus.CANCELLED:
            return
        job.status = TrackingJobStatus.COMPLETED
        job.progress = 100.0
        job.output_dir = f"blob://{self._c.settings.blob.dataset_container}/{job_id}/"
        job.updated_at = datetime.now(timezone.utc).isoformat()
        await self._steps.record_step(job_id, "annotate")
        await self._steps.record_step(job_id, "tracking")
        # A completed job now has a dataset: drop the derived dataset list so
        # the "Use dataset" hub shows it (plan §5.3).
        await self._c.cache.delete("dataset:list")
        await self.publish_log(job_id, "Tracking completed successfully.", "success")

        try:
            quality = await self._run_auto_quality_check(job_id)
        except Exception:  # noqa: BLE001 - tracking itself succeeded
            logger.exception("Quality check phase crashed for job %s", job_id)
            quality = {"status": "failed"}
        await self.publish_log(job_id, "", "info", done=True, quality=quality)
        await self._jobs.persist(job)

    async def _finish_failure(self, job_id: str) -> None:
        live = self._jobs.get_live(job_id)
        if live is not None and live.status != TrackingJobStatus.CANCELLED:
            live.status = TrackingJobStatus.FAILED
            live.progress = 0.0
            live.updated_at = datetime.now(timezone.utc).isoformat()
            await self._jobs.persist(live)
            await self.publish_log(job_id, TRACKING_FAILED, "error", done=True)

    # -- durable dispatch (plan 03) -----------------------------------------------

    def _queue_dispatch_enabled(self) -> bool:
        return self._c.settings.dispatch_mode == "queue" and self._c.services.get("runs") is not None

    def register_run_listener(self) -> None:
        runs = self._c.services.get("runs")
        if runs is not None:
            runs.add_listener(JobKind.TRACKING_RUN, _TrackingRunListener(self))

    async def _on_run_progress(self, run) -> None:
        job = self._jobs.get_live(run.job_id)
        if job is None or job.status == TrackingJobStatus.CANCELLED:
            return
        job.progress = run.progress
        job.current_frame = run.current_frame
        job.total_frames = run.total_frames
        if self._c.events is not None:
            await self._c.events.publish(job.user_id or None, {
                "jobId": run.job_id, "attemptId": run.attempt_id, "scope": "tracking", "type": "progress",
                "event": "tracking.progress",
                "data": {"percent": run.progress, "stage": run.stage or "tracking",
                         "currentFrame": run.current_frame, "totalFrames": run.total_frames,
                         "status": "TRACKING"},
            })
        # Persist at most every few seconds: progress ticks are frequent.
        now = time.monotonic()
        if now - self._last_progress_persist.get(run.job_id, 0.0) >= 5.0:
            self._last_progress_persist[run.job_id] = now
            job.updated_at = datetime.now(timezone.utc).isoformat()
            await self._jobs.persist(job)

    async def _on_run_completed(self, run) -> None:
        self._last_progress_persist.pop(run.job_id, None)
        await self._finish_success(run.job_id)

    async def _on_run_failed(self, run) -> None:
        self._last_progress_persist.pop(run.job_id, None)
        await self._finish_failure(run.job_id)

    async def _cancel_active_run(self, job_id: str) -> None:
        runs = self._c.services.get("runs")
        if runs is None:
            return
        from foundry_api.dispatch.service import RunConflict

        for run in await runs.list_for_job(job_id):
            if run.kind is JobKind.TRACKING_RUN and run.state.value in ("QUEUED", "RETRYING", "STARTING", "RUNNING", "FINALIZING"):
                try:
                    await runs.request_cancel(job_id, run.attempt_id)
                except RunConflict:
                    pass

    async def _run_auto_quality_check(self, job_id: str) -> dict[str, Any]:
        """Run the dataset quality check for a just-completed tracking job."""
        job = self._jobs.get_live(job_id)
        dataset_dir: str | None = None
        objects_payload: list[dict[str, Any]] = []
        if job is not None and job.output_dir and Path(job.output_dir).is_dir():
            dataset_dir = job.output_dir
            objects_payload = [obj.to_dict() for obj in await self._objects.list(job_id)]
        else:
            found = self._dataset.find_dataset_dir(job_id)
            if found is not None:
                dataset_dir = str(found)
                objects_payload = self._dataset.load_objects(found)

        if dataset_dir is None:
            await self.publish_log(
                job_id, "Quality check skipped: no annotated dataset found.", "warn",
                source="tracking-api-quality-check",
            )
            return {"status": "skipped"}

        await self.publish_log(
            job_id,
            "Tracking finished — running automated dataset quality check…",
            "info",
            source="tracking-api-quality-check",
            quality_check_started=True,
        )

        try:
            result = await asyncio.to_thread(
                perform_quality_check, dataset_dir, objects_payload, _QualityCheckProgress(job_id, self.publish_log)
            )
            await asyncio.to_thread(
                self._dataset.publish_dataset, job_id, Path(dataset_dir)
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Automated quality check failed for job %s", job_id)
            await self.publish_log(job_id, QUALITY_CHECK_FAILED, "error", source="tracking-api-quality-check")
            return {"status": "failed"}

        summary = {
            "totalFrames": result.get("total", 0),
            "goodFrames": result.get("good", 0),
            "flaggedFrames": result.get("bad", 0),
        }
        issues = self._quality.format_issues(result)
        await self._quality.persist_reannotation(job_id, summary, issues)

        if summary["flaggedFrames"] > 0:
            await self.publish_log(
                job_id,
                f"Quality check complete: {summary['flaggedFrames']} of {summary['totalFrames']} "
                f"frame(s) need attention ({summary['goodFrames']} clean).",
                "warn",
                source="tracking-api-quality-check",
            )
        else:
            await self.publish_log(
                job_id,
                f"Quality check complete: all {summary['totalFrames']} frame(s) passed — dataset is clean.",
                "success",
                source="tracking-api-quality-check",
            )
        return {"status": "completed", **summary}

    # -- re-anchor ----------------------------------------------------------

    async def start_reanchor(
        self,
        job_id: str,
        object_id: int,
        start_frame: int,
        bbox: dict[str, float],
    ) -> dict[str, str]:
        job = await self._jobs.get_job(job_id)
        if job is None:
            raise KeyError("job")
        queue_mode = self._queue_dispatch_enabled()
        if queue_mode:
            # The worker stages the dataset itself; the API only checks that
            # one exists, without downloading it.
            has_dataset = await asyncio.to_thread(
                self._c.blob_client.list_blobs,
                self._c.settings.blob.dataset_container,
                blob_keys.dataset_prefix(job_id),
            )
            dataset_dir = True if has_dataset else None
        else:
            dataset_dir = self._dataset.dataset_dir_for(job_id)
        if not job.video_file or not dataset_dir:
            raise KeyError("dataset")
        objects = await self._objects.list(job_id)
        target = next((obj for obj in objects if obj.object_id == object_id), None)
        if target is None:
            raise KeyError("object")
        if start_frame < 0:
            raise ValueError("frame")

        try:
            x1, y1, x2, y2 = (float(bbox[key]) for key in ("x1", "y1", "x2", "y2"))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("bbox") from exc
        if not (x2 > x1 and y2 > y1):
            raise ValueError("bbox")

        operation_id = f"reanchor-{uuid.uuid4().hex}"
        worker_dir = Path(self._c.settings.tracking_jobs_dir)
        if not queue_mode:
            worker_dir.mkdir(parents=True, exist_ok=True)
        request_payload = {
            "type": "reanchor",
            "job_id": operation_id,
            "dataset_job_id": job_id,
            # Owning user of the dataset job (plan §3.1); the re-anchor worker
            # stamps it on its NATS events. Backward-compatible.
            "tenant_id": str(job.user_id) if job.user_id else None,
            "video_key": blob_keys.video_key(job_id, job.video_file),
            "video_etag": await self._video_etag(job.video_file),
            "video_container": self._c.settings.blob.video_container,
            "dataset_container": self._c.settings.blob.dataset_container,
            "output_dir": str(Path(self._c.settings.upload_dir) / "tracking" / job_id),
            "objects": [{"id": item.object_id, "class_id": item.class_id} for item in objects],
            "classes": {str(item.class_id): item.class_name for item in objects},
            "object_id": target.object_id,
            "class_id": target.class_id,
            "start_frame": start_frame,
            "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            "modelId": job.model_id or "base_plus",
        }
        if queue_mode:
            run = await self._c.services["runs"].start_run(
                job_id, JobKind.REANCHOR_RUN, job.user_id, request_payload
            )
            # The operation id carries the attempt and the job, so the status
            # route can resolve and authorize it with no extra lookup table.
            return {"operationId": f"reanchor-{run.attempt_id}-{job_id}", "status": "queued"}

        # Ownership sidecar: the worker deletes ``.job.json`` when it finishes,
        # but the status route must still resolve (and authorize) the
        # operation afterwards — otherwise the UI got a 404 instead of
        # ``completed``/``failed``. Written first, so it always exists once
        # the request is visible to the worker.
        _write_atomic(
            worker_dir / f"{operation_id}.owner.json",
            json.dumps({"dataset_job_id": job_id}),
        )
        # Atomic publish: the worker globs ``*.job.json`` every 0.5 s and must
        # never see a half-written request.
        _write_atomic(worker_dir / f"{operation_id}.job.json", json.dumps(request_payload))
        return {"operationId": operation_id, "status": "queued"}

    def reanchor_job_id(self, operation_id: str) -> str | None:
        """The dataset job a re-anchor operation belongs to (for ownership
        checks), or ``None`` when the operation is unknown."""
        queued = _QUEUE_OPERATION.fullmatch(operation_id)
        if queued:
            return queued.group(2)
        if not re.fullmatch(r"reanchor-[0-9a-f]{32}", operation_id):
            return None
        worker_dir = Path(self._c.settings.tracking_jobs_dir)
        # The sidecar outlives the worker; the request file only covers
        # operations queued before the sidecar existed.
        for name in (f"{operation_id}.owner.json", f"{operation_id}.job.json"):
            path = worker_dir / name
            if not path.is_file():
                continue
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            job_id = payload.get("dataset_job_id")
            if job_id:
                return str(job_id)
        return None

    async def get_reanchor_status_async(self, operation_id: str) -> dict[str, Any] | None:
        """Status for either dispatch mode (queue runs are read from the run table)."""
        queued = _QUEUE_OPERATION.fullmatch(operation_id)
        if not queued:
            return self.get_reanchor_status(operation_id)
        runs = self._c.services.get("runs")
        if runs is None:
            return None
        from foundry_api.dispatch.service import RunNotFound
        from foundry_api.dispatch.state_machine import RunState

        try:
            run = await runs.get(queued.group(2), queued.group(1))
        except RunNotFound:
            return None
        if run.kind is not JobKind.REANCHOR_RUN:
            return None
        if run.state is RunState.COMPLETED:
            return {"status": "completed", "error": None}
        if run.state in (RunState.FAILED, RunState.CANCELLED):
            logger.error("Re-anchor %s ended %s: %s", operation_id, run.state.value, run.error)
            return {"status": "failed", "error": REANCHOR_FAILED}
        if run.state in (RunState.RUNNING, RunState.FINALIZING, RunState.CANCELLING):
            return {"status": "running"}
        return {"status": "queued"}

    def get_reanchor_status(self, operation_id: str) -> dict[str, Any] | None:
        if not re.fullmatch(r"reanchor-[0-9a-f]{32}", operation_id):
            return None
        worker_dir = Path(self._c.settings.tracking_jobs_dir)
        result_path = worker_dir / f"{operation_id}.result.json"
        if result_path.is_file():
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                raise RuntimeError(f"Could not read re-anchor result: {exc}") from exc
            failed = result.get("returncode") != 0
            if failed:
                # Raw worker stderr may contain paths/internals: server log only.
                logger.error("Re-anchor %s failed: %s", operation_id, result.get("stderr"))
            return {
                "status": "failed" if failed else "completed",
                "error": REANCHOR_FAILED if failed else None,
            }
        if (worker_dir / f"{operation_id}.running").exists():
            return {"status": "running"}
        if (worker_dir / f"{operation_id}.job.json").exists():
            return {"status": "queued"}
        return None

    # -- stop / delete ------------------------------------------------------

    async def stop_job(self, job_id: str) -> None:
        """Stop a running tracking job: signal the worker, drop its queue
        files, and mark the job CANCELLED. Raises ``KeyError`` when the job
        is missing."""
        job = await self._jobs.get_job(job_id)
        if job is None:
            raise KeyError(job_id)

        await self._cancel_active_run(job_id)
        await self.publish_log(job_id, "Tracking job was manually stopped.", "warning", done=True)

        jobs_dir = Path(self._c.settings.tracking_jobs_dir)
        jobs_dir.mkdir(parents=True, exist_ok=True)
        (jobs_dir / f"{job_id}.stop").touch()
        (jobs_dir / f"{job_id}.job.json").unlink(missing_ok=True)
        (jobs_dir / f"{job_id}.running").unlink(missing_ok=True)

        job.status = TrackingJobStatus.CANCELLED
        job.updated_at = datetime.now(timezone.utc).isoformat()
        await self._jobs.persist(job)

    def _signal_worker_stop(self, job_id: str) -> None:
        jobs_dir = Path(self._c.settings.tracking_jobs_dir)
        jobs_dir.mkdir(parents=True, exist_ok=True)
        (jobs_dir / f"{job_id}.job.json").unlink(missing_ok=True)
        (jobs_dir / f"{job_id}.stop").touch()

    @staticmethod
    def _release_worker_files(jobs_dir: Path, job_id: str, *, active: bool) -> None:
        """Clear a deleted job's queue files without orphaning a live worker.

        For an ACTIVE job the worker's stop watcher polls for ``{id}.stop``;
        it must exist long enough to be seen, and the worker removes it (and
        its own log/result files) when it winds down. Unlinking it here — as
        this used to — meant the GPU kept running for a deleted job. A queued
        request (``.job.json``) is always dropped so it is never claimed.
        For an inactive job nothing is running, so everything is removed.
        """
        (jobs_dir / f"{job_id}.job.json").unlink(missing_ok=True)
        if active:
            (jobs_dir / f"{job_id}.stop").touch()
            return
        for suffix in (".result.json", ".log.jsonl", ".stop", ".running"):
            (jobs_dir / f"{job_id}{suffix}").unlink(missing_ok=True)

    async def _delete_log_archives(self, job) -> list[str]:
        """Remove the job's archived log blobs and index rows."""
        repo = self._c.log_archive_repo
        if repo is None:
            return []
        orphaned: list[str] = []
        container = self._c.settings.blob.logs_container
        prefix = f"{job.user_id}/{job.job_id}/"
        if self._c.blob_client is not None:
            try:
                await asyncio.to_thread(self._c.blob_client.delete_prefix, container, prefix)
            except Exception:  # noqa: BLE001
                logger.warning("Failed to delete log archives for job %s", job.job_id, exc_info=True)
                orphaned.append(f"{container}/{prefix}")
        await asyncio.to_thread(repo.delete_job, job.job_id)
        return orphaned

    async def delete_job(self, job_id: str) -> list[str]:
        """Permanently delete a tracking job and all of its data.

        Stops the worker, removes the queue files, deletes the job's video
        and dataset blob prefixes, unstages local copies, and drops the job
        row. Blob delete failures are returned as an ``orphaned`` list so
        operators can reconcile orphaned artifacts. Raises ``KeyError`` when
        the job is missing.
        """
        job = await self._jobs.get_job(job_id)
        if job is None:
            raise KeyError(job_id)

        settings = self._c.settings
        training = self._c.services.get("training")
        if training is not None and await training.has_active_run(job_id):
            raise RuntimeError("training-active")
        jobs_dir = Path(settings.tracking_jobs_dir)
        jobs_dir.mkdir(parents=True, exist_ok=True)
        self._release_worker_files(jobs_dir, job_id, active=job.status in _ACTIVE_STATUSES and not job.draft)

        # Delete the job's video and dataset prefixes. Blob delete failures
        # are reported so operators can reconcile orphaned artifacts.
        orphaned: list[str] = []
        prefixes = (
            (settings.blob.video_container, f"{job_id}/"),
            (settings.blob.dataset_container, blob_keys.dataset_prefix(job_id)),
        )
        for blob_container, prefix in prefixes:
            try:
                if self._c.blob_client is None:
                    raise BlobStorageError("Blob storage is not configured")
                await asyncio.to_thread(self._c.blob_client.delete_prefix, blob_container, prefix)
            except BlobStorageError as exc:
                orphaned.append(f"{blob_container}/{prefix}")
                logger.warning(
                    "Failed to delete blobs for job %s (%s/%s): %s",
                    job_id,
                    blob_container,
                    prefix,
                    exc,
                )
        # Cascade: training runs + model artifacts, and archived log segments.
        if training is not None:
            orphaned.extend(await training.delete_runs_for_job(job_id))
        orphaned.extend(await self._delete_log_archives(job))
        if self._c.staging is not None:
            self._c.staging.unstage_dataset(job_id)
            if job.video_file:
                self._c.staging.unstage_video(job_id, job.video_file)
        if job.output_dir and not job.output_dir.startswith("blob://"):
            out = Path(job.output_dir)
            if out.is_dir():
                try:
                    shutil.rmtree(out)
                except OSError:
                    pass

        await self._jobs.delete_job(job_id)
        return orphaned


__all__ = ["TrackingService"]
