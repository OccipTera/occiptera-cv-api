"""TrackingService: SAM 2 run orchestration (behavior-preserving extraction).

Holds the run orchestration that was in ``routes/tracking.py``: building the
worker request, queueing it, and the automated quality check after a
run completes.

All job state reads/writes go through ``JobService`` (the table-backed
aggregate). Log events are forwarded to the common pipeline (NATS) via
``publish_log``; the Log Gateway and the archiver are the consumers (the old
in-memory stream + WS endpoints were removed in Phase 6).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import shutil
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from cvf_core.blob import keys as blob_keys
from cvf_core.blob.client import BlobStorageError
from cvf_core.domain.models import ObjectTrack, TrackingJob, TrackingJobStatus
from cvf_core.domain.state_machine import TERMINAL, RunState
from cvf_core.queue.messages import JobKind, new_attempt_id
from cvf_core.settings.tunables import get_tunables
from occiplab_api import corrections
from occiplab_api.activity import publish_run_end
from occiplab_api.background import spawn
from occiplab_api.compute import workloads as workloads_view
from occiplab_api.compute.placement import Placement
from occiplab_api.config import MAX_BOX_VALUE, MAX_OBJECT_ID
from occiplab_api.config.container import Container
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.draft_files import remove_object_masks
from occiplab_api.draft_state import TrackState, parse_state
from occiplab_api.errors import QUALITY_CHECK_FAILED, REANCHOR_FAILED, TRACKING_FAILED
from occiplab_api.progress import overall_percent
from occiplab_api.services.playback_service import PlaybackService
from occiplab_api.services.training_service import TRAINING_TERMINAL_STATUSES

logger = logging.getLogger(__name__)

# The API's own events (job lifecycle + quality check) come from these sources;
# worker-originated lines are published by the worker itself.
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
_API_SOURCES = frozenset({"tracking-api", "tracking-api-quality-check"})


def _parse_iso(value: str | None) -> datetime | None:
    """The job row's ISO-8601 stamps as datetimes (``None`` when absent/invalid)."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _event_name(level: str, message: str, extra: dict[str, Any]) -> str:
    """Map one API ``publish_log`` call to a stable catalogue event name.

    The dual-run window keeps the in-memory stream (old WS endpoints) and
    forwards the *same* event to NATS (gateway + archiver). The catalogue
    is strict, so this is a small, deterministic heuristic over the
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
    """Shape one API ``publish_log`` call as a realtime event."""
    name = _event_name(level, message, extra)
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


# ``reanchor-<26-char attempt id>-<job id>``: queue-dispatched re-anchors.
_MASK_NAME = re.compile(r"(?:^|/)masks/\d{6}_obj(\d+)\.png$")
_QUEUE_OPERATION = re.compile(r"reanchor-([0-9A-HJKMNP-TV-Z]{26})-(.+)")


class ReanchorRefused(Exception):
    """Re-anchoring cannot start. ``reason`` is one of the constants below; ``str()`` is for the user."""

    JOB_NOT_FOUND = "job-not-found"
    NO_DATASET = "no-dataset"
    OBJECT_NOT_FOUND = "object-not-found"
    MACHINE_NOT_READY = "machine-not-ready"

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


class _ReanchorRunListener:
    """A re-anchor ending, however it ends, hands its objects back: they keep the results they had (or the new ones)."""

    def __init__(self, service: "TrackingService") -> None:
        self._service = service

    async def on_progress(self, run) -> None:
        return None

    async def on_completed(self, run) -> None:
        await self._service._end_reanchor(run, finished=True)

    async def on_failed(self, run) -> None:
        await self._service._end_reanchor(run, finished=False)

    async def on_cancelled(self, run) -> None:
        await self._service._end_reanchor(run, finished=False)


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

    async def on_cancelled(self, run) -> None:
        await self._service._on_run_cancelled(run)


class TrackingService:
    def __init__(self, container: Container) -> None:
        self._c = container
        self._last_progress_persist: dict[str, float] = {}
        self._last_progress_event: dict[str, tuple[str, float, int | None, str]] = {}  # job -> (attempt, percent, frame, stage)
        self._jobs = container.services["job"]
        self._quality = container.services["quality"]
        self._dataset = container.services["dataset"]
        self._objects = container.services["objects"]
        self._classes = container.services["classes"]

    # -- accessors ----------------------------------------------------------

    @property
    def _video_repo(self):
        if self._c.video_repo is None:
            raise RuntimeError("video repository is not configured")
        return self._c.video_repo

    @property
    def _blob(self):
        if self._c.blob_client is None:
            raise RuntimeError("blob client is not configured")
        return self._c.blob_client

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
        """Publish one API-originated event to the job's live stream.

        Worker-originated lines are not published here: the worker already
        sends its own events.
        """
        job = self._jobs.get_live(job_id)
        if job is None:
            logger.warning("Job %s not in working set, skipping log publish", job_id)
            return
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
        object_ids: list[int] | None = None,
        placement: Placement | None = None,
    ) -> None:
        """Background task: queue the run (the worker reports back through the worker API).

        ``placement`` says where it runs: the cloud (the default) or one of the user's machines."""
        job = self._jobs.get_live(job_id)
        if job is None:
            return

        # Objects/classes now live in their own tables (jobs-endpoint
        # decomposition): load them via the services before building the
        # worker request file (the file contract itself is unchanged).
        # Fall back to the caller-supplied list if the table read comes up
        # empty (e.g. the rows were just written and a read replica lagged).
        table_objects = await self._objects.list(job_id)
        if table_objects:
            objects = table_objects
        # Only these objects are tracked; the rest of the draft stays as it is. Without ids, every object is.
        run_objects = [o for o in objects if object_ids is None or o.object_id in set(object_ids)]
        others_tracked = any(
            o not in run_objects and parse_state(o.track_state) in (TrackState.TRACKED, TrackState.STALE) for o in objects
        )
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
            await self._move_objects(job_id, None, TrackState.TRACKING, ids=[o.object_id for o in run_objects])
            await self.publish_log(job_id, f"Using video file: {video_file}")

            request_payload = {
                "job_id": job_id,
                # Owning user: the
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
                "objects": _worker_objects_payload(run_objects),
                # The run adds to the dataset that is there when other objects keep their results.
                "merge": bool(others_tracked),
                "object_ids": [o.object_id for o in run_objects],
                "all_objects": [
                    {"id": o.object_id, "class_id": o.class_id, "class_name": o.class_name} for o in objects
                ],
                "classes": _class_manifest(objects, job.classes),
                "modelId": model_id,
            }
            job.status = TrackingJobStatus.TRACKING
            job.updated_at = datetime.now(timezone.utc).isoformat()
            await self._jobs.persist(job)
            await self.publish_log(job_id, f"Queued tracking worker with model '{model_id}' in tracking container")

            runs = self._c.services.get("runs")
            if runs is None:
                raise RuntimeError("Work dispatch is not configured")
            # Durable dispatch: hand the request to the queue and
            # return. Progress, completion and failure arrive through the
            # worker API and the run listener below; this task holds no state.
            await runs.start_run(job_id, JobKind.TRACKING_RUN, job.user_id, request_payload, placement=placement)

        except Exception:  # noqa: BLE001
            logger.exception("Tracking job failed", extra={"job_id": job_id})
            await self._finish_failure(job_id)

    # -- completion handling -------------------------------------------------

    async def _video_etag(self, video_file: str) -> str | None:
        """ETag recorded when the video passed the media check (None for videos
        uploaded before checks existed)."""
        try:
            row = await asyncio.to_thread(self._video_repo.get, blob_keys.normalize_video_id(video_file))
        except Exception:  # noqa: BLE001 - pinning is defence in depth, never a reason to fail a start
            return None
        return (row or {}).get("blobEtag") or None

    async def _finish_success(self, job_id: str, start_quality_check: bool = True) -> None:
        """Mark the job COMPLETED and run the automated quality check.

        The repair pass (``repair_jobs``) completes a job whose run already
        finished with ``start_quality_check=False``: the dataset is what it is,
        a fresh check would race a worker that is long gone, and the user can
        always start a check from the UI.
        """
        job = self._jobs.get_live(job_id)
        if job is None or job.status == TrackingJobStatus.CANCELLED:
            return
        job.status = TrackingJobStatus.COMPLETED
        job.progress = 100.0
        job.output_dir = f"blob://{self._c.settings.blob.dataset_container}/{job_id}/"
        job.updated_at = datetime.now(timezone.utc).isoformat()
        await self._move_objects(job_id, TrackState.TRACKING, TrackState.TRACKED)
        # A completed job now has a dataset: drop the derived dataset list so
        # the "Use dataset" hub shows it.
        await self._c.cache.delete("dataset:list")
        await self.publish_log(job_id, "Tracking completed successfully.", "success")
        await self._jobs.persist(job)
        await self._publish_end(job_id, "COMPLETED")
        if not start_quality_check:
            return
        # The check runs on the media worker and can take minutes: follow it in the
        # background so the worker's "complete" request returns at once.
        spawn(self._finish_with_quality_check(job_id, job), name=f"auto-qc-{job_id}")

    async def _finish_with_quality_check(self, job_id: str, job) -> None:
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
            await self._abort_run(job_id)
            await self._publish_end(job_id, "FAILED")

    # -- durable dispatch ---------------------------------------------------------

    def register_run_listener(self) -> None:
        runs = self._c.services.get("runs")
        if runs is not None:
            runs.add_listener(JobKind.TRACKING_RUN, _TrackingRunListener(self))
            runs.add_listener(JobKind.REANCHOR_RUN, _ReanchorRunListener(self))

    async def _end_reanchor(self, run, finished: bool = False) -> None:
        """A re-anchor ended: its objects get their state back (#850).

        A run that failed, was stopped or was refused puts every object back in the state it had, so a new object stays New and
        publish stays blocked. A finished run tracks an object that had results again; an object that was New is Tracked only when
        the dataset's ``objects.json`` lists it and the dataset has a mask of it. Then the quality check starts by itself.
        """
        job_id = run.job_id
        try:
            held = await self._objects.held_ids(job_id, run.attempt_id)
            delivered: set[int] | None = None
            if finished:
                listed = await self._delivered_object_ids(job_id)
                delivered = {oid for oid, prior in held.items() if prior is not TrackState.NEW or oid in listed}
            ended = await self._objects.end_tracking(job_id, delivered, run.attempt_id)
        except Exception:  # noqa: BLE001 - the run's own bookkeeping must not fail the worker's request
            logger.warning("Could not settle the objects of the re-anchor of job %s", job_id, exc_info=True)
            return
        if finished and any(state is TrackState.TRACKED for state in ended.values()):
            job = await self._jobs.get_job(job_id)
            if job is not None and job.status != TrackingJobStatus.CANCELLED:
                spawn(self._finish_with_quality_check(job_id, job), name=f"auto-qc-{job_id}")

    async def _delivered_object_ids(self, job_id: str) -> set[int]:
        """Objects the dataset lists in ``objects.json`` and has a mask of (``masks/<frame>_obj<id>.png``)."""
        container = self._c.settings.blob.dataset_container
        try:
            raw = await asyncio.to_thread(self._blob.download_bytes, container, blob_keys.dataset_key(job_id, "objects.json"))
            entries = json.loads(raw)
            listed = {int(item["object_id"]) for item in entries if isinstance(item, dict) and "object_id" in item}
            prefix = blob_keys.dataset_key(job_id, "masks/")
            blobs = await asyncio.to_thread(self._blob.list_blobs, container, prefix)
        except Exception:  # noqa: BLE001 - nothing is taken as delivered when the dataset cannot be read
            logger.warning("Could not read the dataset of job %s to see which objects were tracked", job_id, exc_info=True)
            return set()
        with_masks = set()
        for blob in blobs:
            match = _MASK_NAME.search(str(blob["name"]))
            if match:
                with_masks.add(int(match.group(1)))
        return listed & with_masks

    async def _on_run_progress(self, run) -> None:
        job = self._jobs.get_live(run.job_id)
        if job is None or job.status == TrackingJobStatus.CANCELLED or run.state.value in ("COMPLETED", "FAILED", "CANCELLED"):
            return  # a progress tick that arrives after the end must not bring a finished job back to "tracking"
        # The one overall percent for the run (Q27): weighted by stage, so the
        # job row, the live event and every bar agree.
        percent = overall_percent(run.state, run.stage, run.progress)
        last = self._last_progress_event.get(run.job_id)
        stage = run.stage or "tracking"
        repeat = last is not None and last[0] == run.attempt_id and (
            percent < last[1] or (percent == last[1] and run.current_frame == last[2] and stage == last[3])
        )  # the same tick again, or one that would send the bar backwards
        if not repeat:
            job.progress = percent
            job.current_frame = run.current_frame
            job.total_frames = run.total_frames
            self._last_progress_event[run.job_id] = (run.attempt_id, percent, run.current_frame, stage)
        if self._c.events is not None and not repeat:
            await self._c.events.publish(job.user_id or None, {
                "jobId": run.job_id, "attemptId": run.attempt_id, "scope": "tracking", "type": "progress",
                "event": "tracking.progress",
                "data": {"percent": percent, "stage": run.stage or "tracking",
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
        self._last_progress_event.pop(run.job_id, None)
        await self._finish_success(run.job_id)

    async def _on_run_failed(self, run) -> None:
        self._last_progress_persist.pop(run.job_id, None)
        self._last_progress_event.pop(run.job_id, None)
        await self._finish_failure(run.job_id)

    async def _on_run_cancelled(self, run) -> None:
        """A stopped run leaves nothing behind: the job is back to its state before tracking."""
        self._last_progress_persist.pop(run.job_id, None)
        self._last_progress_event.pop(run.job_id, None)
        await self._abort_run(run.job_id)

    async def _move_objects(
        self, job_id: str, only: TrackState | None, to: TrackState, ids: list[int] | None = None
    ) -> list[int]:
        """Set the tracking state of objects: those given by ``ids`` (or all), and only those currently in ``only``. Returns the ids moved."""
        moved: list[int] = []
        try:
            objects = await self._objects.list(job_id)
            moved = [
                o.object_id for o in objects
                if (ids is None or o.object_id in set(ids)) and (only is None or parse_state(o.track_state) is only)
            ]
            await self._objects.set_states(job_id, moved, to)
        except Exception:  # noqa: BLE001 - the state is repaired by the next run; it must not fail the run's own bookkeeping
            logger.warning("Could not set the tracking state of job %s objects to %s", job_id, to.value, exc_info=True)
        return moved

    async def _abort_run(self, job_id: str) -> None:
        """A run stopped or failed: only the objects that were in it go back to new, and only their files are removed.

        Everything else in the draft (other objects' results, corrections, the quality check) is left alone. When no object
        has results at all, nothing worth keeping is left, so the dataset is cleared as a whole (a half-built one must never be
        checked or used).
        """
        aborted = await self._move_objects(job_id, TrackState.TRACKING, TrackState.NEW)
        try:
            remaining = await self._objects.list(job_id)
        except Exception:  # noqa: BLE001
            remaining = []
        if not any(parse_state(o.track_state) in (TrackState.TRACKED, TrackState.STALE) for o in remaining):
            await self.reset_results(job_id)
            return
        container = self._c.settings.blob.dataset_container
        for object_id in aborted:
            await asyncio.to_thread(remove_object_masks, self._c.blob_client, container, job_id, object_id)

    async def reset_results(self, job_id: str) -> None:
        """Remove everything tracking produced (the dataset, its quality check, the review): back to the state before tracking.

        Used when a run is stopped or fails halfway (a half-built dataset must never be checked or used) and when a finished job is
        tracked again.
        """
        client = self._c.blob_client
        if client is not None:
            try:
                await asyncio.to_thread(client.delete_prefix, self._c.settings.blob.dataset_container, blob_keys.dataset_prefix(job_id))
            except Exception:  # noqa: BLE001 - a store hiccup must not leave the job half reset: carry on, the next reset retries
                logger.warning("Could not remove the dataset of job %s", job_id, exc_info=True)
        await self._move_objects(job_id, TrackState.TRACKING, TrackState.NEW)
        await self._quality.clear_quality(job_id)
        if self._c.review_repo is not None:
            await asyncio.to_thread(self._c.review_repo.delete, job_id)
        await self._c.cache.delete("dataset:list")

    async def _publish_end(self, job_id: str, status: str) -> None:
        """Tell every open page that the run ended (cards drop their badge, the tray drops the entry).

        The event shape is the shared one (``activity.publish_run_end``): scope
        "tracking", event ``tracking.<status>`` of type status. The run record
        is only needed for its attempt id, taken from the job's latest
        tracking run when it can be read.
        """
        job = self._jobs.get_live(job_id)
        if job is None or self._c.events is None:
            return
        attempt_id = ""
        runs = self._c.services.get("runs")
        if runs is not None:
            try:
                tracking = [r for r in await runs.list_for_job(job_id) if r.kind is JobKind.TRACKING_RUN]
                if tracking:
                    attempt_id = max(tracking, key=lambda r: r.attempt_id).attempt_id
            except Exception:  # noqa: BLE001 - the ended event must not die with a store hiccup
                logger.warning("Could not find the tracking run of job %s for its ended event", job_id, exc_info=True)
        await publish_run_end(
            self._c.events, job.user_id or None, job_id,
            RunRecord(job_id=job_id, attempt_id=attempt_id, kind=JobKind.TRACKING_RUN,
                      user_id=job.user_id or 0, state=RunState(status)),
        )

    # -- repair of jobs left behind (Q30) ------------------------------------

    # A job whose own stamp is younger than this and whose run row is not
    # (yet) terminal is left alone: the run was just started and the row is
    # about to catch up. Older than this with no terminal row, the job is
    # abandoned and is failed.
    _REPAIR_STALE_MARGIN = timedelta(minutes=5)

    async def repair_jobs(self, now: datetime | None = None) -> int:
        """Repair jobs whose run ended but whose job row was never updated (Q30).

        Called once at API start-up (after the working set is loaded, BEFORE
        ``mark_interrupted``) and on every reconciler pass. A run that finished
        while the API was down — or whose in-process listener never ran — must
        not keep its job in an in-flight status forever. For every job still in
        an in-flight status the latest tracking run decides:

        - COMPLETED -> the normal completion path (idempotent; the automatic
          quality check is NOT started by the repair);
        - FAILED    -> ``_finish_failure``;
        - CANCELLED -> CANCELLED + ``reset_results`` + the terminal event;
        - no tracking run row at all -> FAILED, unless the job's own stamp is
          still within the five-minute margin (the run was just started and
          the row is about to appear);
        - a run that is still active -> left alone (the normal listeners and
          the reconciler own it).

        The same pass repairs a training run whose RunRecord is terminal but
        whose training row is not (mirroring ``_TrainingRunListener``). Every
        repair logs one line and publishes the terminal event so open pages
        update. Returns the number of jobs changed.
        """
        now = now or datetime.now(timezone.utc)
        runs = self._c.services.get("runs")
        if runs is None:
            return 0
        # Load the working set when cold (start-up: the table is authoritative).
        jobs = await self._jobs.list_jobs()
        repaired = 0
        for job in jobs:
            if job.status not in ACTIVE_JOB_STATUSES or job.draft:
                continue
            try:
                job_runs = await runs.list_for_job(job.job_id)
            except Exception:  # noqa: BLE001 - a store hiccup must not break the pass
                logger.warning("Repair: could not list runs of job %s", job.job_id, exc_info=True)
                continue
            tracking = [r for r in job_runs if r.kind is JobKind.TRACKING_RUN]
            latest = max(tracking, key=lambda r: r.attempt_id) if tracking else None
            if latest is not None and latest.state not in TERMINAL:
                continue  # a run is still active: the listeners and reconciler own it
            if latest is not None and latest.state is RunState.COMPLETED:
                if job.status is TrackingJobStatus.COMPLETED:
                    continue  # already done: a second pass changes nothing
                logger.warning("Repair: job %s is %s but its tracking run is COMPLETED; completing it",
                               job.job_id, job.status.value)
                await self._finish_success(job.job_id, start_quality_check=False)
                repaired += 1
            elif latest is not None and latest.state is RunState.FAILED:
                if job.status is TrackingJobStatus.FAILED:
                    continue
                logger.warning("Repair: job %s is %s but its tracking run is FAILED; failing it",
                               job.job_id, job.status.value)
                await self._finish_failure(job.job_id)
                repaired += 1
            elif latest is not None and latest.state is RunState.CANCELLED:
                if job.status is TrackingJobStatus.CANCELLED:
                    continue
                logger.warning("Repair: job %s is %s but its tracking run is CANCELLED; cancelling it",
                               job.job_id, job.status.value)
                job.status = TrackingJobStatus.CANCELLED
                job.progress = 0.0
                job.updated_at = now.isoformat()
                await self._jobs.persist(job)
                await self._abort_run(job.job_id)
                await self._publish_end(job.job_id, "CANCELLED")
                repaired += 1
            else:
                # No tracking run row at all (the row was lost, or the run was
                # just started and the row is about to appear). A job whose own
                # stamp is still young is left alone for the margin; an older
                # job has nothing running and nothing finished, so it fails.
                stamp = _parse_iso(job.updated_at)
                if stamp is not None and (now - stamp) <= self._REPAIR_STALE_MARGIN:
                    continue  # just started: the run row is about to catch up
                logger.warning("Repair: job %s is %s with no live tracking run; failing it",
                               job.job_id, job.status.value)
                await self._finish_failure(job.job_id)
                repaired += 1
        repaired += await self._repair_training_runs(runs)
        return repaired

    async def _repair_training_runs(self, runs) -> int:
        """The training half of the repair pass (Q30).

        A training run whose RunRecord is terminal but whose training row is
        not: the worker reported the outcome, the API was down (or the
        listener never ran), and the row would show "training" forever. Mirror
        the ``_TrainingRunListener`` completion/failure/cancel paths. Returns
        the number of rows changed.
        """
        training = self._c.services.get("training")
        if training is None:
            return 0
        try:
            await training._ensure_loaded()
        except Exception:  # noqa: BLE001 - a store hiccup must not break the pass
            logger.warning("Repair: could not load the training runs", exc_info=True)
            return 0
        repaired = 0
        for run_id, row in list(training._runs.items()):
            status = str(row.get("status", "")).upper()
            if status in TRAINING_TERMINAL_STATUSES:
                continue
            try:
                record = await runs.get(str(row.get("annotationJobId") or ""), run_id)
            except Exception:  # noqa: BLE001 - no RunRecord: the row was never dispatched
                continue
            if record.kind is not JobKind.TRAINING_RUN or record.state not in TERMINAL:
                continue
            logger.warning("Repair: training run %s is %s but its record is %s; finalising the row",
                           run_id, status, record.state.value)
            if record.state is RunState.COMPLETED:
                await training._on_run_completed(record)
            elif record.state is RunState.FAILED:
                await training._on_run_failed(record)
            else:
                await training._on_run_cancelled(record)
            repaired += 1
        return repaired

    async def _cancel_active_run(self, job_id: str) -> None:
        runs = self._c.services.get("runs")
        if runs is None:
            return
        from occiplab_api.dispatch.service import RunConflict

        for run in await runs.list_for_job(job_id):
            if run.kind is JobKind.TRACKING_RUN and run.state.value in ("QUEUED", "RETRYING", "STARTING", "RUNNING", "FINALIZING", "CANCELLING"):
                try:
                    # force=True: the job is being stopped (or deleted) and is
                    # already CANCELLED, so the run must end up terminal CANCELLED
                    # now — not wait for a worker that may be gone to ack (Q27).
                    await runs.request_cancel(job_id, run.attempt_id, force=True)
                except RunConflict:
                    pass

    async def _run_auto_quality_check(self, job_id: str) -> dict[str, Any]:
        """Run the dataset quality check (on the media worker) for a just-completed job."""
        await self.publish_log(
            job_id,
            "Tracking finished — running automated dataset quality check…",
            "info",
            source="tracking-api-quality-check",
            quality_check_started=True,
        )
        try:
            result = await self._c.services["quality"].run_quality_check(job_id)
        except LookupError:
            await self.publish_log(
                job_id, "Quality check skipped: no annotated dataset found.", "warn",
                source="tracking-api-quality-check",
            )
            return {"status": "skipped"}
        except Exception:  # noqa: BLE001
            logger.exception("Automated quality check failed for job %s", job_id)
            await self.publish_log(job_id, QUALITY_CHECK_FAILED, "error", source="tracking-api-quality-check")
            return {"status": "failed"}

        summary = result["summary"]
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
        """Re-anchor one object (see :meth:`start_reanchors`)."""
        return await self.start_reanchors(
            job_id, [{"object_id": object_id, "start_frame": start_frame, "bbox": bbox}]
        )

    async def start_reanchors(
        self, job_id: str, items: list[dict[str, Any]], placement: Placement | None = None,
    ) -> dict[str, Any]:
        """Queue one operation that re-anchors every object in ``items``.

        Each item is ``{object_id, start_frame, bbox}``. Objects are looked up in this job only. Returns the operation and the model
        the run uses. A run with a new object (one with no results yet) goes to the cloud or to a machine whose tracking bundle has
        the worker change; another machine is refused (``ReanchorRefused.MACHINE_NOT_READY``).
        """
        if not items:
            raise ValueError("items")
        if len({int(i["object_id"]) for i in items}) != len(items):
            raise ValueError("duplicate-object")
        job = await self._jobs.get_job(job_id)
        if job is None:
            raise ReanchorRefused(
                ReanchorRefused.JOB_NOT_FOUND,
                "Job not found. Re-open the job and try again.",
            )
        runs = self._c.services.get("runs")
        if runs is None:
            raise RuntimeError("Work dispatch is not configured")
        # The worker stages the dataset itself; the API only checks that
        # one exists, without downloading it.
        has_dataset = await asyncio.to_thread(
            self._blob.list_blobs,
            self._c.settings.blob.dataset_container,
            blob_keys.dataset_prefix(job_id),
        )
        dataset_dir = True if has_dataset else None
        if not job.video_file or not dataset_dir:
            raise ReanchorRefused(
                ReanchorRefused.NO_DATASET,
                "This job has no tracked dataset to re-anchor from. Run tracking first.",
            )
        objects = await self._objects.list(job_id)
        if any(parse_state(o.track_state) is TrackState.TRACKING for o in objects):
            from occiplab_api.dispatch.service import RunConflict

            raise RunConflict("A run is already tracking objects of this job.")
        by_id = {obj.object_id: obj for obj in objects}
        prepared: list[dict[str, Any]] = []
        for item in items:
            target = by_id.get(int(item["object_id"]))
            if not 0 <= int(item["object_id"]) <= MAX_OBJECT_ID:
                raise ValueError("object")
            if target is None:
                # The id came from the dataset's boxes, so it can be stale when the
                # annotations changed after tracking (an object was deleted or
                # renumbered): name it so the client can say which box is stale.
                raise ReanchorRefused(
                    ReanchorRefused.OBJECT_NOT_FOUND,
                    f"Object {int(item['object_id'])} is not part of this job.",
                )
            if int(item["start_frame"]) < 0:
                raise ValueError("frame")
            try:
                x1, y1, x2, y2 = (float(item["bbox"][key]) for key in ("x1", "y1", "x2", "y2"))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("bbox") from exc
            if not all(math.isfinite(v) and abs(v) <= MAX_BOX_VALUE for v in (x1, y1, x2, y2)) or not (x2 > x1 and y2 > y1):
                raise ValueError("bbox")
            prepared.append({
                "object_id": target.object_id, "class_id": target.class_id,
                "start_frame": int(item["start_frame"]), "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            })
        for active in await runs.list_for_job(job_id):
            if active.kind is JobKind.REANCHOR_RUN and active.state not in TERMINAL:
                from occiplab_api.dispatch.service import RunConflict

                raise RunConflict("A re-anchor is already in progress for this job.")
        first = prepared[0]
        new_ids = [i["object_id"] for i in prepared if parse_state(by_id[i["object_id"]].track_state) is TrackState.NEW]
        if new_ids and placement is not None and placement.is_machine and not workloads_view.bundle_supports_new_object_reanchor():
            raise ReanchorRefused(
                ReanchorRefused.MACHINE_NOT_READY,
                "Tracking a new object needs the cloud, or a machine with the latest tracking bundle "
                f"({workloads_view.REANCHOR_NEW_OBJECT_MIN_TRACKING_BUNDLE} or newer), which is not published yet. Run it in the cloud.",
            )

        operation_id = f"reanchor-{uuid.uuid4().hex}"
        request_payload = {
            "type": "reanchor",
            "job_id": operation_id,
            "dataset_job_id": job_id,
            # Owning user of the dataset job; the re-anchor worker
            # stamps it on its NATS events. Backward-compatible.
            "tenant_id": str(job.user_id) if job.user_id else None,
            "video_key": blob_keys.video_key(job_id, job.video_file),
            "video_etag": await self._video_etag(job.video_file),
            "video_container": self._c.settings.blob.video_container,
            "dataset_container": self._c.settings.blob.dataset_container,
            "output_dir": str(Path(self._c.settings.upload_dir) / "tracking" / job_id),
            "objects": [{"id": item.object_id, "class_id": item.class_id} for item in objects],
            "classes": {str(item.class_id): item.class_name for item in objects},
            # The first object also fills the single-object fields older workers read.
            "object_id": first["object_id"],
            "class_id": first["class_id"],
            "start_frame": first["start_frame"],
            "bbox": first["bbox"],
            "items": prepared,
            "modelId": job.model_id or "base_plus",
        }
        # Each object remembers the state it had: a run that does not finish gives it back.
        # The run's attempt id is chosen first and written on each object, so only this run (or this refused start) gives them back.
        attempt_id = new_attempt_id()
        await self._objects.begin_tracking(job_id, [item["object_id"] for item in prepared], attempt_id)
        try:
            run = await runs.start_run(
                job_id, JobKind.REANCHOR_RUN, job.user_id, request_payload, placement=placement, attempt_id=attempt_id,
            )
        except Exception:
            await self._objects.end_tracking(job_id, None, attempt_id)
            raise
        # The run was accepted. Only now do the corrections from the new start frame on go: they described boxes that are replaced.
        dropped = 0
        for item in prepared:
            try:
                dropped += await asyncio.to_thread(
                    corrections.apply_drop, self._c.blob_client, self._c.settings.blob.dataset_container, job_id,
                    [item["object_id"]], item["start_frame"], lock_container=get_tunables().job_requests_container,
                )
            except Exception:  # noqa: BLE001 - the run is accepted and must not be reported as refused; the old corrections stay
                logger.warning("Could not drop the corrections of object %s in job %s", item["object_id"], job_id, exc_info=True)
        # The operation id carries the attempt and the job, so the status
        # route can resolve and authorize it with no extra lookup table.
        return {"operationId": f"reanchor-{run.attempt_id}-{job_id}", "status": "queued", "droppedCorrections": dropped,
                "model": request_payload["modelId"]}

    def reanchor_job_id(self, operation_id: str) -> str | None:
        """The dataset job a re-anchor operation belongs to (for ownership
        checks), or ``None`` when the operation is unknown."""
        queued = _QUEUE_OPERATION.fullmatch(operation_id)
        return queued.group(2) if queued else None

    async def get_reanchor_status_async(self, operation_id: str) -> dict[str, Any] | None:
        """Status of a re-anchor operation, read from the run table."""
        queued = _QUEUE_OPERATION.fullmatch(operation_id)
        if not queued:
            return None
        runs = self._c.services.get("runs")
        if runs is None:
            return None
        from cvf_core.domain.state_machine import RunState
        from occiplab_api.dispatch.service import RunNotFound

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

    # -- stop / delete ------------------------------------------------------

    async def stop_job(self, job_id: str) -> None:
        """Stop a running tracking job: ask the worker to cancel and mark the
        job CANCELLED. Raises ``KeyError`` when the job
        is missing."""
        job = await self._jobs.get_job(job_id)
        if job is None:
            raise KeyError(job_id)

        await self._cancel_active_run(job_id)
        await self.publish_log(job_id, "Tracking job was manually stopped.", "warning", done=True)

        job.status = TrackingJobStatus.CANCELLED
        job.progress = 0.0
        job.updated_at = datetime.now(timezone.utc).isoformat()
        await self._jobs.persist(job)
        await self._abort_run(job_id)
        await self._publish_end(job_id, "CANCELLED")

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

    async def _remove_predictions_on_video(self, job_id: str) -> list[str]:
        """Stop and remove every try-out run on this job's video (a failure is logged and returned, never raised)."""
        try:
            from occiplab_api.services.prediction_service import service_for as prediction_service_for

            return await prediction_service_for(self._c).remove_for_source(job_id)
        except Exception:  # noqa: BLE001 - reported, never blocks the delete
            logger.warning("Failed to remove the predictions on the video of job %s", job_id, exc_info=True)
            return [f"{self._c.settings.blob.training_container}/prediction-sources/{job_id}/"]

    async def delete_job(self, job_id: str, keep_published: bool = True) -> list[str]:
        """Permanently delete a tracking job and its data, keeping what was published from it unless told not to.

        With ``keep_published`` (the default) the datasets and versions made from the job stay, with their models and exports and
        a copy of the source video; without it they go too.

        Stops the worker, deletes the job's video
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
        if job.status in _ACTIVE_STATUSES and not job.draft:
            # Ask a running worker to stop; it must not keep a GPU for a deleted job.
            await self._cancel_active_run(job_id)
        # A queued or encoding playback copy must not keep working for a deleted job either (Q22):
        # cancel it before the job's blobs are removed. Forced, like the tracking runs above: the job
        # is going away, so the run must be terminal now, not wait for a worker that may be gone.
        await PlaybackService(self._c).cancel_active(job_id, force=True)
        # Results of trying a model on this job's video are made from it: they go before it does (stopped first, found by their markers).
        predictions_orphaned = await self._remove_predictions_on_video(job_id)

        versions = self._c.services.get("versions")
        kept: set[str] = set()
        if keep_published and versions is not None:
            kept = await versions.keep_published(job_id, job.video_file)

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
        # Cascade: the published versions, training runs + model artifacts, and archived log segments.
        if versions is not None:
            if kept:
                orphaned.extend(await versions.delete_unkept(job_id, kept) or [])
            else:
                orphaned.extend(await versions.delete_by_job(job_id) or [])
        if not kept and self._c.services.get("datasets") is not None:
            await self._c.services["datasets"].forget_job(job_id)
        orphaned.extend(predictions_orphaned)
        if training is not None:
            orphaned.extend(await training.delete_runs_for_job(job_id, keep_versions=kept))
        if not kept:
            # Nothing of the job is kept: whatever is left of the try-outs of its models (a half-written start) goes too.
            try:
                from occiplab_api.services.prediction_service import service_for as prediction_service_for

                orphaned.extend(await prediction_service_for(self._c).remove_for_job(job_id))
            except Exception:  # noqa: BLE001 - reported, never blocks the delete
                logger.warning("Failed to remove the predictions of job %s", job_id, exc_info=True)
                orphaned.append(f"{settings.blob.training_container}/predictions/{job_id}/")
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
        # A try-out of this video that started while the job was being deleted: the job is gone now, so a start that looks later undoes itself.
        orphaned.extend(await self._remove_predictions_on_video(job_id))
        return orphaned


__all__ = ["TrackingService"]
