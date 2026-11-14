"""TrainingService: training-run lifecycle (behavior-preserving extraction).

Run state lives in the ``trainingruns`` table (one row per run) — this
replaces the in-memory ``training_runs`` dict + ``runs.json`` mirror. The
job -> training linkage lives in ``jobtraining``. The worker **file contract**
(``/opt/tracking_jobs/{run_id}.train.json`` etc.) is unchanged.

Percent-only ticks are NOT persisted (same rule as the old ``runs.json``):
only status transitions + a throttled percent are written, so a long run does
not hammer the table.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from asyncio import run_coroutine_threadsafe
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from common_logging import build_event, get_publisher
from foundry_api.config.container import Container
from foundry_api.background import spawn
from foundry_api.dispatch.messages import JobKind
from foundry_api.training_metrics import named_metric_value, parse_epoch_metrics
from foundry_api.config.tunables import get_tunables
from foundry_api.jsonl_tail import JsonlTail
from foundry_api.errors import TRAINING_FAILED, classify_training_error
from foundry_api.exclusions import load_exclusions
from foundry_api.overrides import load_box_overrides
from foundry_api.services import training_prep
from foundry_api.blob import keys
from foundry_api.storage import entities

logger = logging.getLogger(__name__)

# The API's own training log events (dataset prep, status transitions) carry
# this service tag. Worker-originated epoch/progress lines are NOT forwarded
# here — the training worker poller already publishes the curated training.*
# events to NATS (plan §3.6), so forwarding them again would duplicate.
_TRAINING_LOG_SERVICE = "tracking-api"
_TRAINING_API_SOURCES = frozenset({"tracking-api", "tracking-api-training"})
_LEVEL_TO_NATS = {
    "debug": "debug",
    "info": "info",
    "success": "info",
    "warn": "warning",
    "warning": "warning",
    "error": "error",
}


def _training_nats_event_name(level: str, message: str, extra: dict[str, Any]) -> str:
    """Map one API training ``publish_log`` call to a catalogue event name."""
    msg = message.lower()
    if level == "error":
        return "training.failed"
    if "stop requested" in msg or "terminating" in msg:
        return "training.failed"
    # Epoch lines are progress, not completion — check before "completed".
    if "epoch" in msg:
        return "training.progress"
    if "finished successfully" in msg or "worker finished" in msg:
        return "training.completed"
    if "starting" in msg or "prepar" in msg or "creating" in msg:
        return "training.started"
    return "training.progress"


if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False

ALLOWED_MODELS = (
    "yolo26n", "yolo26s", "yolo26m",
    "yolov8n", "yolov8s", "yolov8m",
)

TRAINING_DEADLINE_SECONDS = get_tunables().training_deadline_seconds
TRAINING_HEARTBEAT_SECONDS = get_tunables().training_heartbeat_seconds
TRAINING_TERMINAL_STATUSES = {"COMPLETED", "FAILED", "CANCELLED"}

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# Re-exported under the old names (tests and callers import them from here).
_parse_epoch_metrics = parse_epoch_metrics
_named_metric_value = named_metric_value


class _TrainingRunListener:
    """Adapts RunService lifecycle hooks to TrainingService (queue dispatch)."""

    def __init__(self, service: "TrainingService") -> None:
        self._service = service

    async def on_progress(self, run) -> None:
        await self._service._on_run_progress(run)

    async def on_completed(self, run) -> None:
        await self._service._on_run_completed(run)

    async def on_failed(self, run) -> None:
        await self._service._on_run_failed(run)

    async def on_cancelled(self, run) -> None:
        await self._service._on_run_cancelled(run)


class TrainingService:
    def __init__(self, container: Container) -> None:
        self._c = container
        self._jobs = container.services["job"]
        self._dataset = container.services["dataset"]
        self._steps = container.services["steps"]
        # In-memory working set: run_id -> run dict. Mirrors the table for the
        # process lifetime; the table is authoritative on reads.
        self._runs: dict[str, dict[str, Any]] = {}
        self._loaded = False
        # run_id -> tenant_id (the owning job's user_id). Resolved lazily once
        # per run so the hot publish path never does a table read.
        self._run_tenant: dict[str, str] = {}

    # -- working set --------------------------------------------------------

    def _ensure_loaded_sync(self) -> None:
        if self._loaded:
            return
        # Only add runs not already in the working set. A live run's in-memory
        # state (e.g. the per-epoch ``metrics`` series, which is not persisted
        # to the table) must not be clobbered by a stale table read.
        for entity in self._c.training_repo.list_runs():
            run_id = entity["RowKey"]
            if run_id in self._runs:
                continue
            self._runs[run_id] = entities.training_run_from_entity(entity)
        self._loaded = True

    async def _ensure_loaded(self) -> None:
        await asyncio.to_thread(self._ensure_loaded_sync)

    def mark_interrupted(self) -> int:
        """Restart recovery: a run still PREPARING/TRAINING/CANCELLING when the
        API last exited has no live orchestrator and would show as running
        forever. Mark it FAILED (CANCELLED if a stop was pending). Returns the
        number of runs changed."""
        self._ensure_loaded_sync()
        now = _now_iso()
        changed = 0
        for run_id, run in self._runs.items():
            status = str(run.get("status", "")).upper()
            if status in TRAINING_TERMINAL_STATUSES:
                continue
            cancelling = status == "CANCELLING"
            run["status"] = "CANCELLED" if cancelling else "FAILED"
            run["error"] = (
                "Training stopped by user." if cancelling
                else "Training was interrupted by a server restart."
            )
            run["finishedAt"] = run.get("finishedAt") or now
            self._c.training_repo.upsert_run(entities.training_run_to_entity(run_id, run))
            changed += 1
        return changed

    def _get_run(self, run_id: str) -> dict[str, Any] | None:
        return self._runs.get(run_id)

    # -- persistence --------------------------------------------------------

    async def _persist_run(self, run_id: str) -> None:
        run = self._runs.get(run_id)
        if run is None:
            return
        entity = entities.training_run_to_entity(run_id, run)
        await asyncio.to_thread(self._c.training_repo.upsert_run, entity)

    async def _update_run(self, run_id: str, persist: bool = True, **patch: Any) -> None:
        is_new = run_id not in self._runs
        run = self._runs.setdefault(
            run_id, {"status": "PREPARING", "percent": 0.0, "modelPath": None, "error": None}
        )
        previous_status = None if is_new else run.get("status")
        run.update(patch)
        if (
            str(run.get("status", "")).upper() in TRAINING_TERMINAL_STATUSES
            and not run.get("finishedAt")
        ):
            run["finishedAt"] = _now_iso()
        # Persist status transitions (and terminal states); percent-only ticks
        # are deliberately not persisted (they would hammer the table).
        if persist and patch.get("status") is not None and patch["status"] != previous_status:
            await self._persist_run(run_id)

    # -- log stream ---------------------------------------------------------

    async def publish_log(
        self,
        run_id: str,
        message: str,
        level: str = "info",
        done: bool = False,
        source: str = "tracking-api",
        timestamp: str | None = None,
        progress_only: bool = False,
        **extra: Any,
    ) -> None:
        """Forward one API-originated training log event to the common
        pipeline (NATS) and the backend console.

        The Log Gateway (and the archiver) are the consumers — there is no
        in-memory stream anymore (the old WS endpoint was removed in Phase 6).
        Worker-originated epoch/progress lines are not forwarded here: the
        training worker poller already publishes the curated training.* events
        (plan §3.6).
        """
        run = self._runs.get(run_id)
        percent = round(run.get("percent", 0.0), 2) if run else 0.0
        # ``extra["status"]`` may carry a terminal override (e.g. "cancelled"
        # from ``_finish_cancelled_run``); otherwise use the run's current
        # stage (PREPARING / TRAINING / …).
        status = extra.get("status") or (
            str(run.get("status", "")).upper() if run else None
        )
        if message.strip():
            log_level = {
                "debug": logging.DEBUG, "info": logging.INFO, "warn": logging.WARNING,
                "warning": logging.WARNING, "error": logging.ERROR, "success": logging.INFO,
            }.get(level.lower(), logging.INFO)
            logger.log(log_level, "Training run %s [%s]: %s", run_id, source, message)
        await self._forward_training_to_nats(
            run_id, level, message, source, extra,
            percent=percent, status=status,
        )
        await self._publish_realtime(run_id, run, message, level, done, progress_only, percent, status, extra)

    async def _publish_realtime(
        self, run_id, run, message, level, done, progress_only, percent, status, extra=None,
    ) -> None:
        """Mirror the event into the parent job's live stream (plan 04)."""
        events = self._c.events
        job_id = run.get("annotationJobId") if run else None
        if events is None or not job_id:
            return
        tenant = await self._resolve_run_tenant(run_id)
        event_type = "progress" if progress_only else "log"
        name = "training.progress" if progress_only else (
            ("training.failed" if level == "error" else "training.completed") if done else "training.output"
        )
        data: dict[str, Any] = {"percent": percent, "stage": "training", "runId": run_id}
        if status:
            data["trainingStatus"] = str(status)
        if done:
            # The training view finishes from this event, so it carries the outcome.
            data["modelPath"] = (extra or {}).get("modelPath")
            data["error"] = (extra or {}).get("error")
        await events.publish(int(tenant) if tenant and str(tenant).isdigit() else None, {
            "jobId": str(job_id), "attemptId": run_id, "scope": "training", "type": event_type,
            "level": level, "event": name, "message": message, "data": data,
        })

    async def _resolve_run_tenant(self, run_id: str) -> str | None:
        """The owning job's user_id for a run, cached per run (no table read
        on the hot publish path)."""
        cached = self._run_tenant.get(run_id)
        if cached is not None:
            return cached
        run = self._runs.get(run_id)
        job_id = run.get("annotationJobId") if isinstance(run, dict) else None
        tenant: str | None = None
        if job_id:
            job = await self._jobs.get_job(str(job_id))
            if job is not None and job.user_id:
                tenant = str(job.user_id)
        if tenant is not None:
            self._run_tenant[run_id] = tenant
        return tenant

    async def _forward_training_to_nats(
        self,
        run_id: str,
        level: str,
        message: str,
        source: str,
        extra: dict[str, Any],
        *,
        percent: float | None = None,
        status: str | None = None,
    ) -> None:
        """Forward one API-originated training log event to NATS. No-op when
        the publisher is not running or the event came from the worker.
        Never raises — logging must not take the API down."""
        if source not in _TRAINING_API_SOURCES:
            return
        publisher = get_publisher()
        if publisher is None:
            return
        try:
            event = _training_nats_event_name(level, message, extra)
            nats_level = _LEVEL_TO_NATS.get(level.lower(), "info")
            tenant_id = await self._resolve_run_tenant(run_id)
            metadata: dict[str, Any] = {"source": source}
            # Progress percent (drives the frontend bar) + the run's current
            # stage (PREPARING/TRAINING/…) + the terminal modelPath (the
            # trained weights location) — forwarded so the Log Gateway
            # consumer can render them without a round-trip.
            if isinstance(percent, (int, float)):
                metadata["percent"] = percent
            if status:
                metadata["status"] = status
            if extra.get("modelPath"):
                metadata["modelPath"] = str(extra["modelPath"])
            ev = build_event(
                _TRAINING_LOG_SERVICE, nats_level, event, message,
                job_id=run_id, tenant_id=tenant_id, **metadata,
            )
            publisher.enqueue(ev)
        except Exception:  # noqa: BLE001 - logging must never take the API down
            pass

    # -- queries ------------------------------------------------------------

    async def get_run_job_id(self, run_id: str) -> str | None:
        """The annotation job a run belongs to (for ownership checks), or
        ``None`` when the run is unknown."""
        await self._ensure_loaded()
        run = self._runs.get(run_id)
        if not isinstance(run, dict):
            return None
        job_id = run.get("annotationJobId")
        return str(job_id) if job_id else None

    async def list_runs(self, job_ids: set[str] | None = None) -> list[dict[str, Any]]:
        """All known training runs, newest first. ``job_ids`` restricts the
        list to runs of the given jobs (user-scoping: the caller passes the
        set of their own job ids); ``None`` keeps the unscoped view."""
        await self._ensure_loaded()
        runs = [
            {
                "runId": run_id,
                "status": str(run.get("status", "UNKNOWN")).upper(),
                "percent": round(float(run.get("percent", 0.0)), 2),
                "jobId": run.get("annotationJobId"),
                "modelId": run.get("modelId"),
                "modelPath": run.get("modelPath"),
                "error": run.get("error"),
                "startedAt": run.get("startedAt"),
                "finishedAt": run.get("finishedAt"),
            }
            for run_id, run in self._runs.items()
            if isinstance(run, dict)
            and (job_ids is None or run.get("annotationJobId") in job_ids)
        ]
        runs.sort(key=lambda r: r.get("startedAt") or "", reverse=True)
        return runs

    async def get_run_metrics(self, run_id: str) -> dict[str, Any] | None:
        await self._ensure_loaded()
        run = self._runs.get(run_id)
        if run is None:
            return None
        metrics = run.get("metrics")
        if not isinstance(metrics, list):
            metrics = []
        return {
            "runId": run_id,
            "status": str(run.get("status", "UNKNOWN")).upper(),
            "modelPath": run.get("modelPath"),
            "error": run.get("error"),
            "finalMetrics": run.get("finalMetrics"),
            "epochs": [
                {"epoch": p.get("epoch"), "boxLoss": p.get("boxLoss"), "map5095": p.get("map5095")}
                for p in metrics
                if isinstance(p, dict)
            ],
        }

    @staticmethod
    def training_link_cache_key(job_id: str) -> str:
        return f"job:training:{job_id}"

    async def _record_training_link(self, job_id: str, run_id: str, completed: bool) -> None:
        entity = entities.job_training_to_entity(job_id, run_id, completed, _now_iso())
        await asyncio.to_thread(self._c.training_repo.upsert_link, entity)
        # Write-through invalidation (plan §5.3) — TTL is the backstop.
        await self._c.cache.delete(self.training_link_cache_key(job_id))

    # -- commands -----------------------------------------------------------

    async def start_training(
        self, job_id: str, model_id: str, epochs: int, batch_size: int, image_size: int
    ) -> str:
        if model_id not in ALLOWED_MODELS:
            raise ValueError(f"modelId must be one of {', '.join(ALLOWED_MODELS)}")
        job = await self._jobs.get_job(job_id)
        if job is None:
            raise KeyError("job")
        dataset_dir = self._dataset.dataset_dir_for(job_id)
        if dataset_dir is None:
            raise KeyError("dataset")

        effective_labels = await asyncio.to_thread(self._count_effective_labels, dataset_dir)
        if effective_labels == 0:
            raise ValueError("empty-dataset")

        run_id = f"train-{uuid.uuid4().hex}"
        data_dir = self._export_dest_dir(run_id)
        data_dir.mkdir(parents=True, exist_ok=True)

        await self._update_run(
            run_id,
            status="PREPARING",
            percent=0.0,
            annotationJobId=job_id,
            modelId=model_id,
            startedAt=_now_iso(),
        )
        spawn(
            self._run_training_job(run_id, job_id, model_id, epochs, batch_size, image_size),
            name=f"training-{run_id}",
        )
        return run_id

    async def stop_training(self, run_id: str) -> str:
        await self._ensure_loaded()
        run = self._runs.get(run_id)
        if run is None:
            raise KeyError("run")
        status = str(run.get("status", "")).upper()
        if status in {"COMPLETED", "FAILED"}:
            raise RuntimeError(f"already-{status.lower()}")
        if status in {"CANCELLING", "CANCELLED"}:
            return status.lower()
        await self._update_run(run_id, status="CANCELLING", error="Training stopped by user.")
        worker_dir = Path(self._c.settings.tracking_jobs_dir)
        worker_dir.mkdir(parents=True, exist_ok=True)
        (worker_dir / f"{run_id}.stop").touch()
        runs = self._c.services.get("runs")
        if runs is not None and self._queue_dispatch_enabled():
            from foundry_api.dispatch.service import RunConflict, RunNotFound

            try:
                await runs.request_cancel(str(run.get("annotationJobId")), run_id)
            except (RunConflict, RunNotFound):
                pass  # not dispatched yet (still preparing): the prep loop sees CANCELLING
        await self.publish_log(run_id, "Stop requested; terminating the training worker.", "warning")
        return "cancelling"

    # -- paths / helpers ----------------------------------------------------

    def _upload_root(self) -> Path:
        return Path(self._c.settings.upload_dir)

    def _export_dest_dir(self, run_id: str) -> Path:
        return self._upload_root() / "training" / run_id / "data"

    def _count_effective_labels(self, dataset_dir: Path) -> int:
        """Frames that will actually be trained on (overrides + exclusions
        applied) — same rules as ``training_prep.copy_dataset_labels``."""
        labels_dir = dataset_dir / "labels"
        if not labels_dir.is_dir():
            return 0
        overrides = load_box_overrides(dataset_dir)
        exclusions = load_exclusions(dataset_dir)
        width, height = training_prep.preview_size(dataset_dir)
        return sum(
            1
            for label_file in labels_dir.glob("*.txt")
            if training_prep.effective_label_text(
                dataset_dir, label_file, overrides, exclusions, width, height
            )
            is not None
        )

    async def _finalize_completed(
        self, run_id: str, job_id: str, model_path: str | None, metrics: Any
    ) -> None:
        await self._update_run(
            run_id, status="COMPLETED", percent=100.0, modelPath=model_path, finalMetrics=metrics,
        )
        await self._record_training_link(job_id, run_id, completed=True)
        try:
            await self._steps.record_step(job_id, "train")
        except Exception:  # noqa: BLE001
            logger.exception("Failed to record train step for run %s", run_id)
        await self._persist_run(run_id)
        await self.publish_log(run_id, "Deleting dataset to free space.", "info")
        self._delete_export_dir(run_id)
        await self.publish_log(
            run_id,
            "Training complete \u2014 the best model is ready to download.",
            "success",
            done=True,
            status="completed",
            modelPath=model_path,
            error=None,
        )

    async def _finalize_failed(self, run_id: str, safe_error: str) -> None:
        await self._update_run(run_id, status="FAILED", percent=0.0, error=safe_error)
        await self.publish_log(run_id, "Deleting dataset to free space.", "info")
        self._delete_export_dir(run_id)
        await self.publish_log(
            run_id, safe_error, "error", done=True, status="failed", modelPath=None, error=safe_error,
        )

    # -- durable dispatch (plan 03) -------------------------------------------------

    def _queue_dispatch_enabled(self) -> bool:
        return self._c.settings.dispatch_mode == "queue" and self._c.services.get("runs") is not None

    def register_run_listener(self) -> None:
        runs = self._c.services.get("runs")
        if runs is not None:
            runs.add_listener(JobKind.TRAINING_RUN, _TrainingRunListener(self))

    async def _on_run_progress(self, run) -> None:
        if run.attempt_id not in self._runs:
            await self._ensure_loaded()
        if run.attempt_id not in self._runs:
            return
        patch_values: dict[str, Any] = {"percent": run.progress}
        metrics = run.result.get("metrics")
        if isinstance(metrics, list):
            patch_values["metrics"] = metrics
        await self._update_run(run.attempt_id, persist=False, **patch_values)
        await self.publish_log(run.attempt_id, "", progress_only=True)

    async def _on_run_completed(self, run) -> None:
        if isinstance(run.result.get("metrics"), list):
            await self._update_run(run.attempt_id, persist=False, metrics=run.result["metrics"])
        metrics = run.result.get("metrics_final")
        await self._finalize_completed(run.attempt_id, run.job_id, run.result.get("modelPath"), metrics)

    async def _on_run_failed(self, run) -> None:
        await self._finalize_failed(run.attempt_id, run.error or TRAINING_FAILED)

    async def _on_run_cancelled(self, run) -> None:
        await self._finish_cancelled_run(run.attempt_id)

    async def _finish_cancelled_run(self, run_id: str, message: str = "Training stopped by user.") -> None:
        await self._update_run(run_id, status="CANCELLED", error=message)
        await self.publish_log(run_id, "Deleting dataset to free space.", "info")
        self._delete_export_dir(run_id)
        await self.publish_log(run_id, message, "warning", done=True, status="cancelled", modelPath=None, error=message)

    def _delete_export_dir(self, run_id: str) -> None:
        data_dir = self._export_dest_dir(run_id)
        try:
            if data_dir.is_dir():
                import shutil
                shutil.rmtree(data_dir, ignore_errors=True)
        except Exception:  # noqa: BLE001
            logger.exception("Failed to delete export dir for run %s", run_id)

    async def has_active_run(self, job_id: str) -> bool:
        """True when any non-terminal training run belongs to ``job_id``."""
        await self._ensure_loaded()
        return any(
            run.get("annotationJobId") == job_id
            and str(run.get("status", "")).upper() not in TRAINING_TERMINAL_STATUSES
            for run in self._runs.values()
        )

    async def delete_runs_for_job(self, job_id: str) -> list[str]:
        """Delete every (finished) training run of a job: table rows, model
        artifacts in Blob and local export dirs. Returns blob prefixes that
        could not be deleted."""
        await self._ensure_loaded()
        orphaned: list[str] = []
        container = self._c.settings.blob.training_container
        for run_id in [
            rid for rid, run in self._runs.items() if run.get("annotationJobId") == job_id
        ]:
            if self._c.blob_client is not None:
                try:
                    await asyncio.to_thread(
                        self._c.blob_client.delete_prefix, container, keys.training_prefix(run_id)
                    )
                except Exception:  # noqa: BLE001 - reported, never blocks the delete
                    logger.warning("Failed to delete training artifacts for run %s", run_id, exc_info=True)
                    orphaned.append(f"{container}/{keys.training_prefix(run_id)}")
            await asyncio.to_thread(self._delete_export_dir, run_id)
            await asyncio.to_thread(self._c.training_repo.delete_run, run_id)
            self._runs.pop(run_id, None)
        return orphaned

    def _run_cancel_requested(self, run_id: str) -> bool:
        return self._runs.get(run_id, {}).get("status") in {"CANCELLING", "CANCELLED"}

    async def _run_training_job(
        self,
        run_id: str,
        job_id: str,
        model_id: str,
        epochs: int,
        batch_size: int,
        image_size: int,
    ) -> None:
        """Background task: prepare the local dataset, dispatch to the GPU worker, stream."""

        data_dir = self._export_dest_dir(run_id)
        request_file = Path(self._c.settings.tracking_jobs_dir) / f"{run_id}.train.json"
        result_file = Path(self._c.settings.tracking_jobs_dir) / f"{run_id}.result.json"
        log_file = Path(self._c.settings.tracking_jobs_dir) / f"{run_id}.log.jsonl"
        stop_file = Path(self._c.settings.tracking_jobs_dir) / f"{run_id}.stop"

        loop = asyncio.get_running_loop()
        try:
            await self._update_run(run_id, status="PREPARING", percent=0.0)
            await self.publish_log(run_id, f"Preparing local dataset for job {job_id}…")

            dataset_dir = self._dataset.dataset_dir_for(job_id)
            if dataset_dir is None:
                raise RuntimeError(f"Job {job_id} has no dataset to train on")

            job = self._jobs.get_live(job_id)
            # The source video is job-anchored in blob (``videos/{job_id}/{video_file}``);
            # stage a local copy for the image rebuild.
            video_path: Path | None = None
            if job is not None and job.video_file and self._c.staging is not None:
                try:
                    video_path = await asyncio.to_thread(
                        self._c.staging.stage_video, job_id, job.video_file
                    )
                except (FileNotFoundError, Exception) as exc:  # noqa: BLE001
                    logger.warning("Could not stage source video for job %s: %s", job_id, exc)
                    video_path = None
            if video_path is None or not video_path.is_file():
                raise RuntimeError(
                    f"The local source video for job {job_id} is no longer available. "
                    "Training requires the source video to rebuild the training images."
                )

            PREP_LABELS_PERCENT = 5.0
            PREP_EXTRACT_END_PERCENT = 95.0

            async def set_preparing_percent(fraction: float) -> None:
                percent = round(min(1.0, max(0.0, fraction)) * PREP_EXTRACT_END_PERCENT, 2)
                await self._update_run(run_id, percent=percent, persist=False)
                await self.publish_log(run_id, "", progress_only=True)

            def on_extract_progress(frames_done: int, total_frames: int) -> None:
                fraction = (
                    PREP_LABELS_PERCENT
                    + (frames_done / max(1, total_frames))
                    * (PREP_EXTRACT_END_PERCENT - PREP_LABELS_PERCENT)
                ) / 100.0
                if frames_done >= total_frames:
                    return run_coroutine_threadsafe(set_preparing_percent(fraction), loop)
                loop.call_soon_threadsafe(loop.create_task, set_preparing_percent(fraction))

            data_dir.mkdir(parents=True, exist_ok=True)
            label_count, kept_frames = await asyncio.to_thread(
                training_prep.copy_dataset_labels, dataset_dir, data_dir
            )
            if label_count == 0:
                raise RuntimeError(
                    "The dataset has no usable labels after review overrides — "
                    "every annotated frame was excluded or had all of its objects "
                    "deleted. Restore frames in Review before training."
                )
            await self.publish_log(
                run_id, f"Copied {label_count} YOLO label files (review overrides applied)."
            )
            await set_preparing_percent(PREP_LABELS_PERCENT / 100.0)
            training_yaml = await asyncio.to_thread(
                training_prep.write_training_data_yaml, data_dir, dataset_dir
            )
            await self.publish_log(run_id, "Wrote data.yaml for the local dataset.")

            if self._run_cancel_requested(run_id):
                stop_file.unlink(missing_ok=True)
                await self._finish_cancelled_run(run_id)
                return

            await self.publish_log(
                run_id,
                f"Rebuilding training images from the locally stored source video "
                f"({len(kept_frames)} annotated frames)…",
            )
            image_count, last_extract_tick = await asyncio.to_thread(
                training_prep.materialize_training_images, data_dir, video_path, on_extract_progress
            )
            if last_extract_tick is not None:
                await asyncio.wrap_future(last_extract_tick)
            await self.publish_log(run_id, f"Prepared {image_count} local training images.")
            await self.publish_log(run_id, "Creating the train/validation split…")
            validation_count, independent_validation = await asyncio.to_thread(
                training_prep.ensure_train_val_split, data_dir, training_yaml
            )
            await set_preparing_percent(1.0)
            if independent_validation:
                await self.publish_log(
                    run_id,
                    f"Created a deterministic train/validation split "
                    f"({image_count - validation_count} train, {validation_count} validation images).",
                )
            else:
                await self.publish_log(
                    run_id,
                    "Only one labeled image is available; using it for both training and validation. "
                    "Validation metrics will not indicate generalization.",
                    "warn",
                )

            data_size = await asyncio.to_thread(
                lambda: sum(f.stat().st_size for f in data_dir.rglob("*") if f.is_file())
            )
            await self.publish_log(run_id, f"Dataset prepared ({data_size / (1024 * 1024):.1f} MB).")
            if self._c.staging is None:
                raise RuntimeError("Blob staging is not configured")
            training_container = self._c.settings.blob.training_container
            training_prefix = keys.training_key(run_id, "input/")
            await asyncio.to_thread(
                self._c.staging.publish_directory,
                training_container,
                training_prefix,
                data_dir,
            )
            await self.publish_log(
                run_id,
                f"Published prepared dataset to Blob Storage ({training_container}/{training_prefix}).",
            )
            self._delete_export_dir(run_id)

            worker_dir = Path(self._c.settings.tracking_jobs_dir)
            worker_dir.mkdir(parents=True, exist_ok=True)
            if self._run_cancel_requested(run_id):
                stop_file.unlink(missing_ok=True)
                await self._finish_cancelled_run(run_id)
                return
            # Owning user of the parent job (plan §3.1); the training worker
            # stamps it on its NATS events. One lookup per run (not per tick).
            job = await self._jobs.get_job(job_id)
            request_payload = {
                "run_id": run_id,
                "tenant_id": str(job.user_id) if (job is not None and job.user_id) else None,
                "data_container": training_container,
                "data_prefix": training_prefix,
                "artifact_container": training_container,
                "artifact_key": keys.training_key(run_id, "models/best.pt"),
                "modelId": model_id,
                "task": "detect",
                "epochs": epochs,
                "batchSize": batch_size,
                "imgsz": image_size,
            }
            if self._queue_dispatch_enabled():
                # Durable dispatch (plan 03): enqueue and return. Progress,
                # completion and failure arrive via the run listener below.
                await self._update_run(run_id, status="TRAINING", percent=0.0)
                await self.publish_log(
                    run_id,
                    f"Queued DETECT training run with base model '{model_id}' "
                    f"({epochs} epochs, batch {batch_size}).",
                )
                await self._c.services["runs"].start_run(
                    job_id, JobKind.TRAINING_RUN, job.user_id if job is not None else 0,
                    request_payload, attempt_id=run_id,
                )
                return

            training_prep.write_json_atomically(request_file, request_payload)
            await self._update_run(run_id, status="TRAINING", percent=0.0)
            await self.publish_log(
                run_id,
                f"Queued DETECT training run with base model '{model_id}' "
                f"({epochs} epochs, batch {batch_size}).",
            )

            published_log_lines = 0
            last_progress_emit = 0.0
            training_started_at = loop.time()
            next_heartbeat_at = training_started_at + TRAINING_HEARTBEAT_SECONDS
            last_worker_message = "training worker has not reported a new phase yet"

            log_tail = JsonlTail(log_file)

            async def publish_worker_logs() -> None:
                nonlocal last_worker_message, published_log_lines, last_progress_emit
                new_lines = log_tail.read_new_lines()
                published_log_lines += len(new_lines)
                for raw in new_lines:
                    try:
                        entry = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    percent = entry.get("percent")
                    if isinstance(percent, (int, float)):
                        await self._update_run(run_id, percent=float(percent), persist=False)
                        now = asyncio.get_running_loop().time()
                        if now - last_progress_emit > 0.5:
                            await self.publish_log(run_id, "", progress_only=True)
                            last_progress_emit = now
                    if entry.get("curated") is not True:
                        continue
                    message = str(entry.get("message", "")).strip()
                    if not message:
                        continue
                    last_worker_message = message
                    epoch_metrics = _parse_epoch_metrics(message)
                    if epoch_metrics is not None:
                        metrics = self._runs.setdefault(run_id, {}).setdefault("metrics", [])
                        if not metrics or metrics[-1].get("epoch") != epoch_metrics["epoch"]:
                            metrics.append(epoch_metrics)
                    # The worker poller already publishes the curated
                    # training.* events to NATS (plan §3.6); re-forwarding
                    # them here would duplicate every worker line. We only
                    # track progress, epoch metrics, and the heartbeat text.

            deadline = training_started_at + TRAINING_DEADLINE_SECONDS
            while not result_file.is_file():
                await publish_worker_logs()
                now = loop.time()
                if now >= deadline:
                    raise RuntimeError("Training service timed out")
                if now >= next_heartbeat_at:
                    elapsed_seconds = int(now - training_started_at)
                    await self.publish_log(
                        run_id,
                        f"Training worker is still running ({elapsed_seconds // 60}m "
                        f"{elapsed_seconds % 60}s elapsed); latest worker update: "
                        f"{last_worker_message}",
                    )
                    next_heartbeat_at = now + TRAINING_HEARTBEAT_SECONDS
                await asyncio.sleep(0.5)
            await publish_worker_logs()

            worker_result = json.loads(result_file.read_text(encoding="utf-8"))
            result_file.unlink(missing_ok=True)
            request_file.unlink(missing_ok=True)

            if self._run_cancel_requested(run_id) or worker_result.get("status") == "cancelled":
                await self._finish_cancelled_run(run_id)
            elif worker_result.get("status") == "completed" or worker_result.get("returncode") == 0:
                await self._finalize_completed(
                    run_id, job_id, worker_result.get("modelPath"), worker_result.get("metrics")
                )
            else:
                # The worker's raw error stays in server logs only.
                raw_error = worker_result.get("error") or "Training worker failed"
                logger.error("Training run %s failed in worker: %s", run_id, raw_error)
                await self._finalize_failed(run_id, classify_training_error(raw_error))
        except Exception as exc:  # noqa: BLE001
            if self._run_cancel_requested(run_id):
                logger.info("Training run %s cancelled while processing", run_id)
                if not request_file.is_file():
                    stop_file.unlink(missing_ok=True)
                await self._finish_cancelled_run(run_id)
                return
            logger.exception("Training run %s failed", run_id)
            await self._update_run(run_id, status="FAILED", percent=0.0, error=TRAINING_FAILED)
            self._delete_export_dir(run_id)
            await self.publish_log(
                run_id,
                TRAINING_FAILED,
                "error",
                done=True,
                status="failed",
                modelPath=None,
                error=TRAINING_FAILED,
            )


__all__ = ["TrainingService"]
