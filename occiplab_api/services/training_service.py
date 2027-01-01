"""TrainingService: training-run lifecycle (behavior-preserving extraction).

Run state lives in the ``trainingruns`` table (one row per run) — this
replaces the in-memory ``training_runs`` dict + ``runs.json`` mirror. The
job -> training linkage lives in ``jobtraining``. Runs are
dispatched through the durable queue; progress arrives via the run listener.

Percent-only ticks are NOT persisted (same rule as the old ``runs.json``):
only status transitions + a throttled percent are written, so a long run does
not hammer the table.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

from cvf_core.blob import keys
from cvf_core.domain.catalog import load_catalog
from cvf_core.domain.dataset_views import layout_needs
from cvf_core.domain.licences import licence_files
from cvf_core.domain.state_machine import RunState
from cvf_core.domain.training_contract import load_training_contract
from cvf_core.domain.training_results import (
    MAX_DOCUMENT_BYTES,
    METRICS_SERIES,
    SAMPLE_PREDICTIONS,
    parse_result_document,
)
from cvf_core.queue.messages import JobKind
from occiplab_api.activity import publish_run_end
from occiplab_api.audit import audit
from occiplab_api.compute.placement import Placement
from occiplab_api.config.container import Container
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.errors import TRAINING_FAILED
from occiplab_api.model_visibility import is_published
from occiplab_api.progress import overall_percent
from occiplab_api.storage import entities

logger = logging.getLogger(__name__)

if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False

ALLOWED_MODELS = load_catalog().training_model_ids

TRAINING_CONTRACT = load_training_contract()

TRAINING_TERMINAL_STATUSES = {"COMPLETED", "FAILED", "CANCELLED"}

# How long a completed run may spend storing its licence files before the API moves on.
LICENSE_STORAGE_TIMEOUT_SECONDS = 20

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)

def _known_document_types(values: Any) -> list[str]:
    """The contract-known document types in a worker result's ``results`` list, in order, without duplicates."""
    if not isinstance(values, list):
        return []
    known = set(TRAINING_CONTRACT.document_type_ids)
    seen: dict[str, None] = {}
    for item in values:
        if isinstance(item, str) and item in known:
            seen[item] = None
    return list(seen)[: len(known)]

def _epoch_view(point: dict[str, Any]) -> dict[str, Any]:
    """One epoch point for the API: the epoch, the legacy ``boxLoss`` (the point's own, else its
    ``trainBoxLoss``) and the contract metric ids the point carries as numbers. ``boxLoss`` and
    ``map5095`` are always present, ``None`` when the point has no number for them."""
    view: dict[str, Any] = {}
    if "epoch" in point:
        view["epoch"] = point["epoch"]
    box_loss = point.get("boxLoss")
    if not _is_number(box_loss):
        box_loss = point.get("trainBoxLoss")
    view["boxLoss"] = box_loss if _is_number(box_loss) else None
    map5095 = point.get("map5095")
    view["map5095"] = map5095 if _is_number(map5095) else None
    for metric_id in TRAINING_CONTRACT.metric_ids:
        if metric_id in ("boxLoss", "map5095"):
            continue  # Already handled above.
        value = point.get(metric_id)
        if _is_number(value):
            view[metric_id] = value
    return view

def run_number(run: dict[str, Any]) -> int | None:
    """The person's number of a run (1, 2, 3 ...), or None until it has been given one."""
    value = run.get("runNumber")
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def effective_name(run: dict[str, Any]) -> str:
    """What a model is called: the name its owner gave it, else the base model and the run number (``yolo26n-28``)."""
    custom = run.get("name")
    if isinstance(custom, str) and custom.strip():
        return custom.strip()
    base = str(run.get("modelId") or "").strip()
    number = run_number(run)
    if base and number is not None:
        return f"{base}-{number}"
    return base or (f"model-{number}" if number is not None else "model")


def run_family(run: dict[str, Any]) -> str:
    """The run's training family: its settings, else the base model's, else the contract's first family."""
    settings = run.get("settings")
    family = settings.get("family") if isinstance(settings, dict) else None
    if isinstance(family, str) and family:
        return family
    model = load_catalog().training_model(run.get("modelId"))
    if model is not None:
        return model.family
    return TRAINING_CONTRACT.families[0].id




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
        # In-memory working set: run_id -> run dict. Mirrors the table for the
        # process lifetime; the table is authoritative on reads.
        self._runs: dict[str, dict[str, Any]] = {}
        self._loaded = False
        # run_id -> tenant_id (the owning job's user_id). Resolved lazily once
        # per run so the hot publish path never does a table read.
        self._run_tenant: dict[str, str] = {}
        # One lock per person so two requests never fill in that person's numbers at once.
        # Numbering and renaming assume ONE API process: the lock and the working set live in memory. (The table row is
        # re-read before a number is given, so a second process can at worst skip a counter value, but it is not supported.)
        self._number_locks: dict[str, asyncio.Lock] = {}
        # Runs whose job is gone: nobody can be found as their owner except through a dataset that still names the job.
        self._no_tenant: set[str] = set()

    # -- accessors ----------------------------------------------------------

    @property
    def _training_repo(self):
        if self._c.training_repo is None:
            raise RuntimeError("training repository is not configured")
        return self._c.training_repo

    @property
    def _blob(self):
        if self._c.blob_client is None:
            raise RuntimeError("blob client is not configured")
        return self._c.blob_client

    # -- working set --------------------------------------------------------

    def _ensure_loaded_sync(self) -> None:
        if self._loaded:
            return
        # Only add runs not already in the working set. A live run's in-memory
        # state (e.g. the per-epoch ``metrics`` series, which is not persisted
        # to the table) must not be clobbered by a stale table read.
        for entity in self._training_repo.list_runs():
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
            self._training_repo.upsert_run(entities.training_run_to_entity(run_id, run))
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
        await asyncio.to_thread(self._training_repo.upsert_run, entity)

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
       .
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
        await self._publish_realtime(run_id, run, message, level, done, progress_only, percent, status, extra)

    async def _publish_realtime(
        self, run_id, run, message, level, done, progress_only, percent, status, extra=None,
    ) -> None:
        """Mirror the event into the parent job's live stream."""
        events = self._c.events
        job_id = run.get("annotationJobId") if run else None
        if events is None or not job_id:
            return
        tenant = await self._resolve_run_tenant(run_id)
        event_type = "progress" if progress_only else "log"
        name = "training.progress" if progress_only else (
            ("training.failed" if level == "error" else "training.completed") if done else "training.output"
        )
        if progress_only:
            # The worker's own events carry the overall percent (the internal
            # events route converts them), and the publisher keeps one rising
            # percent per attempt. Publishing the raw stage-local figure here
            # would put the two on different scales and make it drop the
            # worker's lower-looking events together with their time left.
            percent = overall_percent(RunState.RUNNING, str((extra or {}).get("stage") or "training"), percent)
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

    # -- run numbers --------------------------------------------------------

    def _assign_number_sync(self, run_id: str, user_id: str) -> int | None:
        """Give a run its number unless its stored row already has one (the table is authoritative); persist it at once."""
        row = self._training_repo.get_run(run_id)
        if row is None:
            return None
        existing = row.get("runNumber")
        if isinstance(existing, int) and not isinstance(existing, bool) and existing > 0:
            return existing
        counter = self._c.counter_repo
        if counter is None:
            return None
        number = int(counter.allocate(f"run-number-{user_id}", 1))
        self._training_repo.upsert_run({"PartitionKey": "runs", "RowKey": run_id, "runNumber": number})
        return number

    def _number_lock(self, user_id: int | str) -> asyncio.Lock:
        return self._number_locks.setdefault(str(user_id), asyncio.Lock())

    def _may_be_mine(self, run_id: str, run: dict[str, Any], uid: str, extra_job_ids: set[str] | None) -> bool:
        """Whether an unnumbered run could be this person's, judged from what is already known (no reads)."""
        if extra_job_ids and run.get("annotationJobId") in extra_job_ids:
            return True
        if run_id in self._no_tenant:
            return False
        tenant = self._run_tenant.get(run_id)
        return tenant is None or tenant == uid

    async def ensure_numbers(self, user_id: int | str, extra_job_ids: set[str] | None = None) -> None:
        """Number the person's runs that have none yet, oldest first. Safe to repeat and to run twice at once: a number that
        exists is never changed. ``extra_job_ids`` are jobs that are gone but still named by the person's datasets."""
        await self._ensure_loaded()
        uid = str(user_id)
        if not any(
            isinstance(r, dict) and run_number(r) is None and self._may_be_mine(rid, r, uid, extra_job_ids)
            for rid, r in self._runs.items()
        ):
            return
        async with self._number_lock(user_id):
            await self._fill_numbers(uid, extra_job_ids)

    async def _fill_numbers(self, uid: str, extra_job_ids: set[str] | None = None) -> None:
        """The work of :meth:`ensure_numbers`; the caller holds the person's lock."""
        mine: list[tuple[str, str]] = []
        for run_id, run in list(self._runs.items()):
            if not isinstance(run, dict) or run_number(run) is not None:
                continue
            owned = bool(extra_job_ids and run.get("annotationJobId") in extra_job_ids)
            if not owned and run_id not in self._no_tenant:
                tenant = await self._resolve_run_tenant(run_id)
                if tenant is None:
                    self._no_tenant.add(run_id)
                owned = tenant == uid
            if owned:
                mine.append((str(run.get("startedAt") or ""), run_id))
        for _, run_id in sorted(mine):
            number = await asyncio.to_thread(self._assign_number_sync, run_id, uid)
            found = self._runs.get(run_id)
            if number is not None and found is not None:
                found["runNumber"] = number

    async def rename_run(self, run_id: str, name: str) -> None:
        """Set a run's own name (already checked); an empty name goes back to the default. Persisted at once."""
        await self._ensure_loaded()
        run = self._runs.get(run_id)
        if run is None:
            raise KeyError(run_id)
        run["name"] = name
        await asyncio.to_thread(
            self._training_repo.upsert_run, {"PartitionKey": "runs", "RowKey": run_id, "name": name},
        )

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
                "versionId": run.get("versionId"),
                "settings": run.get("settings") or {},
                "modelId": run.get("modelId"),
                "modelPath": run.get("modelPath"),
                "error": run.get("error"),
                "startedAt": run.get("startedAt"),
                "finishedAt": run.get("finishedAt"),
                "published": is_published(run),
                "name": effective_name(run),
                "runNumber": run_number(run),
            }
            for run_id, run in self._runs.items()
            if isinstance(run, dict)
            and (job_ids is None or run.get("annotationJobId") in job_ids)
        ]
        runs.sort(key=lambda r: str(r.get("startedAt") or ""), reverse=True)
        return runs

    async def run_row(self, run_id: str) -> dict[str, Any] | None:
        """A copy of the stored run row (the server's own record), or None for an unknown run."""
        await self._ensure_loaded()
        run = self._runs.get(run_id)
        return dict(run) if isinstance(run, dict) else None

    async def get_run_metrics(self, run_id: str) -> dict[str, Any] | None:
        await self._ensure_loaded()
        run = self._runs.get(run_id)
        if run is None:
            return None
        metrics = run.get("metrics")
        if not isinstance(metrics, list):
            metrics = []
        result: dict[str, Any] = {
            "runId": run_id,
            "status": str(run.get("status", "UNKNOWN")).upper(),
            "modelPath": run.get("modelPath"),
            "error": run.get("error"),
            "finalMetrics": run.get("finalMetrics"),
            "family": run_family(run),
            "epochs": [_epoch_view(p) for p in metrics if isinstance(p, dict)],
        }
        documents = await self._read_result_documents(run_id, run)
        if documents:
            series = documents.pop(METRICS_SERIES, None)
            if series is not None:
                epochs = series.get("epochs")
                # Keep the row's points when the document's epochs list is empty.
                if isinstance(epochs, list) and epochs:
                    result["epochs"] = [_epoch_view(p) for p in epochs if isinstance(p, dict)]
                result["bestEpoch"] = series.get("bestEpoch")
            result["documents"] = documents
        return result

    async def get_prediction_image_keys(self, run_id: str) -> list[tuple[int, str]]:
        """The run's sample prediction images as (index, blob key) pairs, in the document's order.

        Empty for an unfinished run, a run that does not list the document, or a missing or
        unreadable one. The key is built from the run id and the parsed index only, never from
        any other text the document carries.
        """
        await self._ensure_loaded()
        run = self._runs.get(run_id)
        if run is None:
            return []
        documents = await self._read_result_documents(run_id, run)
        document = documents.get(SAMPLE_PREDICTIONS)
        if document is None:
            return []
        # The parser already checked the items: 1 to 6 dicts, each with a unique whole-number
        # index in 1..6 and a file named for it. The key is built from the index only.
        return [(item["index"], keys.training_prediction_key(run_id, item["index"])) for item in document["items"]]

    async def read_metrics_series(self, run_id: str, run: dict[str, Any]) -> dict[str, Any] | None:
        """The run's metrics-series document alone, when a COMPLETED run's row lists it and it reads back cleanly."""
        if str(run.get("status", "")).upper() != "COMPLETED":
            return None
        listed = run.get("resultDocuments")
        if not isinstance(listed, list) or METRICS_SERIES not in listed:
            return None
        return await self._read_result_document(self._c.settings.blob.training_container, run_id, METRICS_SERIES)

    async def _read_result_documents(self, run_id: str, run: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """The run's stored result documents that read back cleanly, keyed by document type.

        Only a COMPLETED run's listed types are read, each from its own contract key in the
        training container; anything missing, oversized or unparseable is skipped with one
        warning line naming the run and the type (never the key or the exception).
        """
        if str(run.get("status", "")).upper() != "COMPLETED":
            return {}
        listed = run.get("resultDocuments")
        if not isinstance(listed, list):
            return {}
        known = set(TRAINING_CONTRACT.document_type_ids)
        types: dict[str, None] = {}
        for item in listed:
            if isinstance(item, str) and item in known:
                types[item] = None
        if not types:
            return {}
        container = self._c.settings.blob.training_container
        parsed: dict[str, dict[str, Any]] = {}
        for doc_type in types:
            document = await self._read_result_document(container, run_id, doc_type)
            if document is not None:
                parsed[doc_type] = document
        return parsed

    async def _read_result_document(self, container: str, run_id: str, doc_type: str) -> dict[str, Any] | None:
        """One stored result document, or None when it is missing, oversized or does not parse."""
        document: dict[str, Any] | None = None
        try:
            key = keys.training_results_key(run_id, doc_type)
            size = await asyncio.to_thread(self._blob.get_size, container, key)
            if size is not None and size <= MAX_DOCUMENT_BYTES:
                raw = await asyncio.to_thread(self._blob.download_bytes, container, key)
                document = parse_result_document(TRAINING_CONTRACT, doc_type, raw)
        except Exception:  # noqa: BLE001 - an unreadable document is skipped, never raised
            document = None
        if document is None:
            logger.warning("Training run %s: the %s result document could not be read", run_id, doc_type)
        return document

    @staticmethod
    def training_link_cache_key(job_id: str) -> str:
        return f"job:training:{job_id}"

    async def _record_training_link(self, job_id: str, run_id: str, completed: bool) -> None:
        entity = entities.job_training_to_entity(job_id, run_id, completed, _now_iso())
        await asyncio.to_thread(self._training_repo.upsert_link, entity)
        # Write-through invalidation — TTL is the backstop.
        await self._c.cache.delete(self.training_link_cache_key(job_id))

    # -- commands -----------------------------------------------------------

    async def start_training(
        self, job_id: str, model_id: str, family: str | None, parameters: dict[str, Any],
        preset: str | None, preset_changed: bool, version_id: str | None = None,
        owner_user_id: int | None = None, placement: Placement | None = None,
    ) -> str:
        """Record the run and queue it. It trains on a published version: the one named, or the newest ready one.

        The version already holds the final labels (corrections applied) and its own train/validation split; the training
        worker only cuts the frames out of the source video. ``parameters`` are the contract-resolved values; ``epochs``,
        ``batchSize`` and ``imageSize`` are kept beside them as the legacy keys older workers read.
        """
        if model_id not in ALLOWED_MODELS:
            raise ValueError(f"modelId must be one of {', '.join(ALLOWED_MODELS)}")
        job = await self._jobs.get_job(job_id)
        versions = self._c.services["versions"]
        if version_id is None:
            ready = [v for v in await versions.list(job_id) if v["state"] == "ready"]
            if not ready:
                raise KeyError("version")
            version = ready[0]
        else:
            version = await versions.get(job_id, version_id)
            if version is None:
                raise KeyError("version")
            if version["state"] != "ready":
                raise ValueError("That version is not ready yet.")
        version_id = version["versionId"]
        if job is None and not version.get("videoKey"):
            raise KeyError("job")
        user_id = (job.user_id if job is not None else owner_user_id) or 0
        runs = self._c.services.get("runs")
        if runs is None:
            raise RuntimeError("Work dispatch is not configured")
        try:
            source_video = await self._source_video_ref(job_id, job, version)
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc

        number: int | None = None
        run_id = f"train-{uuid.uuid4().hex}"
        training_container = self._c.settings.blob.training_container
        family_entry = TRAINING_CONTRACT.family(family) if family is not None else None
        task = family_entry.task if family_entry is not None else "detect"
        settings: dict[str, Any] = {
            "family": family,
            "task": task,
            "parameters": parameters,
            "epochs": parameters.get("epochs"),
            "batchSize": parameters.get("batchSize"),
            "imageSize": parameters.get("imageSize"),
        }
        if preset is not None:
            settings["preset"] = preset
            settings["presetChanged"] = preset_changed
        async with self._number_lock(user_id or 0):
            if user_id:
                from occiplab_api.auth.ownership import published_source_job_ids

                owner = SimpleNamespace(user_id=user_id)
                await self._fill_numbers(str(user_id), await published_source_job_ids(self._c, owner))
                if self._c.counter_repo is not None:
                    number = int(await asyncio.to_thread(self._c.counter_repo.allocate, f"run-number-{user_id}", 1))
            extra: dict[str, Any] = {"runNumber": number} if number is not None else {}
            await self._update_run(
                run_id,
                status="PREPARING",
                percent=0.0,
                annotationJobId=job_id,
                modelId=model_id,
                versionId=version_id,
                settings=settings,
                startedAt=_now_iso(),
                **extra,
            )
        epochs_val = parameters.get("epochs", "?")
        batch_val = parameters.get("batchSize", "?")
        await self.publish_log(run_id, f"Queued {task.upper()} training run with base model '{model_id}' "
                                       f"({epochs_val} epochs, batch {batch_val}).")
        payload: dict[str, Any] = {
            "run_id": run_id,
            "tenant_id": str(user_id) if user_id else None,
            "dataset_job_id": job_id,
            "version_id": version_id,
            "version_container": self._c.settings.blob.dataset_version_container,
            "version_prefix": keys.version_prefix(job_id, version_id),
            "dataset_container": self._c.settings.blob.dataset_container,
            "data_container": training_container,
            "artifact_container": training_container,
            "artifact_key": keys.training_key(run_id, "models/best.pt"),
            "source_video": source_video,
            "modelId": model_id,
            "task": task,
            "family": family,
            "parameters": parameters,
            "epochs": parameters.get("epochs"),
            "batchSize": parameters.get("batchSize"),
            "imgsz": parameters.get("imageSize"),
        }
        if family_entry is not None and "masks" in layout_needs(family_entry.layout):
            payload["dataset_masks"] = "masks/"
        await runs.start_run(
            job_id, JobKind.TRAINING_RUN, user_id,
            payload,
            attempt_id=run_id,
            placement=placement,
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
        runs = self._c.services.get("runs")
        if runs is not None:
            from occiplab_api.dispatch.service import RunConflict, RunNotFound

            try:
                await runs.request_cancel(str(run.get("annotationJobId")), run_id)
            except (RunConflict, RunNotFound):
                pass  # not dispatched yet (still preparing): the prep loop sees CANCELLING
        await self.publish_log(run_id, "Stop requested; terminating the training worker.", "warning")
        return "cancelling"

    # -- paths / helpers ----------------------------------------------------

    async def _publish_end(self, run_id: str, status: str) -> None:
        """The ONE ended event for a training run (Q30): scope "training",
        event ``training.<status>`` of type status, so open pages update."""
        run = self._runs.get(run_id)
        job_id = str(run.get("annotationJobId")) if isinstance(run, dict) and run.get("annotationJobId") else None
        if job_id is None:
            return
        await publish_run_end(
            self._c.events,
            await self._resolve_run_tenant(run_id),
            job_id,
            RunRecord(job_id=job_id, attempt_id=run_id, kind=JobKind.TRAINING_RUN,
                      user_id=0, state=RunState(status)),
        )

    async def _store_licence(self, run_id: str) -> None:
        """Store the licence files of the run's base model under ``models/licence/``.

        The model id comes from the stored run record, never from the worker's result. A run whose
        model id is missing or the catalogue does not know gets its (stale) licence prefix cleared
        and nothing written. A blob failure is logged as the exception class only (never the
        message, which may carry a URL) and never blocks the run. Idempotent: a second completion
        leaves the same files.
        """
        try:
            await self._ensure_loaded()
            model_id = self._runs.get(run_id, {}).get("modelId")
            if not model_id or load_catalog().training_model(model_id) is None:
                logger.warning("Licence files not stored for run %s", run_id)
                try:
                    await asyncio.to_thread(
                        self._blob.delete_prefix,
                        self._c.settings.blob.training_container,
                        keys.training_key(run_id, "models/licence/"),
                    )
                except Exception:  # noqa: BLE001 - clearing a stale prefix is best effort
                    pass
                return
            files = licence_files(model_id, run_id)
            container = self._c.settings.blob.training_container
            await asyncio.to_thread(
                self._blob.delete_prefix, container, keys.training_key(run_id, "models/licence/")
            )
            for name, data in files.items():
                content_type = "application/json" if name.endswith(".json") else "text/plain; charset=utf-8"
                await asyncio.to_thread(
                    self._blob.upload_bytes, data, container,
                    keys.training_key(run_id, f"models/licence/{name}"), content_type,
                )
        except Exception as exc:  # noqa: BLE001 - licence storage never blocks the run
            logger.warning("Licence files not stored for run %s: %s", run_id, type(exc).__name__)

    async def _finalize_completed(
        self, run_id: str, job_id: str, model_path: str | None, metrics: Any
    ) -> None:
        # A replayed completion (the repair pass, the run listener) must not hide a model its owner already published.
        existing = self._runs.get(run_id)
        keep = isinstance(existing, dict) and existing.get("published") is True
        await self._update_run(
            run_id, status="COMPLETED", percent=100.0, modelPath=model_path, finalMetrics=metrics,
            published=keep,
        )
        await self._record_training_link(job_id, run_id, completed=True)
        await self._persist_run(run_id)
        await self.publish_log(
            run_id,
            "Training complete \u2014 the best model is ready to download.",
            "success",
            done=True,
            status="completed",
            modelPath=model_path,
            error=None,
        )
        await self._publish_end(run_id, "COMPLETED")

    async def publish_run(self, run_id: str) -> bool:
        """Make a finished run's model visible; True when it changed, False when it already was. Idempotent.

        ``KeyError``: unknown run; ``ValueError``: not COMPLETED. The row is stored first: if that fails the in-memory flag is put back.
        """
        await self._ensure_loaded()
        run = self._runs.get(run_id)
        if not isinstance(run, dict):
            raise KeyError(run_id)
        if str(run.get("status", "")).upper() != "COMPLETED":
            raise ValueError("Only a completed run can be published.")
        if is_published(run):
            return False
        run["published"] = True
        try:
            await self._persist_run(run_id)
        except Exception:
            run["published"] = False
            raise
        return True

    async def _finalize_failed(self, run_id: str, safe_error: str) -> None:
        await self._update_run(run_id, status="FAILED", percent=0.0, error=safe_error)
        await self.publish_log(
            run_id, safe_error, "error", done=True, status="failed", modelPath=None, error=safe_error,
        )
        await self._publish_end(run_id, "FAILED")

    # -- durable dispatch -----------------------------------------------------------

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
        if run.stage == "training" and self._runs[run.attempt_id].get("status") == "PREPARING":
            patch_values["status"] = "TRAINING"
        metrics = run.result.get("metrics")
        if isinstance(metrics, list):
            patch_values["metrics"] = metrics
        await self._update_run(run.attempt_id, persist=False, **patch_values)
        await self.publish_log(run.attempt_id, "", progress_only=True, stage=run.stage)

    async def _on_run_completed(self, run) -> None:
        await self._ensure_loaded()  # a replay after a restart must see the stored status
        if isinstance(run.result.get("metrics"), list):
            await self._update_run(run.attempt_id, persist=False, metrics=run.result["metrics"])
        if isinstance(run.result.get("results"), list):
            await self._update_run(
                run.attempt_id, persist=False, resultDocuments=_known_document_types(run.result["results"])
            )
        metrics = run.result.get("metrics_final")
        try:
            await asyncio.wait_for(
                self._store_licence(run.attempt_id), timeout=LICENSE_STORAGE_TIMEOUT_SECONDS
            )
        except Exception as exc:  # noqa: BLE001 - licence storage never delays completion
            logger.warning("Licence files not stored for run %s: %s", run.attempt_id, type(exc).__name__)
        # A replayed completion (the repair pass, the run listener) must not write a second line.
        was_completed = str(self._runs.get(run.attempt_id, {}).get("status", "")).upper() == "COMPLETED"
        await self._finalize_completed(run.attempt_id, run.job_id, run.result.get("modelPath"), metrics)
        if not was_completed:
            await self._audit_run_completed(run.attempt_id)

    async def _audit_run_completed(self, run_id: str) -> None:
        """One ``training_run.completed`` line for the run's owner; an audit problem never fails the completion."""
        try:
            run = self._runs.get(run_id, {})
            settings = run.get("settings")
            task = settings.get("task") if isinstance(settings, dict) else None
            family = run_family(run)
            if not isinstance(task, str) or not task:
                contract_family = TRAINING_CONTRACT.family(family)
                task = contract_family.task if contract_family is not None else None
            audit("training_run.completed", user=await self._resolve_run_tenant(run_id),
                  run=run_id, version=run.get("versionId"), task=task, family=family)
        except Exception as exc:  # noqa: BLE001 - auditing must never fail the completion
            logger.warning("Could not audit the completion of run %s: %s", run_id, type(exc).__name__)

    async def _on_run_failed(self, run) -> None:
        await self._finalize_failed(run.attempt_id, run.error or TRAINING_FAILED)

    async def _on_run_cancelled(self, run) -> None:
        await self._finish_cancelled_run(run.attempt_id)

    async def _finish_cancelled_run(self, run_id: str, message: str = "Training stopped by user.") -> None:
        await self._update_run(run_id, status="CANCELLED", error=message)
        await self.publish_log(run_id, message, "warning", done=True, status="cancelled", modelPath=None, error=message)
        await self._publish_end(run_id, "CANCELLED")

    async def has_active_run(self, job_id: str) -> bool:
        """True when any non-terminal training run belongs to ``job_id``."""
        await self._ensure_loaded()
        return any(
            run.get("annotationJobId") == job_id
            and str(run.get("status", "")).upper() not in TRAINING_TERMINAL_STATUSES
            for run in self._runs.values()
        )

    async def delete_runs_for_job(self, job_id: str, keep_versions: set[str] | None = None) -> list[str]:
        """Delete every (finished) training run of a job: table rows, model
        artifacts in Blob and local export dirs. Runs trained on a version in ``keep_versions`` stay.
        Returns blob prefixes that could not be deleted."""
        await self._ensure_loaded()
        orphaned: list[str] = []
        container = self._c.settings.blob.training_container
        for run_id in [
            rid for rid, run in self._runs.items()
            if run.get("annotationJobId") == job_id and run.get("versionId") not in (keep_versions or set())
        ]:
            if self._c.blob_client is not None:
                # An export of the run in progress stops first, then its records and the run's whole prefix (its files
                # under models/package/exports/ included) go.
                try:
                    from occiplab_api.services.model_export_service import service_for

                    orphaned.extend(await service_for(self._c).remove_for_run(run_id, job_id))
                except Exception:  # noqa: BLE001 - reported, never blocks the delete
                    logger.warning("Failed to remove the exports of run %s", run_id, exc_info=True)
                    orphaned.append(f"{container}/model-exports/{run_id}/")
                # The model's try-outs (their results, uploaded pictures and video markers) go with it.
                try:
                    from occiplab_api.services.prediction_service import service_for as prediction_service_for

                    orphaned.extend(await prediction_service_for(self._c).remove_for_model(run_id, job_id))
                except Exception:  # noqa: BLE001 - reported, never blocks the delete
                    logger.warning("Failed to remove the predictions of run %s", run_id, exc_info=True)
                    orphaned.append(f"{container}/predictions/{job_id}/")
                try:
                    await asyncio.to_thread(
                        self._c.blob_client.delete_prefix, container, keys.training_prefix(run_id)
                    )
                except Exception:  # noqa: BLE001 - reported, never blocks the delete
                    logger.warning("Failed to delete training artifacts for run %s", run_id, exc_info=True)
                    orphaned.append(f"{container}/{keys.training_prefix(run_id)}")
            await asyncio.to_thread(self._training_repo.delete_run, run_id)
            self._runs.pop(run_id, None)
            if self._c.blob_client is not None:
                # A try-out started while the model was being deleted wrote its record before the row went: sweep again, now that
                # the model is unrunnable, so it leaves no record (a start that looks later finds no model and undoes itself).
                try:
                    from occiplab_api.services.prediction_service import service_for as prediction_service_for

                    orphaned.extend(await prediction_service_for(self._c).remove_for_model(run_id, job_id))
                except Exception:  # noqa: BLE001
                    logger.warning("Failed to remove the late predictions of run %s", run_id, exc_info=True)
        return orphaned

    async def _source_video_ref(self, job_id: str, job, version: dict[str, Any] | None = None) -> dict[str, Any]:
        """Where the training worker finds the job's source video, and which version.

        The version (ETag) is the one the media check validated; the worker
        refuses to train on a file that changed since. A version whose job was deleted keeps its own copy of the video.
        """
        blob = self._c.blob_client
        kept = (version or {}).get("videoKey")
        if kept and blob is not None:
            container = self._c.settings.blob.dataset_version_container
            props = await asyncio.to_thread(blob.get_properties, container, kept)
            if props is not None:
                return {"container": container, "key": kept, "etag": props["etag"]}
        if job is None or not job.video_file or blob is None:
            raise RuntimeError(
                f"The source video for job {job_id} is no longer available. "
                "Training requires the source video to rebuild the training images."
            )
        container = self._c.settings.blob.video_container
        key = keys.video_key(job_id, job.video_file)
        props = await asyncio.to_thread(blob.get_properties, container, key)
        if props is None:
            raise RuntimeError(
                f"The source video for job {job_id} is no longer available. "
                "Training requires the source video to rebuild the training images."
            )
        return {"container": container, "key": key, "etag": props["etag"]}

    def _run_cancel_requested(self, run_id: str) -> bool:
        return self._runs.get(run_id, {}).get("status") in {"CANCELLING", "CANCELLED"}


__all__ = ["TrainingService"]
