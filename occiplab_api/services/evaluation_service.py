"""Evaluations of a trained model on a published version: candidates, start, read, cancel, frame links, deletion.

The trust rules, in one place:

* Two resources are named by one request, so there are two ownership checks: the route checks the dataset (and through it the
  version), and the model run is checked with ``ensure_run_owner`` before :meth:`EvaluationService.start` runs. A record binds
  ``{datasetId, jobId, versionId, modelRunId, userId}`` and every read checks it against the path.
* Phase 1 evaluates a model only on the machine it was trained on. Weights a machine wrote are never loaded by cloud code, so
  a run trained in the cloud, or whose dispatch row is missing, blank or unreadable, is listed as not evaluable yet and a start
  is refused (409). Where an evaluation runs is decided in :meth:`EvaluationService._place` and nowhere else.
* Every field of the request document the worker receives is derived here; only the model run id and the split come from the
  caller. The weights SHA-256 in it is the API's own hash, taken at start (candidates never hash).
* A worker's text and result are never served: failures map to a closed set of reasons, the stored document is read with a bound
  and parsed by core against the record, and picture links exist only for indexes of the parsed document.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException

from cvf_core.blob import keys
from cvf_core.blob.client import BlobStorageError
from cvf_core.domain.evaluation import SCORER_VERSION, ExpectedEvaluation, parse_evaluation_document
from cvf_core.domain.evaluation_scoring import build_class_map, evaluation_class_names
from cvf_core.domain.model_package import WEIGHTS_BLOB
from cvf_core.domain.state_machine import TERMINAL, InvalidTransition, RunState
from cvf_core.domain.training_contract import load_training_contract
from cvf_core.queue.messages import JobKind
from occiplab_api import model_evaluations as store
from occiplab_api.audit import audit
from occiplab_api.compute.placement import MACHINE, Placement
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.dispatch.service import RunConflict, RunLimitReached, RunNotFound
from occiplab_api.model_visibility import is_published
from occiplab_api.services.model_package import PackageStorageError, _text

logger = logging.getLogger(__name__)

NOT_YET = "This model cannot be evaluated yet."
FAMILY_NOT_YET = "This kind of model cannot be evaluated yet."
NO_MACHINE = (
    "None of your machines can evaluate this model. Evaluations of models trained on your machines need a Windows machine "
    "with the connector."
)
NO_COMMON_CLASS = "The model and this version have no class in common."
CLASSES_UNREADABLE = "This model's classes could not be read."
NO_MODEL = "This model has no trained weights to evaluate."
NO_FRAMES = "This version has no frames in that split."
NOT_READY = "This version is not ready to be evaluated."
NO_VIDEO = "The source video of this version is no longer available, so it cannot be evaluated."
ALREADY_RUNNING = "An evaluation is already running."
ALREADY_RUNNING_HERE = "An evaluation is already running on this dataset."
TOO_FAST = "You started several evaluations in a minute. Try again shortly."
BUSY = "Try again in a moment."
TOO_BIG = "This model has too many classes to evaluate."
# One user starts at most this many evaluations a minute (the sliding window is per process).
START_PER_MINUTE = 6
# How long a deletion waits for an active evaluation to stop before it forces the stop.
CANCEL_WAIT_SECONDS = 30.0
CANCEL_POLL_SECONDS = 1.0
FRAME_LINK_SECONDS = 300
# An open of one evaluation by one user is audited once per window, whatever the number of polls or clicks.
OPENED_AUDIT_WINDOW = 300.0
# One user's review-opened notes a minute (a frame opened in Review): more is a 429.
REVIEW_OPENED_PER_MINUTE = 30
# How many of a job's newest evaluation records a start reads to look for a result it can reuse.
REUSE_SCAN = 25

# The closed reasons a candidate can be disabled for (code -> text).
DISABLED = {
    "version-not-ready": NOT_READY,
    "no-frames": NO_FRAMES,
    "family": FAMILY_NOT_YET,
    "not-yet": NOT_YET,
    "no-machine": NO_MACHINE,
    "no-class-in-common": NO_COMMON_CLASS,
    "classes-unreadable": CLASSES_UNREADABLE,
}


class EvaluationNotFound(LookupError):
    """No such evaluation on this version (404)."""


class EvaluationService:
    def __init__(self, container: Any, package: Any) -> None:
        self._c = container
        self._package = package
        self._starting: dict[int, asyncio.Lock] = {}
        self._starts: dict[int, deque[float]] = {}
        self._listed: dict[str, tuple[float, list[dict[str, Any]]]] = {}
        self._noted: dict[tuple[str, int, str], float] = {}
        self._reviews: dict[int, deque[float]] = {}

    # -- what the server holds -----------------------------------------------------------------------------------

    @property
    def _container_name(self) -> str:
        return str(self._c.settings.blob.training_container)

    def _blob(self):
        blob = self._c.blob_client
        if blob is None:
            raise HTTPException(status_code=503, detail="Blob storage is unavailable")
        return blob

    def _runs(self):
        runs = self._c.services.get("runs")
        if runs is None:
            raise HTTPException(status_code=503, detail="Work dispatch is not configured.")
        return runs

    @staticmethod
    def _contract_family(facts: dict[str, Any]):
        return load_training_contract().family(facts["family"])

    def _model_path_ok(self, run_id: str, model_path: Any) -> bool:
        """True when the run's model path is the one this API would have recorded (the one check for start and the listing)."""
        return model_path == f"blob://{self._container_name}/{keys.training_key(run_id, WEIGHTS_BLOB)}"

    async def _model_row(self, run_id: str) -> dict[str, Any] | None:
        """The training run row when it is COMPLETED with the model path this API would have recorded, else None."""
        try:
            row = await self._c.services["training"].run_row(run_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Run %s could not be read (%s)", run_id, type(exc).__name__)
            raise PackageStorageError from None
        if row is None or str(row.get("status", "")).upper() != "COMPLETED" or not is_published(row):
            return None
        if not self._model_path_ok(run_id, row.get("modelPath")):
            return None
        return row

    async def _training_dispatch(self, job_id_raw: Any, run_id: str, *, strict: bool) -> RunRecord | None:
        """The training run's dispatch row: where it was placed.

        ``strict`` (a start) fails closed: no dispatch service, no job id, a missing row or an unreadable one is a refusal, never
        a guess of "cloud". Without it (a listing) a row that cannot be read answers None.
        """
        runs = self._c.services.get("runs")
        job_id = _text(job_id_raw)
        if runs is None or not job_id:
            if strict:
                raise HTTPException(status_code=409 if runs is not None else 503, detail=NOT_YET)
            return None
        try:
            return await runs.get(job_id, run_id)
        except RunNotFound:
            if strict:
                raise HTTPException(status_code=409, detail=NOT_YET) from None
            return None
        except Exception as exc:  # noqa: BLE001
            logger.warning("Run %s: dispatch row not read (%s)", run_id, type(exc).__name__)
            if strict:
                raise HTTPException(status_code=503, detail=BUSY) from None
            return None

    @staticmethod
    def _origin(trained: RunRecord | None) -> str:
        """``machine`` for a row that positively says so, ``cloud`` for any other row (a blank one reads as cloud), else ``unknown``."""
        if trained is None:
            return "unknown"
        return "machine" if trained.on_machine and trained.pool_id else "cloud"

    async def _ready_pools(self, user_id: int) -> set[str]:
        """The pools where one of the user's machines can take the kind (one machine listing; empty when it cannot be read)."""
        compute = self._c.services.get("compute")
        if compute is None:
            return set()
        try:
            machines = [m for m in await compute.list_machines(user_id) if not m.revoked]
        except Exception:  # noqa: BLE001
            logger.warning("Machines could not be listed", exc_info=True)
            return set()
        return {
            m.pool_id for m in machines if m.pool_id and JobKind.MODEL_EVALUATE.value in compute.allowed_kinds_for(m)
        }

    async def _machine_ready(self, pool_id: str, user_id: int) -> bool:
        return bool(pool_id) and pool_id in await self._ready_pools(user_id)

    async def _place(self, trained: RunRecord | None, user_id: int) -> Placement:
        """Where an evaluation of this training run runs. The only place that decides.

        Phase 1: the pool the model was trained in, provided one of the user's Windows machines there can take the kind. A run
        trained in the cloud, or with no positive record, is refused. Running in the cloud later is a change to this method.
        """
        if self._origin(trained) != "machine":
            raise HTTPException(status_code=409, detail=NOT_YET)
        assert trained is not None
        if not await self._machine_ready(trained.pool_id, user_id):
            raise HTTPException(status_code=409, detail=NO_MACHINE)
        return Placement(MACHINE, trained.pool_id)

    async def _version_names(self, job_id: str, version_id: str) -> list[str]:
        from cvf_core.domain.model_package import model_class_names

        names = await self._c.services["versions"].class_names(job_id, version_id)
        return model_class_names(names) if isinstance(names, dict) else []

    async def _split_counts(self, job_id: str, version_id: str) -> dict[str, int]:
        """Frames per split from the version's ``split.json`` (a bounded read); zeros when it cannot be read."""
        blob = self._c.blob_client
        zero = {"val": 0, "train": 0, "all": 0}
        if blob is None:
            return zero
        key = keys.version_key(job_id, version_id, "split.json")
        try:
            raw = await asyncio.to_thread(
                blob.download_range, self._c.settings.blob.dataset_version_container, key, 0, 4 * 1024 * 1024 + 1,
            )
            doc = json.loads(raw) if len(raw) <= 4 * 1024 * 1024 else None
        except (FileNotFoundError, ValueError, RecursionError):
            return zero
        except Exception:  # noqa: BLE001
            logger.warning("split.json of version %s not read", version_id, exc_info=True)
            return zero
        if not isinstance(doc, dict):
            return zero
        counts = {n: len(doc[n]) if isinstance(doc.get(n), list) else 0 for n in ("train", "val")}
        return {**counts, "all": counts["train"] + counts["val"]}

    # -- candidates ----------------------------------------------------------------------------------------------

    async def candidates(self, dataset: dict[str, Any], version: dict[str, Any], user: Any) -> dict[str, Any]:
        """The user's trained models with their class overlap against this version, and the splits with their frame counts.

        Never hashes a weight file and never reads one.
        """
        contract = load_training_contract()
        job_id, version_id = version["jobId"], version["versionId"]
        counts = await self._split_counts(job_id, version_id)
        version_names = await self._version_names(job_id, version_id)
        splits = [
            {"id": s.id, "label": s.label, "help": s.help, "frames": counts.get(s.id, 0)}
            for s in (contract.evaluation.splits if contract.evaluation else ())
        ]
        index: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        datasets = self._c.services["datasets"]
        versions = self._c.services["versions"]
        for ds in await datasets.list_for_user(user):
            for v in await versions.list_for_dataset(ds):
                index[v["versionId"]] = (ds, v)
        # Only runs started on a version of the caller's datasets can be candidates: ask for exactly their jobs.
        owned_jobs = {v["jobId"] for _, v in index.values()}
        ready_pools = await self._ready_pools(int(user.user_id))
        # What holds for every model on this version: it is ready, and has frames to score.
        version_reason = "version-not-ready" if version.get("state") != "ready" else "no-frames" if not counts.get("all") else None
        training = self._c.services["training"]
        items: list[dict[str, Any]] = []
        for run in await training.list_runs(job_ids=owned_jobs):
            found = index.get(run.get("versionId") or "")
            if found is None or run["status"] != "COMPLETED" or not is_published(run) or not self._model_path_ok(run["runId"], run.get("modelPath")):
                continue
            items.append(await self._candidate(run, found, version, version_names, ready_pools, version_reason))
        items.sort(key=lambda c: c["finishedAt"] or "", reverse=True)
        return {"splits": splits, "models": items}

    async def _candidate(
        self, run: dict[str, Any], found: tuple[dict[str, Any], dict[str, Any]], version: dict[str, Any],
        version_names: list[str], ready_pools: set[str], version_reason: str | None,
    ) -> dict[str, Any]:
        ds, trained_on = found
        run_id = run["runId"]
        facts = await self._package.facts(run_id)
        trained = await self._training_dispatch(run.get("jobId"), run_id, strict=False)
        origin = self._origin(trained)
        metrics = await self._c.services["training"].get_run_metrics(run_id) or {}
        view: dict[str, Any] = {
            "runId": run_id, "baseModel": _text(run.get("modelId")) or None, "family": facts["family"] if facts else None,
            "task": facts["task"] if facts else None,
            "trainedOn": {
                "datasetId": ds["datasetId"], "datasetName": ds["name"], "versionId": trained_on["versionId"],
                "versionName": trained_on["name"], "versionNumber": trained_on["number"],
            },
            "finishedAt": run.get("finishedAt"), "finalMetrics": metrics.get("finalMetrics"), "placement": origin,
            "classes": None, "sameVersion": trained_on["versionId"] == version["versionId"],
            "sameVideo": trained_on["versionId"] != version["versionId"] and trained_on["jobId"] == version["jobId"],
            "evaluable": False, "disabledReason": None, "disabledMessage": None,
        }
        reason: str | None = version_reason
        model_names: list[str] = facts["classNames"] if facts else []
        family = self._contract_family(facts) if facts else None
        if facts is None or family is None or family.evaluation is None:
            reason = reason or "family"
        elif not model_names or not version_names:
            reason = reason or "classes-unreadable"
        else:
            try:
                shared = build_class_map(model_names, version_names)
            except ValueError:
                shared = {}
            version_set, model_set = set(version_names), set(model_names)
            view["classes"] = {
                "model": len(model_names), "shared": len(shared),
                "modelOnly": [n for n in model_names if n not in version_set],
                "versionOnly": [n for n in version_names if n not in model_set],
            }
            if not shared:
                reason = reason or "no-class-in-common"
        if reason is None and origin != "machine":
            reason = "not-yet"
        if reason is None and trained is not None and trained.pool_id not in ready_pools:
            reason = "no-machine"
        if reason is None:
            view["evaluable"] = True
        else:
            view["disabledReason"], view["disabledMessage"] = reason, DISABLED[reason]
        return view

    # -- starting ------------------------------------------------------------------------------------------------

    async def start(
        self, dataset: dict[str, Any], version: dict[str, Any], user: Any, model_run_id: str, split: str,
    ) -> tuple[dict[str, Any], bool]:
        """Start an evaluation: ``(the evaluation's view, created)``.

        The caller has checked the dataset and the model run's owner. ``created`` is False when a completed evaluation of the
        same weights, version, split and scorer already exists (nothing is queued then).
        """
        user_id = int(user.user_id)
        job_id, version_id = version["jobId"], version["versionId"]
        if version.get("state") != "ready":
            raise HTTPException(status_code=409, detail=NOT_READY)
        row = await self._model_row(model_run_id)
        if row is None:
            raise HTTPException(status_code=409, detail=NO_MODEL)
        facts = await self._package.facts(model_run_id)
        family = self._contract_family(facts) if facts else None
        if facts is None or family is None or family.evaluation is None:
            raise HTTPException(status_code=409, detail=FAMILY_NOT_YET)
        trained = await self._training_dispatch(row.get("annotationJobId"), model_run_id, strict=True)
        if self._origin(trained) != "machine":
            raise HTTPException(status_code=409, detail=NOT_YET)

        model_names = facts["classNames"]
        version_names = await self._version_names(job_id, version_id)
        if not model_names or not version_names:
            raise HTTPException(status_code=409, detail=CLASSES_UNREADABLE)
        try:
            build_class_map(model_names, version_names)
        except ValueError:
            raise HTTPException(status_code=409, detail=NO_COMMON_CLASS) from None
        placement = await self._place(trained, user_id)

        # The per-user lock, the one-active check and the rate limit come before anything that reads a blob or hashes weights, so
        # a refused or repeated start costs the cheap checks above and nothing more.
        lock = self._starting.setdefault(user_id, asyncio.Lock())
        async with lock:
            await self._ensure_none_active(user_id)
            self._rate_check(user_id)
            if (await self._split_counts(job_id, version_id)).get(split, 0) < 1:
                raise HTTPException(status_code=409, detail=NO_FRAMES)
            source_video = await self._source_video(job_id, version)
            state = await self._package.weights_state(model_run_id, str(user_id))
            if state is None:
                raise HTTPException(status_code=409, detail=NO_MODEL)
            _, weights_sha, checksum = state
            if checksum == "mismatch":
                raise HTTPException(
                    status_code=409,
                    detail="The weights no longer match the checksum recorded at the end of training, so they cannot be evaluated.",
                )
            if checksum == "unavailable" or weights_sha is None:
                raise HTTPException(status_code=503, detail=BUSY)
            # A completed evaluation of these very weights, this version and split, scored by this scorer, is the answer.
            existing = await self._reusable(job_id, version_id, model_run_id, split, weights_sha)
            if existing is not None:
                return existing, False
            self._rate_charge(user_id)
            evaluation_id = await self._start_locked(
                dataset, version, user_id, row, facts, placement, model_run_id, split, weights_sha, model_names,
                version_names, source_video,
            )
        blob, container = self._blob(), self._container_name
        record = await asyncio.to_thread(store.read_record, blob, container, job_id, evaluation_id)
        view = await self._view(record, with_document=False) if record else None
        if view is None:
            raise HTTPException(status_code=404, detail="Evaluation not found.")
        return view, True

    async def _reusable(
        self, job_id: str, version_id: str, model_run_id: str, split: str, weights_sha: str,
    ) -> dict[str, Any] | None:
        """The newest completed evaluation of these weights on this version and split by this scorer, when there is one.

        Reads only the newest ``REUSE_SCAN`` records of the job, not its whole listing: an older answer is simply recomputed.
        """
        for known in await self._records(job_id, fresh=True, limit=REUSE_SCAN):
            if (known["versionId"], known["modelRunId"], known["split"]) != (version_id, model_run_id, split):
                continue
            if known["model"]["weightsSha256"] != weights_sha:
                continue
            existing = await self._view(known, with_document=True)
            document = existing.get("document")
            if existing["state"] == "COMPLETED" and document and document.get("scorerVersion") == SCORER_VERSION:
                return existing
        return None

    async def _source_video(self, job_id: str, version: dict[str, Any]) -> dict[str, Any]:
        job = await self._c.services["job"].get_job(job_id)
        try:
            return await self._c.services["training"]._source_video_ref(job_id, job, version)
        except RuntimeError:
            raise HTTPException(status_code=409, detail=NO_VIDEO) from None

    def _rate_check(self, user_id: int) -> None:
        """Refuse (429) when the user has used this minute's starts. Charges nothing: a start that is refused later costs no slot."""
        now = time.monotonic()
        hits = self._starts.setdefault(user_id, deque())
        while hits and now - hits[0] >= 60.0:
            hits.popleft()
        if len(hits) >= START_PER_MINUTE:
            raise HTTPException(status_code=429, detail=TOO_FAST)

    def _rate_charge(self, user_id: int) -> None:
        """Use one slot, once every cheap and expensive check has passed and work is about to be queued."""
        self._starts.setdefault(user_id, deque()).append(time.monotonic())

    async def _ensure_none_active(self, user_id: int) -> None:
        """One active evaluation per user, across every job. One stuck in the line for too long is stopped first, so it does
        not hold the user's slot for ever."""
        active = [r for r in await self._runs().list_active_runs(user_id) if r.kind is JobKind.MODEL_EVALUATE]
        if [r for r in active if not await self._expire(r)]:
            raise HTTPException(status_code=409, detail=ALREADY_RUNNING)

    async def _start_locked(
        self, dataset: dict[str, Any], version: dict[str, Any], user_id: int, row: dict[str, Any],
        facts: dict[str, Any], placement: Placement, model_run_id: str, split: str, weights_sha: str,
        model_names: list[str], version_names: list[str], source_video: dict[str, Any],
    ) -> str:
        runs = self._runs()
        job_id, version_id = version["jobId"], version["versionId"]
        blob, container = self._blob(), self._container_name
        evaluation_id = store.new_evaluation_id()
        contract_family = self._contract_family(facts)
        assert contract_family is not None and contract_family.evaluation is not None
        trained_ds, trained_version = await self._trained_on(row)
        record = {
            "evaluationId": evaluation_id, "datasetId": dataset["datasetId"], "jobId": job_id, "versionId": version_id,
            "modelRunId": model_run_id, "userId": user_id, "split": split,
            "modelClasses": model_names, "versionClasses": version_names,
            "model": {
                "baseModel": facts["baseModel"], "family": facts["family"], "task": facts["task"],
                "trainedOnDataset": trained_ds, "trainedOnVersion": trained_version, "imageSize": facts["inputSize"],
                "weightsSha256": weights_sha,
            },
            "placement": "machine", "weightsOrigin": "machine", "createdAt": store.now_iso(),
        }
        payload = {
            "evaluation_id": evaluation_id,
            "model_run_id": model_run_id,
            "dataset_job_id": job_id,
            "version_id": version_id,
            "version_container": self._c.settings.blob.dataset_version_container,
            "version_prefix": keys.version_prefix(job_id, version_id),
            "artifact_container": container,
            "weights_key": keys.training_key(model_run_id, WEIGHTS_BLOB),
            "weights_sha256": weights_sha,
            "weights_origin": "machine",
            "evaluation_prefix": keys.evaluation_prefix(job_id, evaluation_id),
            "family": facts["family"],
            "task": facts["task"],
            "predictor": contract_family.evaluation.predictor,
            "metrics": list(contract_family.evaluation.metrics),
            "image_size": facts["inputSize"],
            "split": split,
            "class_names": model_names,
            "version_class_names": version_names,
            "source_video": source_video,
            "max_frames": int(self._max_frames()),
        }
        try:
            await asyncio.to_thread(store.write_record, blob, container, record)
        except ValueError:
            raise HTTPException(status_code=409, detail=TOO_BIG) from None

        async def undo() -> None:
            await asyncio.to_thread(store.delete_record, blob, container, job_id, evaluation_id)
            try:
                await asyncio.to_thread(store.delete_prefix, blob, container, job_id, evaluation_id)
            except Exception:  # noqa: BLE001 - nothing was written there yet in the usual case
                logger.warning("Could not remove the files of evaluation %s", evaluation_id, exc_info=True)

        async def version_gone() -> bool:
            """The version row, read again now the record exists: a delete that listed the records before this one was written
            would never have seen it, so the start takes its own record back."""
            return await self._c.services["versions"].get(job_id, version_id) is None

        if await version_gone():
            await undo()
            raise HTTPException(status_code=404, detail="Version not found.")

        try:
            await runs.start_run(
                job_id, JobKind.MODEL_EVALUATE, user_id, payload, attempt_id=evaluation_id, placement=placement,
            )
        except RunLimitReached as exc:
            await undo()
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except RunConflict as exc:
            await undo()
            raise HTTPException(status_code=409, detail=ALREADY_RUNNING_HERE) from exc
        except BaseException:
            # Anything else (a cancelled request, a storage error, a placement refusal) may have left the run row behind:
            # stop it, then undo.
            try:
                await asyncio.shield(runs.request_cancel(job_id, evaluation_id, force=True))
            except BaseException:  # noqa: BLE001 - there may be no row to stop; the undo below must still run
                pass
            finally:
                await asyncio.shield(undo())
            raise
        if await version_gone():
            # Deleted while the run was being queued: stop it and take back the record and anything it wrote.
            try:
                await runs.request_cancel(job_id, evaluation_id, force=True)
            except Exception:  # noqa: BLE001 - there may be nothing left to stop
                logger.warning("Could not stop evaluation %s of a deleted version", evaluation_id, exc_info=True)
            await undo()
            raise HTTPException(status_code=404, detail="Version not found.")
        self._listed.pop(job_id, None)
        audit(
            "model_evaluation.started", user=user_id, run=model_run_id, evaluation=evaluation_id, version=version_id,
            split=split, placement="machine", outcome="queued",
        )
        return evaluation_id

    def _max_frames(self) -> int:
        from cvf_core.settings.tunables import get_tunables

        return get_tunables().model_evaluation_max_frames

    async def _trained_on(self, row: dict[str, Any]) -> tuple[str, str]:
        """The names of the dataset and version the model was trained on, for the record's snapshot."""
        job_id, version_id = _text(row.get("annotationJobId")), _text(row.get("versionId"))
        try:
            version = await self._c.services["versions"].get(job_id, version_id) if job_id and version_id else None
            dataset = await self._c.services["datasets"].get(version["datasetId"]) if version and version.get("datasetId") else None
        except Exception:  # noqa: BLE001 - names are a nicety; the record still holds the ids
            logger.warning("Names of the trained-on version not read", exc_info=True)
            return "", ""
        return str((dataset or {}).get("name") or "")[:200], str((version or {}).get("name") or "")[:200]

    async def _expire(self, run: RunRecord) -> bool:
        """Stop an evaluation that has waited in the line longer than QUEUED_EXPIRY; True when it was stopped."""
        runs = self._c.services.get("runs")
        if runs is None or run.state is not RunState.QUEUED or run.queued_at is None:
            return False
        if datetime.now(timezone.utc) - run.queued_at <= store.QUEUED_EXPIRY:
            return False
        try:
            updated = await runs.request_cancel(run.job_id, run.attempt_id, force=False)
        except (RunNotFound, RunConflict, InvalidTransition):
            return False
        except Exception:  # noqa: BLE001
            logger.warning("Could not expire evaluation %s", run.attempt_id, exc_info=True)
            return False
        return updated.state is RunState.CANCELLED

    # -- reading -------------------------------------------------------------------------------------------------

    async def _records(self, job_id: str, *, fresh: bool = False, limit: int | None = None) -> list[dict[str, Any]]:
        """The job's evaluation records, newest first. A listing is reused for a few seconds unless ``fresh``.

        ``limit`` reads only that many of the newest records and bypasses the cache (a partial listing is never cached).
        """
        blob = self._c.blob_client
        if blob is None:
            return []
        if limit is not None:
            return await asyncio.to_thread(store.read_records, blob, self._container_name, job_id, limit)
        now = time.monotonic()
        cached = self._listed.get(job_id)
        if cached is not None and not fresh and now - cached[0] < store.LIST_CACHE_SECONDS:
            return cached[1]
        records = await asyncio.to_thread(store.read_records, blob, self._container_name, job_id)
        self._listed[job_id] = (now, records)
        return records

    async def _record(self, dataset: dict[str, Any], version: dict[str, Any], evaluation_id: str) -> dict[str, Any]:
        """One evaluation's record (one blob read), checked against the path. EvaluationNotFound for anything else."""
        blob = self._c.blob_client
        if blob is None or not store.is_evaluation_id(evaluation_id):
            raise EvaluationNotFound
        record = await asyncio.to_thread(store.read_record, blob, self._container_name, version["jobId"], evaluation_id)
        if (
            record is None or record["datasetId"] != dataset["datasetId"] or record["versionId"] != version["versionId"]
            or record["jobId"] != version["jobId"]
        ):
            raise EvaluationNotFound
        return record

    async def _view(self, record: dict[str, Any], *, with_document: bool) -> dict[str, Any]:
        """One evaluation as the API serves it: mapped states and reasons, and the parsed document when asked for."""
        evaluation_id, job_id = record["evaluationId"], record["jobId"]
        runs = self._c.services.get("runs")
        dispatch: RunRecord | None = None
        if runs is not None:
            try:
                dispatch = await runs.get(job_id, evaluation_id)
            except RunNotFound:
                dispatch = None
        training = self._c.services["training"]
        deleted = await training.run_row(record["modelRunId"]) is None
        model = record["model"]
        view: dict[str, Any] = {
            "evaluationId": evaluation_id, "datasetId": record["datasetId"], "versionId": record["versionId"],
            "split": record["split"], "state": "QUEUED", "percent": 0.0, "stage": None, "createdAt": record["createdAt"],
            "finishedAt": None, "placement": "machine", "error": None,
            "model": {
                "runId": record["modelRunId"], "baseModel": model["baseModel"], "family": model["family"],
                "task": model["task"], "trainedOnDataset": model["trainedOnDataset"],
                "trainedOnVersion": model["trainedOnVersion"], "weightsSha256": model["weightsSha256"], "deleted": deleted,
            },
            "classes": evaluation_class_names(record["modelClasses"], record["versionClasses"]),
            "document": None,
        }
        if dispatch is None:
            created = datetime.fromisoformat(record["createdAt"])
            if datetime.now(timezone.utc) - created > store.RECORD_GRACE:
                view.update(state="FAILED", error=store.GENERIC)
            return view
        expired = await self._expire(dispatch)
        if expired:
            dispatch = await runs.get(job_id, evaluation_id)
        view["finishedAt"] = dispatch.finished_at.isoformat() if dispatch.finished_at else None
        view["stage"] = dispatch.stage if dispatch.stage in store.STAGES else None
        state = dispatch.state
        if state is RunState.COMPLETED:
            if not with_document:
                view.update(state="COMPLETED", percent=100.0)
                return view
            document = await self._document(record)
            if document is None:
                view.update(state="FAILED", error=store.UNREADABLE)
            else:
                view.update(state="COMPLETED", percent=100.0, document=document)
        elif state is RunState.FAILED:
            view.update(state="FAILED", error=store.failure_reason(dispatch.error))
        elif state is RunState.CANCELLED:
            view.update(state="CANCELLED", error=store.EXPIRED if expired else store.STOPPED)
        elif state in (RunState.QUEUED, RunState.DRAFT, RunState.RETRYING):
            view["state"] = "QUEUED"
        else:
            view.update(state="RUNNING", percent=max(0.0, min(99.0, float(dispatch.progress))))
        return view

    async def _document(self, record: dict[str, Any]) -> dict[str, Any] | None:
        """The stored document, read with a bound and parsed against the record; None when it is anything else."""
        blob = self._c.blob_client
        if blob is None:
            return None
        try:
            raw = await asyncio.to_thread(
                store.read_document, blob, self._container_name, record["jobId"], record["evaluationId"],
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Evaluation %s: document not read (%s)", record["evaluationId"], type(exc).__name__)
            return None
        if raw is None or len(raw) > store.MAX_DOCUMENT_BYTES:
            return None
        family = load_training_contract().family(record["model"]["family"])
        if family is None or family.evaluation is None:
            return None
        expected = ExpectedEvaluation(
            evaluation_id=record["evaluationId"], split=record["split"],
            classes=evaluation_class_names(record["modelClasses"], record["versionClasses"]),
            metrics=family.evaluation.metrics,
        )
        return parse_evaluation_document(raw, expected)

    async def get(self, dataset: dict[str, Any], version: dict[str, Any], evaluation_id: str) -> dict[str, Any]:
        """One evaluation. A poll while it is active costs one record read; the document is read once it is completed."""
        record = await self._record(dataset, version, evaluation_id)
        return await self._view(record, with_document=True)

    async def list_for_version(self, dataset: dict[str, Any], version: dict[str, Any]) -> list[dict[str, Any]]:
        """The version's evaluations, newest first, without their documents."""
        records = [
            r for r in await self._records(version["jobId"])
            if r["datasetId"] == dataset["datasetId"] and r["versionId"] == version["versionId"]
        ]
        return [await self._view(r, with_document=False) for r in records]

    async def outputs_for(self, job_id: str, version_id: str | None) -> list[dict[str, Any]]:
        """The job's evaluations (of one version, or all) as outputs-list entries, newest first, without their documents."""
        found: list[dict[str, Any]] = []
        for record in await self._records(job_id):
            if version_id and record["versionId"] != version_id:
                continue
            view = await self._view(record, with_document=False)
            found.append({
                "outputId": record["evaluationId"], "tool": "evaluate", "kind": "evaluation", "jobId": job_id,
                "versionId": record["versionId"],
                "settings": {"modelRunId": record["modelRunId"], "split": record["split"], "baseModel": record["model"]["baseModel"]},
                "state": view["state"], "percent": view["percent"], "createdAt": record["createdAt"],
                "endedAt": view["finishedAt"], "error": view["error"],
                "result": {"evaluationId": record["evaluationId"] if view["state"] == "COMPLETED" else None},
            })
        return found

    async def can_evaluate(self, run: dict[str, Any]) -> bool:
        """True when this training run (a listing row) is offered the evaluate tool: it was trained on a machine, with a family
        that has an evaluation. The candidates route says the rest (machines, classes, frames) per version."""
        run_id = run["runId"]
        trained = await self._training_dispatch(run.get("jobId"), run_id, strict=False)
        if self._origin(trained) != "machine":
            return False
        facts = await self._package.facts(run_id)
        family = self._contract_family(facts) if facts else None
        return family is not None and family.evaluation is not None

    async def cancel(self, dataset: dict[str, Any], version: dict[str, Any], evaluation_id: str, user_id: int) -> dict[str, Any]:
        record = await self._record(dataset, version, evaluation_id)
        runs = self._runs()
        try:
            run = await runs.get(record["jobId"], evaluation_id)
            if run.state not in TERMINAL:
                await runs.request_cancel(record["jobId"], evaluation_id, force=False)
                audit(
                    "model_evaluation.cancelled", user=user_id, run=record["modelRunId"], evaluation=evaluation_id,
                    version=record["versionId"], split=record["split"], placement="machine", outcome="requested",
                )
        except (RunNotFound, RunConflict, InvalidTransition):
            pass  # it ended meanwhile: the view below says how
        return await self._view(record, with_document=False)

    async def frame_links(
        self, dataset: dict[str, Any], version: dict[str, Any], evaluation_id: str, only: int | None = None,
    ) -> list[dict[str, Any]]:
        """Short-lived links to the worst-frame pictures of a completed evaluation.

        Only indexes of the parsed document get a link, and only after the blob's size and type were checked; a picture that
        fails either check is left out. ``only`` narrows to one index, which must be in the document (else EvaluationNotFound).
        """
        record = await self._record(dataset, version, evaluation_id)
        document = await self._document(record)
        if document is None:
            raise EvaluationNotFound
        worst = {w["index"]: w for w in document["worst"]}
        if only is not None and only not in worst:
            raise EvaluationNotFound
        blob = self._blob()
        container = self._container_name
        links: list[dict[str, Any]] = []
        for index in sorted(worst) if only is None else [only]:
            key = keys.evaluation_frame_key(record["jobId"], evaluation_id, index)
            try:
                props = await asyncio.to_thread(blob.get_properties, container, key)
            except Exception:  # noqa: BLE001
                logger.warning("Evaluation %s: frame %s not read", evaluation_id, index, exc_info=True)
                props = None
            if (
                props is None or int(props["size"]) > store.MAX_FRAME_BYTES
                or str(props.get("content_type") or "").split(";")[0].strip().lower() != store.FRAME_CONTENT_TYPE
            ):
                if only is not None:
                    raise EvaluationNotFound
                continue
            try:
                url = await asyncio.to_thread(
                    blob.generate_download_sas, container, key, FRAME_LINK_SECONDS,
                    content_disposition=f'inline; filename="frame-{index}.jpg"', content_type=store.FRAME_CONTENT_TYPE,
                )
            except (BlobStorageError, ValueError) as exc:
                raise HTTPException(status_code=503, detail="Blob storage is unavailable") from exc
            links.append({"index": index, "frame": worst[index]["frame"], "url": url})
        return links

    def _first_in_window(self, event: str, user_id: int, evaluation_id: str) -> bool:
        """True the first time this user is seen to do ``event`` on the evaluation within OPENED_AUDIT_WINDOW."""
        now = time.monotonic()
        if len(self._noted) > 2048:
            self._noted = {k: t for k, t in self._noted.items() if now - t < OPENED_AUDIT_WINDOW}
        seen = self._noted.get((event, user_id, evaluation_id))
        if seen is not None and now - seen < OPENED_AUDIT_WINDOW:
            return False
        self._noted[(event, user_id, evaluation_id)] = now
        return True

    def note_opened(self, view: dict[str, Any], user_id: int) -> None:
        """One ``model_evaluation.opened`` line when a user reads a completed evaluation, once per window and not per poll."""
        if view["state"] != "COMPLETED" or not self._first_in_window("opened", user_id, view["evaluationId"]):
            return
        audit(
            "model_evaluation.opened", user=user_id, run=view["model"]["runId"], evaluation=view["evaluationId"],
            version=view["versionId"], split=view["split"], placement="machine", outcome="opened",
        )

    def review_opened(self, record: dict[str, Any], user_id: int) -> None:
        """One ``model_evaluation.review_opened`` line per user and evaluation per window; a user sending more than
        REVIEW_OPENED_PER_MINUTE of them a minute is refused (429)."""
        now = time.monotonic()
        hits = self._reviews.setdefault(user_id, deque())
        while hits and now - hits[0] >= 60.0:
            hits.popleft()
        if len(hits) >= REVIEW_OPENED_PER_MINUTE:
            raise HTTPException(status_code=429, detail=TOO_FAST)
        hits.append(now)
        if not self._first_in_window("review_opened", user_id, record["evaluationId"]):
            return
        audit(
            "model_evaluation.review_opened", user=user_id, run=record["modelRunId"], evaluation=record["evaluationId"],
            version=record["versionId"], split=record["split"], placement="machine", outcome="opened",
        )

    async def opened(self, dataset: dict[str, Any], version: dict[str, Any], evaluation_id: str, user_id: int) -> None:
        self.review_opened(await self._record(dataset, version, evaluation_id), user_id)

    # -- the broker's claim-time check -----------------------------------------------------------------------------

    async def claim_allowed(self, run: RunRecord) -> bool | None:
        """Whether the run's user still owns the model run its request names, checked at claim.

        True: the owner; the run may be claimed. False: not the owner (the model is gone, or is another user's, or the request
        names none); the run is stopped. None: it could not be checked (storage failed); the caller leaves the run queued and
        tries again at the next poll, so a storage hiccup never cancels a good run.

        The ``training`` container has no owner check of its own in the broker, so this is the second look at the one thing
        the artifact scope cannot see.
        """
        from cvf_core.domain.models import User
        from occiplab_api.auth.ownership import user_owns_job_id

        try:
            request = await self._runs().read_request(run)
            model_run_id = request.get("model_run_id") if isinstance(request, dict) else None
            if not isinstance(model_run_id, str) or keys.TRAINING_RUN_ID.fullmatch(model_run_id) is None:
                return False
            job_id = await self._c.services["training"].get_run_job_id(model_run_id)
            if not job_id:
                return False
            return await user_owns_job_id(self._c, User(user_id=run.user_id, display_name="", email=""), job_id)
        except Exception:  # noqa: BLE001 - could not check: not an answer
            logger.warning("Evaluation %s: claim check failed", run.attempt_id, exc_info=True)
            return None

    # -- the end of a run ------------------------------------------------------------------------------------------

    async def on_run_ended(self, run: Any) -> None:
        """An evaluation's run ended: sweep a prefix no record owns, one audit line, a fixed-word notification (never a worker's text).

        A run that ends after its version, job or dataset was deleted has no record: whatever it wrote is removed here, so a
        worker that finishes late leaves nothing behind. A cancelled evaluation tells nobody (the person asked for it).
        """
        state, reason = store.run_outcome(run)
        if state not in ("COMPLETED", "FAILED", "CANCELLED") or not store.is_evaluation_id(str(run.attempt_id)):
            return
        blob = self._c.blob_client
        record = None
        if blob is not None:
            record = await asyncio.to_thread(store.read_record, blob, self._container_name, run.job_id, run.attempt_id)
            if record is None:
                try:
                    await asyncio.to_thread(store.delete_prefix, blob, self._container_name, run.job_id, run.attempt_id)
                except Exception:  # noqa: BLE001
                    logger.warning("Could not sweep the files of evaluation %s", run.attempt_id, exc_info=True)
                return
        if record is None:
            return
        document_ok = True
        if state == "COMPLETED":
            document_ok = await self._document(record) is not None
            if not document_ok:
                state, reason = "FAILED", store.UNREADABLE
        audit(
            f"model_evaluation.{'completed' if state == 'COMPLETED' else 'failed' if state == 'FAILED' else 'cancelled'}",
            user=run.user_id, run=record["modelRunId"], evaluation=run.attempt_id, version=record["versionId"],
            split=record["split"], placement="machine", outcome=state.lower(),
        )
        if state == "CANCELLED":
            return
        done = state == "COMPLETED"
        await self._c.services["notifications"].notify(
            int(run.user_id), type=f"model-evaluation.{'completed' if done else 'failed'}",
            level="success" if done else "error", title="Evaluation ready" if done else "Evaluation failed",
            body="" if done else (reason or store.GENERIC),
            source={
                "jobId": run.job_id, "datasetId": record["datasetId"], "versionId": record["versionId"],
                "evaluationId": run.attempt_id,
            },
            dedupe_key=f"model-evaluation:{run.attempt_id}",
        )

    # -- deletion --------------------------------------------------------------------------------------------------

    async def remove_for_version(self, job_id: str, version_id: str) -> list[str]:
        """Cancel the version's active evaluations, wait for them to stop, then delete their records and prefixes.

        Returns the prefixes that could not be deleted. A run that is still alive after the wait is stopped by force; whatever
        it writes later is swept when its run ends (:meth:`on_run_ended`), because the record is gone by then.
        """
        return await self._remove(job_id, lambda r: r["versionId"] == version_id)

    async def remove_for_job(self, job_id: str, keep_versions: set[str] | None = None) -> list[str]:
        """Remove the evaluations of every version of the job that is not kept."""
        kept = keep_versions or set()
        orphaned = await self._remove(job_id, lambda r: r["versionId"] not in kept)
        blob = self._c.blob_client
        if not kept and blob is not None:
            # Nothing of the job is kept: whatever else sits under its evaluation folder (a half-written start) goes too.
            try:
                await asyncio.to_thread(store.delete_all_for_job, blob, self._container_name, job_id)
            except Exception:  # noqa: BLE001
                logger.warning("Failed to delete the evaluation folder of job %s", job_id, exc_info=True)
                orphaned.append(f"{self._container_name}/evaluations/{job_id}/")
        return orphaned

    async def _remove(self, job_id: str, chosen) -> list[str]:
        blob = self._c.blob_client
        if blob is None:
            return []
        container = self._container_name
        try:
            records = [r for r in await asyncio.to_thread(store.read_records, blob, container, job_id, None) if chosen(r)]
        except Exception:  # noqa: BLE001
            logger.warning("Evaluations of job %s not listed", job_id, exc_info=True)
            records = []
        runs = self._c.services.get("runs")
        if runs is not None:
            await self._stop(runs, job_id, [r["evaluationId"] for r in records])
        orphaned: list[str] = []
        for record in records:
            try:
                await asyncio.to_thread(store.delete_prefix, blob, container, job_id, record["evaluationId"])
                await asyncio.to_thread(store.delete_record, blob, container, job_id, record["evaluationId"])
            except Exception:  # noqa: BLE001
                logger.warning("Failed to delete evaluation %s", record["evaluationId"], exc_info=True)
                orphaned.append(f"{container}/{keys.evaluation_prefix(job_id, record['evaluationId'])}")
        self._listed.pop(job_id, None)
        return orphaned

    async def _stop(self, runs: Any, job_id: str, evaluation_ids: list[str]) -> None:
        """Ask each active evaluation to stop, wait up to CANCEL_WAIT_SECONDS for all, then force the rest."""
        pending: list[str] = []
        for evaluation_id in evaluation_ids:
            try:
                run = await runs.get(job_id, evaluation_id)
                if run.state not in TERMINAL:
                    await runs.request_cancel(job_id, evaluation_id, force=False)
                    pending.append(evaluation_id)
            except (RunNotFound, RunConflict, InvalidTransition):
                continue
            except Exception:  # noqa: BLE001
                logger.warning("Could not cancel evaluation %s", evaluation_id, exc_info=True)
        deadline = time.monotonic() + CANCEL_WAIT_SECONDS
        while pending and time.monotonic() < deadline:
            still = []
            for evaluation_id in pending:
                try:
                    if (await runs.get(job_id, evaluation_id)).state not in TERMINAL:
                        still.append(evaluation_id)
                except RunNotFound:
                    continue
            pending = still
            if pending:
                await asyncio.sleep(CANCEL_POLL_SECONDS)
        for evaluation_id in pending:
            try:
                await runs.request_cancel(job_id, evaluation_id, force=True)
            except (RunNotFound, RunConflict, InvalidTransition):
                continue
            except Exception:  # noqa: BLE001
                logger.warning("Could not force-stop evaluation %s", evaluation_id, exc_info=True)


def service_for(container: Any, package: Any = None) -> EvaluationService:
    """The container's evaluation service, made on first use together with the package service it shares its hash with."""
    service = container.services.get("model_evaluation")
    if service is None:
        if package is None:
            package = container.services.get("model_package")
            if package is None:
                from occiplab_api.services.model_package import PackageService

                package = container.services["model_package"] = PackageService(container)
        service = container.services["model_evaluation"] = EvaluationService(container, package)
    return service


__all__ = ["EvaluationNotFound", "EvaluationService", "service_for"]
