"""Trying a model on an image or a video: start, read, download and deletion.

The trust rules, in one place:

* Two resources are named by one request. The model run is checked with ``require_run_access`` by the route; a video run's source job
  is checked with ``ensure_job_owner`` before :meth:`PredictionService.start` runs, and every key uses the returned job's own id and
  video, never the body's text. A record binds ``{modelRunId, jobId, userId, source}`` and every read checks the record's model run
  against the path: a record of model A read through model B is one 404.
* A model is tried only on the machine it was trained on (``machine_model_runs`` holds the rule both this kind and the evaluation use).
* A worker's text and result are never served: failures map to a closed set of reasons, the stored document is read with a bound and
  parsed by core against the record, and a picture link exists only for a completed image run whose document parsed.
* The result document is the one thing a user's machine writes that this process then parses, so reading is bounded: the poll and the
  list never read a document; one semaphore covers read, parse and file building for the whole process; ``/document``, ``/picture``
  and ``/download`` share one per-user window.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import partial
from typing import Any, TypeVar

from fastapi import HTTPException

from cvf_core.blob import keys
from cvf_core.blob.client import BlobStorageError
from cvf_core.domain.class_labels import safe_class_label
from cvf_core.domain.licences import effective_tier
from cvf_core.domain.model_package import WEIGHTS_BLOB
from cvf_core.domain.prediction_document import (
    PREDICTION_TASKS,
    ExpectedPrediction,
    parse_prediction_document,
)
from cvf_core.domain.prediction_files import coco_json, yolo_zip
from cvf_core.domain.state_machine import RunState
from cvf_core.domain.training_contract import load_training_contract
from cvf_core.queue.messages import JobKind
from occiplab_api import model_predictions as store
from occiplab_api.audit import audit
from occiplab_api.compute.placement import Placement
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.dispatch.service import RunConflict, RunLimitReached, RunNotFound
from occiplab_api.services import machine_model_runs as machine_runs
from occiplab_api.services.entitlements import allows
from occiplab_api.services.model_package import _text
from occiplab_api.services.training_service import effective_name, run_number

logger = logging.getLogger(__name__)
T = TypeVar("T")

LICENCE = "This model needs a licence your account does not have."
FAMILY_NOT_YET = "This kind of model cannot be tried yet."
NO_MODEL = "This model has no trained weights to run."
CLASSES_UNREADABLE = "This model's classes could not be read."
NOT_YET = "This model cannot be tried yet."
NO_MACHINE = (
    "None of your machines can run this model. A model trained on your machine can be tried only on a Windows machine with the connector."
)
NO_VIDEO = "This job has no video to run the model on."
NOT_DONE = "The result is not ready."
NOT_AN_IMAGE = "The picture must be a JPEG or a PNG."
IMAGE_TOO_BIG = "The picture is larger than 10 MB."
ALREADY_RUNNING = "A model is already running."
ALREADY_RUNNING_HERE = "A model is already running on this model's job."
TOO_MANY_UPLOADS = "Too many pictures are being uploaded. Try again shortly."
TOO_FAST = "You started several runs in a minute. Try again shortly."
TOO_MANY_READS = "You read results several times in a minute. Try again shortly."
TOO_MANY_RESULTS = "This model has too many results. Delete some and try again."
TOO_BIG = "This model has too many classes to run."
BAD_SIZE = "This model's input size cannot be used."
WEIGHTS_MISMATCH = "The weights no longer match the checksum recorded at the end of training, so they cannot be run."
BUSY = machine_runs.BUSY
# One user starts at most this many runs a minute (the sliding window is per process).
START_PER_MINUTE = 6
# Image bodies read at once: one per user, and this many in the whole process (a body is up to 10 MiB held in memory).
MAX_BODIES_PER_USER = 1
MAX_BODIES_TOTAL = 4
# One user reads at most this many documents, pictures and downloads a minute.
READ_PER_MINUTE = 30
# How long a deletion waits for an active run to stop before it forces the stop.
CANCEL_WAIT_SECONDS = machine_runs.CANCEL_WAIT_SECONDS
CANCEL_POLL_SECONDS = machine_runs.CANCEL_POLL_SECONDS
PICTURE_LINK_SECONDS = 300
# An image body that has not arrived in this long is dropped (408) and its slot freed.
IMAGE_READ_SECONDS = 30.0
# An open of one prediction by one user is audited once per window, whatever the number of polls or clicks.
OPENED_AUDIT_WINDOW = 300.0
DOWNLOAD_FORMATS = ("coco", "yolo")

# The closed reasons a model can be refused for (code -> text is carried with the code).
REASONS = ("licence", "family", "weights", "not-yet", "no-machine")


class PredictionNotFound(LookupError):
    """No such prediction on this model (404)."""


class PredictionService:
    def __init__(self, container: Any, package: Any) -> None:
        self._c = container
        self._package = package
        self._starting: dict[int, asyncio.Lock] = {}
        self._starts: dict[int, deque[float]] = {}
        self._reads: dict[int, deque[float]] = {}
        self._listed: dict[str, tuple[float, list[dict[str, Any]]]] = {}
        self._noted: dict[tuple[str, int, str], float] = {}
        # One document is read, parsed and turned into a file at a time in this process: the document is written by a user's machine.
        # One dedicated worker thread does every read, parse and build, so they run one at a time, a request cancelled while its parse runs
        # does not free the turn early, and waiting readers hold no thread of the shared I/O pool.
        self._parse_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prediction-parse")
        # Image bodies being read now: per user and in the process (taken after the checks, released when the read ends).
        self._bodies: dict[int, int] = {}
        self._bodies_total = 0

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

    # -- can this model be tried ---------------------------------------------------------------------------------

    @staticmethod
    def _class_names_ok(names: Any) -> bool:
        return (
            isinstance(names, list) and 1 <= len(names) <= 1000 and len(set(names)) == len(names)
            and all(isinstance(n, str) and 0 < len(n) <= 100 and n == safe_class_label(n) for n in names)
        )

    async def refusal(
        self, run_id: str, user: Any, *, facts: dict[str, Any] | None, trained: RunRecord | None, pools: set[str],
    ) -> tuple[str, str] | None:
        """The same answer as a start gets, from what the caller has already read (the models list reads each once for every model).

        ``facts`` is ``PackageService.facts``, ``trained`` the training run's dispatch row and ``pools`` the ready pools for this kind
        (``machine_runs.ready_pools(..., JobKind.MODEL_PREDICT)``). Nothing more is read per model but the run row, which is in memory.
        """
        return await self._runnable(run_id, user, known=(facts, trained, pools))

    async def _runnable(
        self, run_id: str, user: Any, known: tuple[dict[str, Any] | None, RunRecord | None, set[str]] | None = None,
    ) -> tuple[str, str] | None:
        """``(code, message)`` for the first reason this model cannot be tried, else None. Order: licence, family, weights, origin, machine.

        Reads the run row, the package facts and the dispatch row; never reads or hashes a weight file. ``known`` hands in the facts,
        the dispatch row and the ready pools already read, so a list of models asks each question once (the rules stay here).
        """
        training = self._c.services["training"]
        run = await training.run_row(run_id)
        if run is None:
            return "weights", NO_MODEL
        model_id = _text(run.get("modelId"))
        try:
            tier = effective_tier(model_id) if model_id else None
        except Exception:  # noqa: BLE001 - a model the catalogue does not know has no tier: the family check below refuses it
            tier = None
        if tier is not None and not allows(user, tier):
            return "licence", LICENCE
        facts = known[0] if known is not None else await self._package.facts(run_id)
        if facts is None:
            return "weights", NO_MODEL
        family = self._contract_family(facts)
        if family is None or family.prediction is None or facts["task"] != family.task or facts["task"] not in PREDICTION_TASKS:
            return "family", FAMILY_NOT_YET
        if await machine_runs.model_row(self._c, run_id) is None:
            return "weights", NO_MODEL
        if not self._class_names_ok(facts["classNames"]):
            return "weights", CLASSES_UNREADABLE
        size = facts["inputSize"]
        if isinstance(size, bool) or not isinstance(size, int) or not 32 <= size <= 4096:
            return "family", BAD_SIZE
        if known is not None:
            trained = known[1]
        else:
            trained = await machine_runs.training_dispatch(self._c, run.get("annotationJobId"), run_id, strict=False, not_yet=NOT_YET)
        if machine_runs.origin(trained) != "machine":
            return "not-yet", NOT_YET
        assert trained is not None
        pools = known[2] if known is not None else await machine_runs.ready_pools(self._c, int(user.user_id), JobKind.MODEL_PREDICT)
        if trained.pool_id not in pools:
            return "no-machine", NO_MACHINE
        return None

    async def listing(self, run_id: str, job_id: str, user: Any) -> dict[str, Any]:
        """``{runnable, reason, message, items}``: whether the model can be tried and its results, newest first (no document is read)."""
        refusal = await self._runnable(run_id, user)
        records = [r for r in await self._records(job_id) if r["modelRunId"] == run_id]
        items = [await self._view(r) for r in records]
        return {
            "runnable": refusal is None, "reason": refusal[0] if refusal else None, "message": refusal[1] if refusal else None,
            "items": items,
        }

    # -- starting ------------------------------------------------------------------------------------------------

    async def precheck(self, run_id: str, user: Any) -> None:
        """What can be refused before a picture is read: the model can be tried, the user may start, nothing of the user's runs.

        The route calls this before it reads an image body, so a refused start costs no upload. It charges nothing.
        """
        refusal = await self._runnable(run_id, user)
        if refusal is not None:
            raise HTTPException(status_code=409, detail=refusal[1])
        await self._ensure_none_active(int(user.user_id))
        self._rate_check(int(user.user_id))

    async def start(
        self, run_id: str, job_id: str, user: Any, *, source: str, source_job: Any = None, image: bytes | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Start a run: ``(the prediction's view, created)``.

        The caller has checked the model run's owner (and, for a video, the source job's owner: ``source_job`` is the job it
        returned) and, for an image, the type of the bytes. ``job_id`` is the job the model was trained from.
        """
        assert source in ("image", "video")
        user_id = int(user.user_id)
        refusal = await self._runnable(run_id, user)
        if refusal is not None:
            raise HTTPException(status_code=409, detail=refusal[1])
        row = await machine_runs.model_row(self._c, run_id)
        facts = await self._package.facts(run_id)
        if row is None or facts is None:
            raise HTTPException(status_code=409, detail=NO_MODEL)
        trained = await machine_runs.training_dispatch(self._c, row.get("annotationJobId"), run_id, strict=True, not_yet=NOT_YET)
        placement = await machine_runs.place(self._c, trained, user_id, JobKind.MODEL_PREDICT, not_yet=NOT_YET, no_machine=NO_MACHINE)

        lock = self._starting.setdefault(user_id, asyncio.Lock())
        async with lock:
            await self._ensure_none_active(user_id)
            self._rate_check(user_id)
            await self._ensure_room(job_id, run_id)
            video = await self._pin_video(source_job) if source == "video" else None
            state = await self._package.weights_state(run_id, str(user_id))
            if state is None:
                raise HTTPException(status_code=409, detail=NO_MODEL)
            _, weights_sha, checksum = state
            if checksum == "mismatch":
                raise HTTPException(status_code=409, detail=WEIGHTS_MISMATCH)
            if checksum == "unavailable" or weights_sha is None:
                raise HTTPException(status_code=503, detail=BUSY)
            self._rate_charge(user_id)
            prediction_id = await self._start_locked(
                user_id, job_id, run_id, facts, placement, weights_sha, source, video, image,
            )
        blob, container = self._blob(), self._container_name
        record = await asyncio.to_thread(store.read_record, blob, container, job_id, prediction_id)
        view = await self._view(record) if record else None
        if view is None:
            raise HTTPException(status_code=404, detail="Prediction not found.")
        return view, True

    async def _pin_video(self, job: Any) -> dict[str, Any]:
        """The job's video as it is now: its container, key and ETag. The key is built from the job's own id and file."""
        file = getattr(job, "video_file", "") or ""
        if not file:
            raise HTTPException(status_code=409, detail=NO_VIDEO)
        container = self._c.settings.blob.video_container
        try:
            key = keys.video_key(job.job_id, file)
            props = await asyncio.to_thread(self._blob().get_properties, container, key)
        except ValueError:
            raise HTTPException(status_code=409, detail=NO_VIDEO) from None
        if props is None:
            raise HTTPException(status_code=409, detail=NO_VIDEO)
        return {"jobId": job.job_id, "file": file, "container": container, "key": key, "etag": props.get("etag")}

    def _rate_check(self, user_id: int) -> None:
        """Refuse (429) when the user has used this minute's starts. Charges nothing; the slot is charged (``_rate_charge``) once the weights
        are checked, just before the run is queued, so a start refused later by the queue (a conflict, a limit) has still used its slot.
        The active-run check and these windows are per process, like the evaluation service's."""
        now = time.monotonic()
        hits = self._starts.setdefault(user_id, deque())
        while hits and now - hits[0] >= 60.0:
            hits.popleft()
        if len(hits) >= START_PER_MINUTE:
            raise HTTPException(status_code=429, detail=TOO_FAST)

    @asynccontextmanager
    async def reading_image(self, user_id: int):
        """Hold one of a user's image-body slots while a body is being read: 1 per user and MAX_BODIES_TOTAL in the process, else 429."""
        if self._bodies.get(user_id, 0) >= MAX_BODIES_PER_USER or self._bodies_total >= MAX_BODIES_TOTAL:
            raise HTTPException(status_code=429, detail=TOO_MANY_UPLOADS)
        self._bodies[user_id] = self._bodies.get(user_id, 0) + 1
        self._bodies_total += 1
        try:
            yield
        finally:
            self._bodies_total -= 1
            left = self._bodies.get(user_id, 1) - 1
            if left > 0:
                self._bodies[user_id] = left
            else:
                self._bodies.pop(user_id, None)

    def _rate_charge(self, user_id: int) -> None:
        self._starts.setdefault(user_id, deque()).append(time.monotonic())

    def _read_window(self, user_id: int) -> None:
        """One slot of the user's shared window for documents, pictures and downloads; 429 when the minute's slots are used."""
        now = time.monotonic()
        hits = self._reads.setdefault(user_id, deque())
        while hits and now - hits[0] >= 60.0:
            hits.popleft()
        if len(hits) >= READ_PER_MINUTE:
            raise HTTPException(status_code=429, detail=TOO_MANY_READS)
        hits.append(now)

    async def _ensure_none_active(self, user_id: int) -> None:
        """One active run per user, across every model. One stuck in the line for too long is stopped first."""
        active = [r for r in await self._runs().list_active_runs(user_id) if r.kind is JobKind.MODEL_PREDICT]
        if [r for r in active if not await self._expire(r)]:
            raise HTTPException(status_code=409, detail=ALREADY_RUNNING)

    async def _ensure_room(self, job_id: str, run_id: str) -> None:
        """A model keeps at most MAX_PER_MODEL results, and the job's folder at most MAX_RECORDS (so a listing reads a bounded number)."""
        blob, container = self._blob(), self._container_name
        if len(await asyncio.to_thread(store.record_ids, blob, container, job_id, None)) >= store.MAX_RECORDS:
            raise HTTPException(status_code=409, detail=TOO_MANY_RESULTS)
        mine = [r for r in await self._records(job_id, fresh=True) if r["modelRunId"] == run_id]
        if len(mine) >= store.MAX_PER_MODEL:
            raise HTTPException(status_code=409, detail=TOO_MANY_RESULTS)

    async def _intact(self, run_id: str, source: dict[str, Any] | None) -> bool:
        """True while the model run is still a trained, published model and the source job still has the pinned video.

        Any error reading either answers False, so a start that cannot be shown to be sound is always undone.
        """
        try:
            if await machine_runs.model_row(self._c, run_id) is None:
                return False
            if source is None:
                return True
            job = await self._c.services["job"].get_job(source["jobId"])
            if job is None or (getattr(job, "video_file", "") or "") != source["file"]:
                return False
            return await self._video_etag_is(source["key"], source.get("etag"))
        except Exception:  # noqa: BLE001
            logger.warning("A start could not be checked again", exc_info=True)
            return False

    async def _video_etag_is(self, key: str, etag: Any) -> bool:
        """True when the video blob is still the pinned version (no pinned ETag: only that it exists)."""
        props = await asyncio.to_thread(self._blob().get_properties, self._c.settings.blob.video_container, key)
        return props is not None and (not etag or props.get("etag") == etag)

    async def _start_locked(
        self, user_id: int, job_id: str, run_id: str, facts: dict[str, Any], placement: Placement, weights_sha: str,
        source: str, video: dict[str, Any] | None, image: bytes | None,
    ) -> str:
        runs = self._runs()
        blob, container = self._blob(), self._container_name
        prediction_id = store.new_prediction_id()
        family = self._contract_family(facts)
        assert family is not None and family.prediction is not None
        names = facts["classNames"]
        record: dict[str, Any] = {
            "predictionId": prediction_id, "jobId": job_id, "modelRunId": run_id, "userId": user_id, "source": source,
            "task": facts["task"], "classes": names,
            "model": {"baseModel": facts["baseModel"], "family": facts["family"], "imageSize": facts["inputSize"], "weightsSha256": weights_sha},
            "placement": "machine", "weightsOrigin": "machine", "createdAt": store.now_iso(),
        }
        payload: dict[str, Any] = {
            "prediction_id": prediction_id,
            "model_run_id": run_id,
            "family": facts["family"],
            "task": facts["task"],
            "class_names": names,
            "image_size": facts["inputSize"],
            "weights_key": keys.training_key(run_id, WEIGHTS_BLOB),
            "weights_sha256": weights_sha,
            "weights_origin": "machine",
            "source": source,
            "prediction_prefix": keys.prediction_prefix(job_id, prediction_id),
            "artifact_container": container,
        }
        if video is not None:
            record.update(sourceJobId=video["jobId"], videoFile=video["file"], videoEtag=video["etag"])
            payload["source_video"] = {"container": video["container"], "key": video["key"], "etag": video["etag"]}
        else:
            payload["source_image_key"] = keys.prediction_image_key(job_id, prediction_id)
        if store.clean_record(record, job_id, prediction_id) is None:
            raise HTTPException(status_code=409, detail=CLASSES_UNREADABLE)
        source_job_id = video["jobId"] if video is not None else None

        async def undo() -> None:
            await self._discard(job_id, prediction_id, source_job_id)

        try:
            try:
                await asyncio.to_thread(store.write_record, blob, container, record)
            except ValueError:
                raise HTTPException(status_code=409, detail=TOO_BIG) from None
            if video is not None:
                await asyncio.to_thread(store.write_marker, blob, container, video["jobId"], job_id, prediction_id)
            elif image is not None:
                await asyncio.to_thread(store.write_image, blob, container, job_id, prediction_id, image)
            # A delete that listed this model's records or this video's markers before they were written would never have seen them,
            # so the start looks again, and takes its own files back when the model or the video changed.
            if not await self._intact(run_id, video):
                raise HTTPException(status_code=404, detail="Prediction not found.")
        except BaseException:
            # Any refusal, error or cancelled request after the first write takes every file back, and the undo is not itself cancelled.
            await asyncio.shield(undo())
            raise

        try:
            await runs.start_run(job_id, JobKind.MODEL_PREDICT, user_id, payload, attempt_id=prediction_id, placement=placement)
        except RunLimitReached as exc:
            await undo()
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except RunConflict as exc:
            await undo()
            raise HTTPException(status_code=409, detail=ALREADY_RUNNING_HERE) from exc
        except BaseException:
            # Anything else (a cancelled request, a storage error, a placement refusal) may have left the run row behind: stop it, then undo.
            try:
                await asyncio.shield(runs.request_cancel(job_id, prediction_id, force=True))
            except BaseException:  # noqa: BLE001 - there may be no row to stop; the undo below must still run
                pass
            finally:
                await asyncio.shield(undo())
            raise
        if not await self._intact(run_id, video):
            # Deleted while the run was being queued: stop it and take back the record and anything it wrote.
            try:
                await runs.request_cancel(job_id, prediction_id, force=True)
            except Exception:  # noqa: BLE001 - there may be nothing left to stop
                logger.warning("Could not stop prediction %s of a deleted model or video", prediction_id, exc_info=True)
            await undo()
            raise HTTPException(status_code=404, detail="Prediction not found.")
        self._listed.pop(job_id, None)
        audit("model_prediction.started", user=user_id, run=run_id, prediction=prediction_id, source=source, placement="machine", outcome="queued")
        return prediction_id

    async def _discard(self, job_id: str, prediction_id: str, source_job_id: str | None) -> None:
        """Take back every file of one prediction (the record last). Each step is tried; a failure is logged and the rest still run."""
        blob, container = self._blob(), self._container_name
        steps: list[Callable[[], Any]] = [
            lambda: store.delete_prefix(blob, container, job_id, prediction_id),
            lambda: store.delete_image(blob, container, job_id, prediction_id),
        ]
        if source_job_id is not None:
            steps.append(lambda: store.delete_marker(blob, container, source_job_id, job_id, prediction_id))
        steps.append(lambda: store.delete_record(blob, container, job_id, prediction_id))
        for step in steps:
            try:
                await asyncio.to_thread(step)
            except Exception:  # noqa: BLE001
                logger.warning("Could not remove a file of prediction %s", prediction_id, exc_info=True)
        self._listed.pop(job_id, None)

    async def _expire(self, run: RunRecord) -> bool:
        return await machine_runs.expire(self._c, run, store.QUEUED_EXPIRY)

    # -- reading -------------------------------------------------------------------------------------------------

    async def _records(self, job_id: str, *, fresh: bool = False) -> list[dict[str, Any]]:
        """The job's prediction records, newest first. A listing is reused for a few seconds unless ``fresh``."""
        blob = self._c.blob_client
        if blob is None:
            return []
        now = time.monotonic()
        cached = self._listed.get(job_id)
        if cached is not None and not fresh and now - cached[0] < store.LIST_CACHE_SECONDS:
            return cached[1]
        records = await asyncio.to_thread(store.read_records, blob, self._container_name, job_id)
        self._listed[job_id] = (now, records)
        return records

    async def _source_job(self, record: dict[str, Any]) -> Any:
        return await self._c.services["job"].get_job(record["sourceJobId"])

    async def _record(self, run_id: str, job_id: str, prediction_id: str, *, check_source: bool = True) -> dict[str, Any]:
        """One prediction's record (one blob read), checked against the path. PredictionNotFound for anything else.

        The record's model run must be the path's run (all models of a job share the folder). A video run whose job lost or changed
        its video reads as not found.
        """
        blob = self._c.blob_client
        if blob is None or not store.is_prediction_id(prediction_id):
            raise PredictionNotFound
        record = await asyncio.to_thread(store.read_record, blob, self._container_name, job_id, prediction_id)
        if record is None or record["modelRunId"] != run_id or record["jobId"] != job_id:
            raise PredictionNotFound
        if check_source and record["source"] == "video":
            source = await self._source_job(record)
            if source is None or (getattr(source, "video_file", "") or "") != record["videoFile"]:
                raise PredictionNotFound
            try:
                same = await self._video_etag_is(keys.video_key(record["sourceJobId"], record["videoFile"]), record.get("videoEtag"))
            except Exception:  # noqa: BLE001
                same = False
            if not same:
                raise PredictionNotFound
        return record

    async def _view(self, record: dict[str, Any]) -> dict[str, Any]:
        """One prediction as the API serves it: mapped states and reasons. It never reads the document."""
        prediction_id, job_id = record["predictionId"], record["jobId"]
        runs = self._c.services.get("runs")
        dispatch: RunRecord | None = None
        if runs is not None:
            try:
                dispatch = await runs.get(job_id, prediction_id)
            except RunNotFound:
                dispatch = None
        view: dict[str, Any] = {
            "predictionId": prediction_id, "modelRunId": record["modelRunId"], "modelName": None, "modelRunNumber": None,
            "state": "QUEUED", "percent": 0.0, "stage": None,
            "source": record["source"], "createdAt": record["createdAt"], "finishedAt": None, "error": None,
            "sourceJobId": record.get("sourceJobId"), "sourceName": None, "task": record["task"],
        }
        model_row = await self._c.services["training"].run_row(record["modelRunId"])
        if model_row is not None:
            view["modelName"], view["modelRunNumber"] = effective_name(model_row), run_number(model_row)
        if record["source"] == "video":
            job = await self._source_job(record)
            if job is not None:
                try:
                    jobs = self._c.services["job"]
                    await jobs.ensure_names([job])
                    view["sourceName"] = str(jobs.display_name(job))[:200]
                except Exception:  # noqa: BLE001 - a name is a nicety
                    logger.debug("Name of the source job not read", exc_info=True)
        if dispatch is None:
            created = datetime.fromisoformat(record["createdAt"])
            if datetime.now(timezone.utc) - created > store.RECORD_GRACE:
                view.update(state="FAILED", error=store.GENERIC)
            return view
        expired = await self._expire(dispatch)
        if expired:
            dispatch = await runs.get(job_id, prediction_id)
        view["finishedAt"] = dispatch.finished_at.isoformat() if dispatch.finished_at else None
        view["stage"] = dispatch.stage if dispatch.stage in store.STAGES else None
        state = dispatch.state
        if state is RunState.COMPLETED:
            view.update(state="COMPLETED", percent=100.0)
        elif state is RunState.FAILED:
            view.update(state="FAILED", error=store.failure_reason(dispatch.error))
        elif state is RunState.CANCELLED:
            view.update(state="CANCELLED", error=store.EXPIRED if expired else store.STOPPED)
        elif state in (RunState.QUEUED, RunState.DRAFT, RunState.RETRYING):
            view["state"] = "QUEUED"
        else:
            view.update(state="RUNNING", percent=max(0.0, min(99.0, float(dispatch.progress))))
        return view

    async def get(self, run_id: str, job_id: str, prediction_id: str, user_id: int | None = None) -> dict[str, Any]:
        """One prediction's state: the poll. One record read and one run row; the document is not read."""
        record = await self._record(run_id, job_id, prediction_id)
        view = await self._view(record)
        if user_id is not None:
            self._note_opened(view, user_id)
        return view

    # -- the document and what is built from it ------------------------------------------------------------------

    @staticmethod
    def _expected(record: dict[str, Any]) -> ExpectedPrediction:
        return ExpectedPrediction(record["predictionId"], record["task"], record["source"], record["classes"])

    async def _completed(self, record: dict[str, Any]) -> None:
        """404 for a run that is not completed (a document is read only for a finished run)."""
        view = await self._view(record)
        if view["state"] != "COMPLETED":
            raise HTTPException(status_code=409, detail=NOT_DONE)

    async def _built(self, record: dict[str, Any], build: Callable[[dict[str, Any]], T], timings: dict[str, Any] | None = None) -> T | None:
        """Read, parse against the record and build, all inside the one process-wide limit (taken in the thread); None when the document is anything else.

        The read is bounded (MAX_DOCUMENT_BYTES + 1), core refuses a document over its size or bracket count before ``json.loads``, and
        the build runs in a thread so the loop stays free. A builder that refuses the document (ValueError) is the same None. When ``timings``
        is given, the worker thread fills it with ``read_ms`` and ``parse_ms``.
        """
        blob = self._c.blob_client
        if blob is None:
            return None
        container, job_id, prediction_id, expected = self._container_name, record["jobId"], record["predictionId"], self._expected(record)

        def work() -> T | None:
            started = time.perf_counter()
            try:
                raw = store.read_document(blob, container, job_id, prediction_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Prediction %s: document not read (%s)", prediction_id, type(exc).__name__)
                return None
            if timings is not None:
                timings["read_ms"] = (time.perf_counter() - started) * 1000
            if raw is None or len(raw) > store.MAX_DOCUMENT_BYTES:
                return None
            started = time.perf_counter()
            document = parse_prediction_document(raw, expected)
            if timings is not None:
                timings["parse_ms"] = (time.perf_counter() - started) * 1000
            return None if document is None else build(document)

        try:
            return await asyncio.get_running_loop().run_in_executor(self._parse_pool, work)
        except (ValueError, RecursionError):
            return None

    @staticmethod
    def _serialise(document: dict[str, Any]) -> bytes:
        return json.dumps(document, separators=(",", ":"), allow_nan=False).encode("utf-8")

    async def document_bytes(self, run_id: str, job_id: str, prediction_id: str, user_id: int, compress: bool = False) -> bytes:
        """The parsed document of a completed run as bytes, serialised once inside the semaphore (no response model re-walks it).

        ``compress`` gzips the serialised bytes in the same parse-pool thread (the route sets ``Content-Encoding`` from it); the phase
        times of the read are logged as one INFO line naming only the prediction.
        """
        record = await self._record(run_id, job_id, prediction_id)
        await self._completed(record)
        self._read_window(user_id)
        timings: dict[str, Any] = {}

        def build(document: dict[str, Any]) -> bytes:
            started = time.perf_counter()
            serialised = self._serialise(document)
            timings["serialise_ms"] = (time.perf_counter() - started) * 1000
            timings["raw_bytes"] = len(serialised)
            if compress:
                started = time.perf_counter()
                raw = gzip.compress(serialised, compresslevel=5)
                timings["gzip_ms"] = (time.perf_counter() - started) * 1000
            else:
                raw = serialised
                timings["gzip_ms"] = 0.0
            return raw

        raw = await self._built(record, build, timings)
        if raw is None:
            raise HTTPException(status_code=409, detail=store.UNREADABLE)
        self._note_opened({"state": "COMPLETED", "predictionId": prediction_id, "modelRunId": run_id, "source": record["source"]}, user_id)
        logger.info(
            "Prediction %s: document read_ms=%.1f parse_ms=%.1f serialise_ms=%.1f gzip_ms=%.1f raw_bytes=%d sent_bytes=%d",
            prediction_id, timings.get("read_ms", 0.0), timings.get("parse_ms", 0.0), timings.get("serialise_ms", 0.0),
            timings.get("gzip_ms", 0.0), timings.get("raw_bytes", 0), len(raw),
        )
        return raw

    async def download(
        self, run_id: str, job_id: str, prediction_id: str, user_id: int, fmt: str, confidence: float,
    ) -> tuple[bytes, str, str]:
        """``(bytes, file name, media type)`` of the document's detections at or above ``confidence`` in the given format."""
        if fmt not in DOWNLOAD_FORMATS:
            raise HTTPException(status_code=422, detail="format is coco or yolo.")
        record = await self._record(run_id, job_id, prediction_id)
        await self._completed(record)
        self._read_window(user_id)
        if fmt == "coco":
            built = await self._built(record, lambda d: coco_json(d, confidence))
            name, media = f"prediction-{prediction_id}.coco.json", "application/json"
        else:
            built = await self._built(record, lambda d: yolo_zip(d, confidence))
            name, media = f"prediction-{prediction_id}-yolo.zip", "application/zip"
        if built is None:
            raise HTTPException(status_code=409, detail=store.UNREADABLE)
        audit("model_prediction.downloaded", user=user_id, run=run_id, prediction=prediction_id, format=fmt, outcome="served")
        return built, name, media

    async def picture_link(self, run_id: str, job_id: str, prediction_id: str, user_id: int) -> str:
        """A short-lived inline link to the clean picture of a completed image run.

        Only for a completed image run whose document parsed, and only after the blob's size (at most 2 MiB) and type (image/jpeg) were
        checked; anything else is one 404. The uploaded picture itself is never linked.
        """
        record = await self._record(run_id, job_id, prediction_id)
        if record["source"] != "image":
            raise PredictionNotFound
        await self._completed(record)
        self._read_window(user_id)
        if await self._built(record, lambda d: True) is None:
            raise PredictionNotFound
        blob, container = self._blob(), self._container_name
        key = keys.prediction_picture_key(job_id, prediction_id)
        try:
            props = await asyncio.to_thread(blob.get_properties, container, key)
        except Exception:  # noqa: BLE001
            logger.warning("Prediction %s: picture not read", prediction_id, exc_info=True)
            props = None
        if (
            props is None or int(props["size"]) > store.MAX_PICTURE_BYTES
            or str(props.get("content_type") or "").split(";")[0].strip().lower() != store.PICTURE_CONTENT_TYPE
        ):
            raise PredictionNotFound
        try:
            return await asyncio.to_thread(
                blob.generate_download_sas, container, key, PICTURE_LINK_SECONDS,
                content_disposition='inline; filename="picture.jpg"', content_type=store.PICTURE_CONTENT_TYPE,
            )
        except (BlobStorageError, ValueError) as exc:
            raise HTTPException(status_code=503, detail="Blob storage is unavailable") from exc

    def _note_opened(self, view: dict[str, Any], user_id: int) -> None:
        """One ``model_prediction.opened`` line when a user reads a completed prediction, once per window and not per poll."""
        if view["state"] != "COMPLETED":
            return
        now = time.monotonic()
        if len(self._noted) > 2048:
            self._noted = {k: t for k, t in self._noted.items() if now - t < OPENED_AUDIT_WINDOW}
        mark = ("opened", user_id, view["predictionId"])
        seen = self._noted.get(mark)
        if seen is not None and now - seen < OPENED_AUDIT_WINDOW:
            return
        self._noted[mark] = now
        audit(
            "model_prediction.opened", user=user_id, run=view["modelRunId"], prediction=view["predictionId"], source=view["source"],
            placement="machine", outcome="opened",
        )

    # -- the broker's claim-time check -----------------------------------------------------------------------------

    async def claim_allowed(self, run: RunRecord) -> bool | None:
        """Whether the run may be claimed: its user still owns the model run it names, and its record still exists.

        A prediction deleted while it waited has no record; its run is stopped, not handed to a machine. None: it could not be checked.
        """
        allowed = await machine_runs.claim_allowed(self._c, run)
        if allowed is not True:
            return allowed
        blob = self._c.blob_client
        if blob is None:
            return None
        try:
            record = await asyncio.to_thread(store.read_record, blob, self._container_name, run.job_id, run.attempt_id)
        except Exception:  # noqa: BLE001
            logger.warning("Prediction %s: record not read at claim", run.attempt_id, exc_info=True)
            return None
        return record is not None and record["userId"] == run.user_id

    # -- the end of a run ------------------------------------------------------------------------------------------

    async def on_run_ended(self, run: Any) -> None:
        """A prediction's run ended: delete the uploaded picture, sweep what no record owns, audit, notify (fixed words only).

        A run that ends after its model, job or video was deleted has no record: its folder, picture and marker are removed here, so a
        worker that finishes late leaves nothing behind. A cancelled run tells nobody (the person asked for it).
        """
        state, reason = store.run_outcome(run)
        if state not in ("COMPLETED", "FAILED", "CANCELLED") or not store.is_prediction_id(str(run.attempt_id)):
            return
        blob = self._c.blob_client
        if blob is None:
            return
        container, job_id, prediction_id = self._container_name, run.job_id, str(run.attempt_id)
        record = await asyncio.to_thread(store.read_record, blob, container, job_id, prediction_id)
        if record is None:
            source_job_id = await self._source_job_of_request(run)
            await self._discard(job_id, prediction_id, source_job_id)
            return
        try:
            await asyncio.to_thread(store.delete_image, blob, container, job_id, prediction_id)
        except Exception:  # noqa: BLE001
            logger.warning("Could not delete the uploaded picture of prediction %s", prediction_id, exc_info=True)
        if state == "COMPLETED" and await self._built(record, lambda d: True) is None:
            state, reason = "FAILED", store.UNREADABLE
        audit(
            f"model_prediction.{'completed' if state == 'COMPLETED' else 'failed' if state == 'FAILED' else 'cancelled'}",
            user=run.user_id, run=record["modelRunId"], prediction=prediction_id, source=record["source"], placement="machine",
            outcome=state.lower(),
        )
        if state == "CANCELLED":
            return
        done = state == "COMPLETED"
        await self._c.services["notifications"].notify(
            int(run.user_id), type=f"model-prediction.{'completed' if done else 'failed'}",
            level="success" if done else "error", title="Model result ready" if done else "Model run failed",
            body="" if done else (reason or store.GENERIC),
            source={"jobId": run.job_id, "runId": record["modelRunId"], "predictionId": prediction_id},
            dedupe_key=f"model-prediction:{prediction_id}",
        )

    async def _source_job_of_request(self, run: Any) -> str | None:
        """The video's job named by the run's own request (its key is ``{job}/{file}``), for a marker whose record is gone."""
        try:
            request = await self._runs().read_request(run)
        except Exception:  # noqa: BLE001
            return None
        video = request.get("source_video") if isinstance(request, dict) else None
        key = video.get("key") if isinstance(video, dict) else None
        if not isinstance(key, str) or "/" not in key:
            return None
        candidate = key.split("/", 1)[0]
        return candidate if store.is_job_id(candidate) else None

    # -- deletion --------------------------------------------------------------------------------------------------

    async def delete(self, run_id: str, job_id: str, prediction_id: str, user_id: int) -> None:
        """Stop the run when it is active, then remove the record, the picture, the results and the marker. 503 when a file stays."""
        record = await self._record(run_id, job_id, prediction_id, check_source=False)
        orphaned = await self._remove_all(job_id, [record])
        if orphaned:
            raise HTTPException(status_code=503, detail="The result could not be removed. Try again.")
        audit("model_prediction.deleted", user=user_id, run=run_id, prediction=prediction_id, source=record["source"], outcome="deleted")

    async def remove_for_model(self, run_id: str, job_id: str) -> list[str]:
        """Every prediction of a model that is being deleted. Returns what could not be removed."""
        blob = self._c.blob_client
        if blob is None:
            return []
        try:
            records = [r for r in await asyncio.to_thread(store.read_records, blob, self._container_name, job_id, None) if r["modelRunId"] == run_id]
        except Exception:  # noqa: BLE001
            logger.warning("Predictions of job %s not listed", job_id, exc_info=True)
            return [f"{self._container_name}/predictions/{job_id}/"]
        return await self._remove_all(job_id, records)

    async def remove_for_job(self, job_id: str) -> list[str]:
        """Every prediction whose model was trained from this job (the job is deleted with nothing kept), and the folder itself."""
        blob = self._c.blob_client
        if blob is None:
            return []
        try:
            records = await asyncio.to_thread(store.read_records, blob, self._container_name, job_id, None)
        except Exception:  # noqa: BLE001
            logger.warning("Predictions of job %s not listed", job_id, exc_info=True)
            records = []
        orphaned = await self._remove_all(job_id, records)
        try:
            await asyncio.to_thread(store.delete_all_for_job, blob, self._container_name, job_id)
        except Exception:  # noqa: BLE001
            logger.warning("Failed to delete the prediction folder of job %s", job_id, exc_info=True)
            orphaned.append(f"{self._container_name}/predictions/{job_id}/")
        return orphaned

    async def remove_for_source(self, source_job_id: str) -> list[str]:
        """Every prediction run on this job's video (the job or its video is deleted or replaced), found through the markers."""
        blob = self._c.blob_client
        if blob is None or not store.is_job_id(str(source_job_id)):
            return []
        container = self._container_name
        try:
            found = await asyncio.to_thread(store.markers_of, blob, container, str(source_job_id))
        except Exception:  # noqa: BLE001
            logger.warning("Predictions on the video of job %s not listed", source_job_id, exc_info=True)
            return [f"{container}/prediction-sources/{source_job_id}/"]
        orphaned: list[str] = []
        by_job: dict[str, list[str]] = {}
        for job_id, prediction_id in found:
            by_job.setdefault(job_id, []).append(prediction_id)
        for job_id, ids in by_job.items():
            orphaned.extend(await self._remove_ids(job_id, ids, str(source_job_id)))
        return orphaned

    async def _remove_all(self, job_id: str, records: list[dict[str, Any]]) -> list[str]:
        sources = {r["predictionId"]: r.get("sourceJobId") for r in records}
        return await self._remove_ids(job_id, [r["predictionId"] for r in records], None, sources)

    async def _remove_ids(
        self, job_id: str, ids: list[str], source_job_id: str | None, sources: dict[str, str | None] | None = None,
    ) -> list[str]:
        """Stop the runs, then delete each prediction's folder, picture, marker and record (the record last, so a failure is retried)."""
        blob, container = self._blob(), self._container_name
        runs = self._c.services.get("runs")
        if runs is not None and ids:
            await machine_runs.stop(runs, job_id, ids, wait_seconds=CANCEL_WAIT_SECONDS, poll_seconds=CANCEL_POLL_SECONDS)
        orphaned: list[str] = []
        for prediction_id in ids:
            marker_job = (sources or {}).get(prediction_id) or source_job_id
            steps: list[Callable[[], Any]] = [
                partial(store.delete_prefix, blob, container, job_id, prediction_id),
                partial(store.delete_image, blob, container, job_id, prediction_id),
            ]
            if marker_job:
                steps.append(partial(store.delete_marker, blob, container, marker_job, job_id, prediction_id))
            clean = True
            for step in steps:
                try:
                    await asyncio.to_thread(step)
                except Exception:  # noqa: BLE001
                    logger.warning("Failed to delete a file of prediction %s", prediction_id, exc_info=True)
                    clean = False
            if not clean:
                # The record stays, so the result is still listed and the delete can be tried again.
                orphaned.append(f"{container}/{keys.prediction_prefix(job_id, prediction_id)}")
                continue
            try:
                await asyncio.to_thread(store.delete_record_strict, blob, container, job_id, prediction_id)
            except Exception:  # noqa: BLE001
                logger.warning("Failed to delete the record of prediction %s", prediction_id, exc_info=True)
                orphaned.append(f"{container}/{keys.prediction_record_key(job_id, prediction_id)}")
        self._listed.pop(job_id, None)
        return orphaned


def service_for(container: Any, package: Any = None) -> PredictionService:
    """The container's prediction service, made on first use together with the package service it shares its hash with."""
    service = container.services.get("model_prediction")
    if service is None:
        if package is None:
            package = container.services.get("model_package")
            if package is None:
                from occiplab_api.services.model_package import PackageService

                package = container.services["model_package"] = PackageService(container)
        service = container.services["model_prediction"] = PredictionService(container, package)
    return service


__all__ = ["PredictionNotFound", "PredictionService", "service_for"]
