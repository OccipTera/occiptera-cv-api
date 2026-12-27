"""Model exports of a completed training run: start, list, sign a download, and list the good ones in the served model.json.

The trust rules, in one place:

* Every field of the request document the worker receives is derived here from the run row, the training contract and the
  dispatch row; only the format comes from the caller, and only if the family lists it.
* Placement is copied from the training run: a run trained on a machine is exported on a machine, never in the cloud (cloud
  code never unpickles weights a machine could have rewritten).
* A worker's result is parsed by :func:`occiplab_api.model_exports.parse_result`; anything else reads as a failed export.
  Failure texts are mapped to a closed set. The size and SHA-256 served are the API's own (the bounded hash of the blob in
  storage); a difference from the worker's values is ``mismatch`` and hides the download.
* Nothing a worker wrote is returned to a client or put in a notification.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException

from cvf_core.blob import keys
from cvf_core.blob.client import BlobStorageError
from cvf_core.domain.catalog import load_catalog
from cvf_core.domain.model_package import (
    EXPORT_ID,
    MAX_EXPORTS,
    PACKAGE_DIR,
    WEIGHTS_BLOB,
    ExportEntry,
    export_download_filename,
    export_name,
)
from cvf_core.domain.state_machine import TERMINAL, InvalidTransition, RunState
from cvf_core.domain.training_contract import EXPORT_FORMATS, ExportFormat, load_training_contract
from cvf_core.queue.messages import JobKind
from cvf_core.settings.tunables import get_tunables
from occiplab_api import model_exports as store
from occiplab_api.audit import audit
from occiplab_api.compute.placement import MACHINE, Placement, PlacementNotAllowed
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.dispatch.service import RunConflict, RunLimitReached, RunNotFound
from occiplab_api.model_visibility import is_published
from occiplab_api.services.model_package import PackageStorageError, _image_size, _text

logger = logging.getLogger(__name__)

TOO_MANY_TODAY = "You have started the most exports allowed for today. Try again tomorrow."
ALREADY_RUNNING = "An export is already running."
NO_MODEL = "This run has no trained model to export."
NOT_EXPORTABLE = "This model family cannot be exported to ONNX."
NO_MACHINE = (
    "None of your machines can export this model. Exports of models trained on your machines need a Windows machine "
    "with the connector."
)
BUSY = "Try again in a moment."
PLACEMENT_UNKNOWN = "Where this run was trained could not be determined, so it cannot be exported."
TOO_MANY_EXPORTS = "This run already has too many exports."


class ExportNotFound(LookupError):
    """No such export on this run (404)."""


class ModelExportService:
    def __init__(self, container: Any, package: Any) -> None:
        self._c = container
        self._package = package
        self._starting: dict[int, asyncio.Lock] = {}

    # -- what the server holds -----------------------------------------------------------------------------------

    @property
    def _container_name(self) -> str:
        return str(self._c.settings.blob.training_container)

    def _blob(self):
        blob = self._c.blob_client
        if blob is None:
            raise HTTPException(status_code=503, detail="Blob storage is unavailable")
        return blob

    async def _run(self, run_id: str) -> dict[str, Any] | None:
        """The training run row when it is COMPLETED with the model path this API would have recorded, else None."""
        try:
            row = await self._c.services["training"].run_row(run_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Run %s could not be read (%s)", run_id, type(exc).__name__)
            raise PackageStorageError from None
        if row is None or str(row.get("status", "")).upper() != "COMPLETED" or not is_published(row):
            return None
        if row.get("modelPath") != f"blob://{self._container_name}/{keys.training_key(run_id, WEIGHTS_BLOB)}":
            return None
        return row

    @staticmethod
    def _family(row: dict[str, Any]):
        raw = row.get("settings")
        settings: dict[str, Any] = raw if isinstance(raw, dict) else {}
        family_id = _text(settings.get("family"))
        contract = load_training_contract()
        if not family_id:
            model = load_catalog().training_model(row.get("modelId"))
            family_id = model.family if model else contract.families[0].id
        return contract.family(family_id), family_id, settings

    async def _training_dispatch(self, row: dict[str, Any], run_id: str, *, strict: bool) -> RunRecord | None:
        """The training run's dispatch row: where it was placed.

        ``strict`` (a start) fails closed: no dispatch service, no job id, a missing row or an unreadable one is a refusal, never
        a guess of "cloud". Without it (a listing) a row that cannot be read answers None.
        """
        runs = self._c.services.get("runs")
        job_id = _text(row.get("annotationJobId"))
        if runs is None or not job_id:
            if strict:
                raise HTTPException(status_code=409 if runs is not None else 503, detail=PLACEMENT_UNKNOWN)
            return None
        try:
            return await runs.get(job_id, run_id)
        except RunNotFound:
            if strict:
                raise HTTPException(status_code=409, detail=PLACEMENT_UNKNOWN) from None
            return None
        except Exception as exc:  # noqa: BLE001
            logger.warning("Run %s: dispatch row not read (%s)", run_id, type(exc).__name__)
            if strict:
                raise HTTPException(status_code=503, detail=BUSY) from None
            return None

    # -- starting ------------------------------------------------------------------------------------------------

    async def start(self, run_id: str, user: Any, fmt: str) -> tuple[dict[str, Any], bool]:
        """Start an export of ``run_id`` in ``fmt``: ``(the export's view, created)``.

        ``created`` is False when a completed export of the same weights already exists (nothing is queued then).
        """
        if fmt not in EXPORT_FORMATS:
            raise HTTPException(status_code=422, detail="Unknown export format.")
        row = await self._run(run_id)
        if row is None:
            raise HTTPException(status_code=409, detail=NO_MODEL)
        family, family_id, settings = self._family(row)
        entry = next((e for e in (family.exports if family else ()) if e.format == fmt), None)
        if entry is None:
            raise HTTPException(status_code=409, detail=NOT_EXPORTABLE)
        user_id = int(user.user_id)

        state = await self._package.weights_state(run_id, str(user_id))
        if state is None:
            raise HTTPException(status_code=409, detail=NO_MODEL)
        _, weights_sha, checksum = state
        if checksum == "mismatch":
            raise HTTPException(
                status_code=409,
                detail="The weights no longer match the checksum recorded at the end of training, so they cannot be exported.",
            )
        if checksum == "unavailable" or weights_sha is None:
            raise HTTPException(status_code=503, detail=BUSY)

        blob = self._blob()
        container = self._container_name
        if await asyncio.to_thread(store.count_records, blob, container, run_id) >= store.MAX_RECORDS_PER_RUN:
            raise HTTPException(status_code=409, detail=TOO_MANY_EXPORTS)
        records = await asyncio.to_thread(store.read_records, blob, container, run_id)
        # A completed export of these very weights is the answer: nothing to queue.
        for record in records:
            if record["format"] != fmt or record["weightsSha256"] != weights_sha:
                continue
            view = await self._view(row, run_id, record, str(user_id))
            if view is not None and view["state"] == "COMPLETED" and view["checksum"] == "verified":
                return view, False

        lock = self._starting.setdefault(user_id, asyncio.Lock())
        async with lock:
            export_id = await self._start_locked(row, run_id, user_id, fmt, entry, family_id, settings, weights_sha)
        started = await asyncio.to_thread(store.read_record, blob, container, run_id, export_id)
        started_view = await self._view(row, run_id, started, str(user_id)) if started else None
        if started_view is None:
            raise HTTPException(status_code=404, detail="Export not found.")
        return started_view, True

    async def _start_locked(
        self, row: dict[str, Any], run_id: str, user_id: int, fmt: str, entry: ExportFormat, family_id: str,
        settings: dict[str, Any], weights_sha: str,
    ) -> str:
        runs = self._c.services.get("runs")
        if runs is None:
            raise HTTPException(status_code=503, detail="Work dispatch is not configured.")
        # One active export per user, across every job. An export stuck in the line for too long is stopped first, so it neither
        # counts here nor holds a cloud-run slot.
        active = [r for r in await runs.list_active_runs(user_id) if r.kind is JobKind.MODEL_EXPORT]
        if [r for r in active if not await self._expire(r)]:
            raise HTTPException(status_code=409, detail=ALREADY_RUNNING)

        trained = await self._training_dispatch(row, run_id, strict=True)
        on_machine = bool(trained is not None and trained.on_machine)
        blob = self._blob()
        container = self._container_name
        placement = Placement()
        if on_machine:
            assert trained is not None
            placement = await self._machine_placement(trained, user_id)
        else:
            limit = int(get_tunables().model_export_daily_cloud_limit)
            if await asyncio.to_thread(store.count_cloud_today, blob, container, user_id) >= limit:
                raise HTTPException(status_code=429, detail=TOO_MANY_TODAY)

        export_id = store.new_export_id()
        extension = entry.extension
        payload = {
            "training_run_id": run_id,
            "export_id": export_id,
            "family": family_id,
            "format": fmt,
            "base_model": _text(row.get("modelId")),
            "image_size": _image_size(settings, load_catalog().training_model(row.get("modelId"))),
            "weights_key": keys.training_key(run_id, WEIGHTS_BLOB),
            "weights_sha256": weights_sha,
            "export_key": keys.package_key(run_id, export_name(export_id, extension)),
            "weights_origin": "machine" if on_machine else "cloud",
            "artifact_container": container,
        }
        job_id = _text(row.get("annotationJobId"))
        record = {
            "exportId": export_id, "runId": run_id, "jobId": job_id, "userId": user_id, "format": fmt,
            "placement": "machine" if on_machine else "cloud", "weightsSha256": weights_sha,
            "createdAt": store.now_iso(),
        }
        await asyncio.to_thread(store.write_record, blob, container, record)
        if not on_machine:
            await asyncio.to_thread(store.mark_cloud_start, blob, container, user_id, export_id)

        async def undo() -> None:
            await asyncio.to_thread(store.delete_record, blob, container, run_id, export_id)
            if not on_machine:
                await asyncio.to_thread(store.unmark_cloud_start, blob, container, user_id, export_id)

        try:
            await runs.start_run(
                job_id, JobKind.MODEL_EXPORT, user_id, payload, attempt_id=export_id,
                placement=placement if on_machine else None,
            )
        except RunLimitReached as exc:
            await undo()
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except RunConflict as exc:
            await undo()
            raise HTTPException(status_code=409, detail=ALREADY_RUNNING) from exc
        except PlacementNotAllowed as exc:
            await undo()
            raise HTTPException(status_code=409, detail=NO_MACHINE) from exc
        except BaseException:
            # Anything else (a cancelled request, a storage error) may have left the run row behind: stop it, then undo.
            try:
                await asyncio.shield(runs.request_cancel(job_id, export_id, force=True))
            except BaseException:  # noqa: BLE001 - there may be no row to stop; the undo below must still run
                pass
            finally:
                await asyncio.shield(undo())
            raise
        audit(
            "model_export.started", user=user_id, run=run_id, export=export_id, format=fmt,
            placement=record["placement"], outcome="queued",
        )
        return export_id

    async def _machine_placement(self, trained: RunRecord, user_id: int) -> Placement:
        """The training run's pool, provided one of the user's machines there is allowed to take the kind."""
        compute = self._c.services.get("compute")
        if compute is None or not trained.pool_id:
            raise HTTPException(status_code=409, detail=NO_MACHINE)
        machines = [m for m in await compute.list_machines(user_id) if not m.revoked and m.pool_id == trained.pool_id]
        if not any(JobKind.MODEL_EXPORT.value in compute.allowed_kinds_for(m) for m in machines):
            raise HTTPException(status_code=409, detail=NO_MACHINE)
        return Placement(MACHINE, trained.pool_id)

    async def _expire(self, run: RunRecord) -> bool:
        """Force-cancel an export that has waited in the line longer than QUEUED_EXPIRY; True when it was stopped."""
        runs = self._c.services.get("runs")
        if runs is None or run.state is not RunState.QUEUED or run.queued_at is None:
            return False
        if datetime.now(timezone.utc) - run.queued_at <= store.QUEUED_EXPIRY:
            return False
        try:
            # Cooperative: a worker that claimed it since the snapshot gets CANCELLING and stops at its next checkpoint.
            updated = await runs.request_cancel(run.job_id, run.attempt_id, force=False)
        except (RunNotFound, RunConflict, InvalidTransition):
            return False  # it ended, or cannot be cancelled from where it is now
        except Exception:  # noqa: BLE001
            logger.warning("Could not expire export %s", run.attempt_id, exc_info=True)
            return False
        if updated.state is not RunState.CANCELLED:
            return False  # a worker took it first: it is still active until it acknowledges
        logger.warning("Export %s was still queued after %s and was stopped", run.attempt_id, store.QUEUED_EXPIRY)
        return True

    # -- reading -------------------------------------------------------------------------------------------------

    async def _view(
        self, row: dict[str, Any], run_id: str, record: dict[str, Any], user_id: str,
    ) -> dict[str, Any] | None:
        """One export as the API serves it. None for a record this run's family has no format for."""
        family, _, _ = self._family(row)
        entry = next((e for e in (family.exports if family else ()) if e.format == record["format"]), None)
        if entry is None:
            return None
        export_id = record["exportId"]
        runs = self._c.services.get("runs")
        dispatch: RunRecord | None = None
        if runs is not None:
            try:
                dispatch = await runs.get(_text(row.get("annotationJobId")), export_id)
            except RunNotFound:
                dispatch = None
        view: dict[str, Any] = {
            "exportId": export_id, "format": record["format"], "state": "QUEUED", "percent": 0.0, "stage": None,
            "createdAt": record["createdAt"], "finishedAt": None, "placement": record["placement"], "error": None,
            "checksum": None, "file": None, "parity": None, "opset": None, "imageSize": None,
            "frameworkVersions": None, "downloadPath": None,
        }
        if dispatch is None:
            created = datetime.fromisoformat(record["createdAt"])
            if datetime.now(timezone.utc) - created > store.RECORD_GRACE:
                view.update(state="FAILED", error=store.GENERIC)
            return view
        expired = await self._expire(dispatch)
        if expired:
            dispatch = await runs.get(_text(row.get("annotationJobId")), export_id)
        view["placement"] = "machine" if dispatch.on_machine else "cloud"
        view["finishedAt"] = dispatch.finished_at.isoformat() if dispatch.finished_at else None
        view["stage"] = dispatch.stage if dispatch.stage in store.STAGES else None
        state = dispatch.state
        if state is RunState.COMPLETED:
            return await self._completed(view, row, run_id, dispatch, entry, user_id)
        if state is RunState.FAILED:
            view.update(state="FAILED", error=store.failure_reason(dispatch.error))
        elif state is RunState.CANCELLED:
            view.update(state="CANCELLED", error=store.EXPIRED if expired else store.STOPPED)
        elif state in (RunState.QUEUED, RunState.DRAFT, RunState.RETRYING):
            view["state"] = "QUEUED"
        else:
            view.update(state="RUNNING", percent=max(0.0, min(99.0, float(dispatch.progress))))
        return view

    async def _completed(
        self, view: dict[str, Any], row: dict[str, Any], run_id: str, dispatch: RunRecord, entry: ExportFormat,
        user_id: str,
    ) -> dict[str, Any]:
        result = store.parse_result(dispatch.result, view["exportId"], entry.format, entry.extension)
        if result is None:
            view.update(state="FAILED", error=store.UNREADABLE)
            return view
        key = keys.package_key(run_id, export_name(view["exportId"], entry.extension))
        hashed = await self._package.blob_digest(run_id, key, user_id)
        if hashed is None:
            view.update(state="FAILED", error=store.GENERIC)
            return view
        size, sha256 = hashed
        if sha256 is None:
            checksum = "unavailable"
        elif size != result.size or sha256 != result.sha256:
            checksum = "mismatch"
        else:
            checksum = "verified"
        parity = result.parity
        name = export_download_filename(_text(row.get("modelId")), run_id, entry.extension)
        view.update(
            state="COMPLETED", percent=100.0, checksum=checksum,
            file={"name": name, "size": size, "sha256": sha256},
            parity={
                "images": parity.images, "source": parity.source, "maxAbsDiff": float(parity.max_abs_diff),
                "rtol": float(parity.rtol), "atol": float(parity.atol),
            },
            opset=result.opset, imageSize=result.image_size, frameworkVersions=dict(result.framework_versions),
        )
        if checksum == "verified":
            view["downloadPath"] = f"/api/v1/training-runs/{run_id}/exports/{view['exportId']}/download"
        return view

    async def list_exports(self, run_id: str, user_id: str) -> dict[str, Any] | None:
        """``{"exports": [latest per format], "formats": [...]}`` of a completed run, or None when it has no trained model."""
        row = await self._run(run_id)
        if row is None:
            return None
        family, _, _ = self._family(row)
        trained = await self._training_dispatch(row, run_id, strict=False)
        machine_only = bool(trained is not None and trained.on_machine)
        formats = [
            {"format": e.format, "label": e.label, "extension": e.extension, "help": e.help, "machineOnly": machine_only}
            for e in (family.exports if family else ())
        ]
        if not formats or self._c.blob_client is None:
            return {"exports": [], "formats": formats}
        records = await asyncio.to_thread(store.read_records, self._c.blob_client, self._container_name, run_id)
        latest: dict[str, dict[str, Any]] = {}
        for record in records:  # newest first
            latest.setdefault(record["format"], record)
        views = [await self._view(row, run_id, record, user_id) for record in latest.values()]
        return {"exports": [v for v in views if v is not None], "formats": formats}

    async def get(self, run_id: str, export_id: str, user_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        """``(row, view)`` of one export of the run. ExportNotFound for any id that is not a record of this run."""
        row = await self._run(run_id)
        if row is None or EXPORT_ID.fullmatch(export_id) is None or self._c.blob_client is None:
            raise ExportNotFound
        record = await asyncio.to_thread(store.read_record, self._c.blob_client, self._container_name, run_id, export_id)
        view = await self._view(row, run_id, record, user_id) if record else None
        if view is None:
            raise ExportNotFound
        return row, view

    async def download_link(self, run_id: str, export_id: str, user_id: str) -> str:
        """A short-lived read link for the one blob this API derives for the export, saved as an attachment."""
        row, view = await self.get(run_id, export_id, user_id)
        if view["state"] != "COMPLETED":
            raise ExportNotFound
        if view["checksum"] == "unavailable":
            raise HTTPException(status_code=503, detail=BUSY)
        if view["checksum"] != "verified":
            raise HTTPException(status_code=409, detail="The export file does not match its checksum.")
        family, _, _ = self._family(row)
        entry = next(e for e in (family.exports if family else ()) if e.format == view["format"])
        key = keys.package_key(run_id, export_name(export_id, entry.extension))
        name = export_download_filename(_text(row.get("modelId")), run_id, entry.extension)
        blob = self._blob()
        try:
            link = await asyncio.to_thread(
                blob.generate_download_sas, self._container_name, key,
                content_disposition=f'attachment; filename="{name}"', content_type="application/octet-stream",
            )
        except BlobStorageError as exc:
            raise HTTPException(status_code=503, detail="Blob storage is unavailable") from exc
        audit("model_export.downloaded", user=user_id, run=run_id, export=export_id, format=view["format"],
              placement=view["placement"], outcome="link")
        return link

    async def manifest_entries(self, row: dict[str, Any], run_id: str, user_id: str) -> list[ExportEntry]:
        """The package entries of the run's completed exports whose file matches the API's own hash."""
        listed = await self.list_exports(run_id, user_id)
        entries: list[ExportEntry] = []
        for view in (listed or {}).get("exports", []):
            if view["state"] != "COMPLETED" or view["checksum"] != "verified":
                continue
            family, _, _ = self._family(row)
            fmt = next((e for e in (family.exports if family else ()) if e.format == view["format"]), None)
            if fmt is None:
                continue
            path = export_name(view["exportId"], fmt.extension)
            entries.append(ExportEntry(view["format"], path, PACKAGE_DIR + path, view["file"]["size"], view["file"]["sha256"]))
        return entries[:MAX_EXPORTS]

    # -- deleting a run --------------------------------------------------------------------------------------------

    async def remove_for_run(self, run_id: str, job_id: str) -> list[str]:
        """Cancel the run's active exports, then delete their records. Returns the prefixes that could not be deleted.

        A worker that is still alive when its run is cancelled may upload its file after the delete: that blob is an orphan
        the storage lifecycle cleans up. It is accepted, because the run row is gone and nothing serves it.
        """
        blob = self._c.blob_client
        if blob is None:
            return []
        container = self._container_name
        runs = self._c.services.get("runs")
        orphaned: list[str] = []
        try:
            records = await asyncio.to_thread(store.read_records, blob, container, run_id)
        except Exception:  # noqa: BLE001
            records = []
        if runs is not None:
            for record in records:
                try:
                    dispatch = await runs.get(job_id, record["exportId"])
                    if dispatch.state not in TERMINAL:
                        await runs.request_cancel(job_id, record["exportId"], force=True)
                except (RunNotFound, RunConflict):
                    continue
                except Exception:  # noqa: BLE001 - reported below by the prefix that stays, never blocks the delete
                    logger.warning("Could not cancel export %s of run %s", record["exportId"], run_id, exc_info=True)
        try:
            await asyncio.to_thread(blob.delete_prefix, container, store.export_prefix(run_id))
        except Exception:  # noqa: BLE001
            logger.warning("Failed to delete the export records of run %s", run_id, exc_info=True)
            orphaned.append(f"{container}/{store.export_prefix(run_id)}")
        return orphaned


def service_for(container: Any, package: Any = None) -> ModelExportService:
    """The container's export service, made on first use together with the package service it shares its hash with."""
    service = container.services.get("model_export")
    if service is None:
        if package is None:
            package = container.services.get("model_package")
            if package is None:
                from occiplab_api.services.model_package import PackageService

                package = container.services["model_package"] = PackageService(container)
        service = container.services["model_export"] = ModelExportService(container, package)
    return service


__all__ = ["ExportNotFound", "ModelExportService", "service_for"]
