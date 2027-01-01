"""The dataset-health check of a published version: starting it, reading its state and report, and cleaning up after it.

A check is one ``dataset.health`` run (media worker, CPU) that reads the frozen version and writes one document,
``{job}/analysis/{version}/health.json``, outside the version's own folder. The attempt id is ``hc_<version hex>_<6 hex>``, so the
newest run of a version is found with one partition query of the job's runs. The request carries ids only: the worker takes its
containers from its own settings and derives every key with core, so nothing in a request names a container, key or path.

The document is written by a worker, so it is untrusted input: its size is checked before it is read (at most
``HEALTH_DOCUMENT_MAX_BYTES``), core's ``parse_health_document`` validates it, and it must name the job and version being read.
"""

from __future__ import annotations

import asyncio
import logging
import secrets
from datetime import datetime
from typing import Any, Final

from cvf_core.blob import keys
from cvf_core.domain.dataset_health import HEALTH_DOCUMENT_MAX_BYTES, HealthDocument, parse_health_document
from cvf_core.domain.state_machine import TERMINAL, RunState
from cvf_core.queue.messages import JobKind
from cvf_core.settings.tunables import get_tunables
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.dispatch.service import RunConflict, RunLimitReached

logger = logging.getLogger(__name__)

ATTEMPT_PREFIX: Final = "hc_"
UNREADABLE: Final = "The health report could not be read. Check again."
RUN_FAILED: Final = "The health check could not be completed. Check again."
_MAX_ERROR_CHARS = 300  # of a worker's text that is logged

# The overall percent of each stage the worker reports (the shared bands of ``progress`` put the long decode in the 0-5 band).
_BANDS: Final = {"preparing": (0.0, 10.0), "checking": (10.0, 30.0), "extracting": (30.0, 95.0), "saving": (95.0, 100.0)}
_ACTIVE = frozenset({RunState.STARTING, RunState.RUNNING, RunState.FINALIZING, RunState.CANCELLING})


class HealthRefused(Exception):
    """A start that was refused: ``status`` is the HTTP status (409 or 429), ``detail`` a sentence safe to show."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _hex(version_id: str) -> str:
    return version_id.removeprefix("dsv_")


def attempt_version_id(attempt_id: str) -> str | None:
    """The version id a health attempt id names, or None when it is not one."""
    if not attempt_id.startswith(ATTEMPT_PREFIX):
        return None
    head, _, tail = attempt_id[len(ATTEMPT_PREFIX):].partition("_")
    if len(head) != 12 or len(tail) != 6:
        return None
    version_id = f"dsv_{head}"
    try:
        keys.version_analysis_prefix("job", version_id)
    except ValueError:
        return None
    return version_id


def _percent(run: RunRecord) -> float:
    if run.state is RunState.COMPLETED:
        return 100.0
    if run.state not in _ACTIVE:
        return 0.0
    low, high = _BANDS.get((run.stage or "").strip().lower(), (0.0, 10.0))
    local = min(max(0.0, float(run.progress or 0.0)), 100.0)
    return round(low + (high - low) * (local / 100.0), 1)


class HealthService:
    def __init__(self, container: Any) -> None:
        self._c = container

    # -- accessors ----------------------------------------------------------

    @property
    def _runs(self):
        return self._c.services["runs"]

    @property
    def _blob(self):
        return self._c.blob_client

    @property
    def _version_container(self) -> str:
        return self._c.settings.blob.dataset_version_container

    async def _runs_of(self, job_id: str, version_id: str) -> list[RunRecord]:
        """The health runs of one version, oldest first."""
        prefix = f"{ATTEMPT_PREFIX}{_hex(version_id)}_"
        runs = [
            r for r in await self._runs.list_for_job(job_id)
            if r.kind is JobKind.DATASET_HEALTH and r.attempt_id.startswith(prefix)
        ]
        return sorted(runs, key=lambda r: (_iso(r.queued_at) or "", r.attempt_id))

    # -- the report ----------------------------------------------------------

    async def _load_report(self, job_id: str, version_id: str) -> tuple[HealthDocument | None, str]:
        """``(document, found)``: the validated document and how the look-up went.

        ``found`` is ``"absent"`` (no blob), ``"present"`` (a blob: the document is valid, or it is oversized, not valid or names
        another job or version and the document is ``None``) or ``"unavailable"`` (storage failed, so nothing is known).
        The size is read first; at most ``HEALTH_DOCUMENT_MAX_BYTES + 1`` bytes are ever downloaded.
        """
        if self._blob is None:
            return None, "absent"
        key = keys.version_health_key(job_id, version_id)
        try:
            size = await asyncio.to_thread(self._blob.get_size, self._version_container, key)
            if size is None:
                return None, "absent"
            if size > HEALTH_DOCUMENT_MAX_BYTES:
                logger.warning("The health document of version %s is %d bytes, over the cap", version_id, size)
                return None, "present"
            data = await asyncio.to_thread(
                self._blob.download_range, self._version_container, key, 0, HEALTH_DOCUMENT_MAX_BYTES + 1,
            )
            return parse_health_document(data, job_id, version_id), "present"
        except ValueError as exc:
            logger.warning("The health document of version %s is not valid: %s", version_id, exc)
            return None, "present"
        except FileNotFoundError:  # removed between the size and the read
            return None, "absent"
        except Exception:  # noqa: BLE001 - a storage hiccup reads as an unreadable report, never as an error page
            logger.warning("Could not read the health document of version %s", version_id, exc_info=True)
            return None, "unavailable"

    async def saved_summary(self, job_id: str, version_id: str) -> dict[str, Any] | None:
        """The saved health document of a version as a small summary (``state``, ``headline``, ``warnings``), or None when
        there is no valid saved document. Reads only the saved document: it never looks at run rows and never starts a check."""
        document, _found = await self._load_report(job_id, version_id)
        if document is None:
            return None
        headline = document.headline
        return {
            "state": "ready",
            "headline": None if headline is None else {
                "title": headline.title, "text": headline.text, "nextStep": headline.nextStep,
            },
            "warnings": document.summary.warnings,
        }

    @staticmethod
    def _view(state: str, run: RunRecord | None = None, *, error: str | None = None,
              report: HealthDocument | None = None) -> dict[str, Any]:
        return {
            "state": state, "percent": 100.0 if state == "ready" else (_percent(run) if run is not None and state == "running" else 0.0),
            "error": error, "startedAt": _iso(run.started_at) if run else None,
            "finishedAt": _iso(run.finished_at) if run else None, "report": report,
        }

    async def read(self, job_id: str, version: dict[str, Any]) -> dict[str, Any]:
        """The state of a version's check and, once it is ready, its validated report. Never raises for a bad document."""
        version_id = version["versionId"]
        keys.version_analysis_prefix(job_id, version_id)  # ValueError for an id that is not a version id
        runs = await self._runs_of(job_id, version_id)
        run = runs[-1] if runs else None
        if run is not None and run.state is RunState.QUEUED:
            return self._view("queued", run)
        if run is not None and run.state in _ACTIVE:
            return self._view("running", run)
        if run is not None and run.state is RunState.FAILED:
            # The worker's text may carry paths or internals: it goes to the log, the client gets one fixed sentence.
            logger.info("Health check %s failed: %s", run.attempt_id, (run.error or "")[:_MAX_ERROR_CHARS])
            return self._view("failed", run, error=RUN_FAILED)
        # No run, a finished one, or a cancelled one: the document decides (it can outlive its run rows).
        report, present = await self._load_report(job_id, version_id)
        if report is not None:
            return self._view("ready", run, report=report)
        if present != "absent" or (run is not None and run.state is RunState.COMPLETED):
            return self._view("failed", run, error=UNREADABLE)
        return self._view("none", run if run is not None and run.state not in TERMINAL else None)

    # -- start ---------------------------------------------------------------

    async def start(self, job_id: str, version: dict[str, Any], user_id: int, automatic: bool = False) -> dict[str, Any] | None:
        """Queue the check of a ready version and return its state.

        Raises :class:`HealthRefused` (409 or 429) when it must not start. With ``automatic`` every refusal and every failure
        is logged and ``None`` is returned: an automatic start never gets in the way of what called it.
        """
        try:
            await self._start(job_id, version, user_id)
        except HealthRefused as exc:
            if not automatic:
                raise
            logger.info("Health check of version %s not started: %s", version.get("versionId"), exc.detail)
            return None
        except Exception:
            if not automatic:
                raise
            logger.warning("Health check of version %s could not be started", version.get("versionId"), exc_info=True)
            return None
        return await self.read(job_id, version)

    async def _start(self, job_id: str, version: dict[str, Any], user_id: int) -> None:
        tunables = get_tunables()
        version_id = version["versionId"]
        keys.version_analysis_prefix(job_id, version_id)  # the ids are checked by core before anything is built from them
        if version.get("state") != "ready":
            raise HealthRefused(409, "That version is not ready yet.")
        job_runs = await self._runs.list_for_job(job_id)
        if any(r.kind is JobKind.DATASET_HEALTH and r.state not in TERMINAL for r in job_runs):
            raise HealthRefused(409, "A health check is already in progress for this version's job.")
        report, found = await self._load_report(job_id, version_id)
        if report is not None:
            raise HealthRefused(409, "This version is already checked.")
        if found == "unavailable":
            # Whether a report exists is not known: queueing a run could repeat work that is done.
            raise HealthRefused(409, "The state of this version's check could not be read just now. Try again shortly.")
        failed = sum(1 for r in await self._runs_of(job_id, version_id) if r.state is RunState.FAILED)
        if failed >= tunables.health_max_failed_per_version:
            raise HealthRefused(409, "This version could not be checked. Contact support if it keeps failing.")
        limit = tunables.health_max_active_per_user
        if limit > 0:
            active = sum(1 for r in await self._runs.list_active_runs(user_id) if r.kind is JobKind.DATASET_HEALTH)
            if active >= limit:
                raise HealthRefused(429, "You already have health checks in progress. Wait for one to finish.")

        job = await self._c.services["job"].get_job(job_id)
        kept = version.get("videoKey")
        if kept:
            source, video_file = "kept", str(kept).rsplit("/", 1)[-1]
        elif job is not None and job.video_file:
            source, video_file = "job", job.video_file
        else:
            raise HealthRefused(409, "The video of this version is no longer available.")
        owner_id = int(job.user_id or 0) if job is not None else user_id
        payload = {
            "job_id": job_id, "version_id": version_id, "tenant_id": str(owner_id) if owner_id else None,
            "video_source": source, "video_file": video_file, "video_etag": version.get("videoEtag") or None,
        }
        attempt_id = f"{ATTEMPT_PREFIX}{_hex(version_id)}_{secrets.token_hex(3)}"
        try:
            await self._runs.start_run(job_id, JobKind.DATASET_HEALTH, user_id, payload, attempt_id=attempt_id)
        except RunLimitReached as exc:
            raise HealthRefused(429, str(exc)) from exc
        except RunConflict as exc:
            raise HealthRefused(409, "A health check is already in progress for this version's job.") from exc

    # -- cleanup -------------------------------------------------------------

    async def discard(self, job_id: str, version_id: str) -> None:
        """Remove a version's analysis files. Never raises: the delete or the failed publish that calls it must go on."""
        if self._blob is None:
            return
        try:
            prefix = keys.version_analysis_prefix(job_id, version_id)
            await asyncio.to_thread(self._blob.delete_prefix, self._version_container, prefix)
        except Exception:  # noqa: BLE001
            logger.warning("Could not remove the analysis files of version %s", version_id, exc_info=True)

    async def cancel_active(self, job_id: str, version_id: str) -> None:
        """Ask the version's queued or running health check to stop (a version is being deleted). Never raises."""
        try:
            for run in await self._runs_of(job_id, version_id):
                if run.state not in TERMINAL:
                    await self._runs.request_cancel(job_id, run.attempt_id)
        except Exception:  # noqa: BLE001
            logger.warning("Could not cancel the health check of version %s", version_id, exc_info=True)

    def register_run_observer(self) -> None:
        """Watch every run that ends (see :meth:`on_run_ended`)."""
        self._runs.add_observer(self.on_run_ended)

    async def on_run_ended(self, run: RunRecord) -> None:
        """Run observer: a health run that ended after its version was deleted leaves no analysis blob behind."""
        if run.kind is not JobKind.DATASET_HEALTH:
            return
        version_id = attempt_version_id(run.attempt_id)
        if version_id is None:
            return
        try:
            row = await self._c.services["versions"].get(run.job_id, version_id)
        except Exception:  # noqa: BLE001 - when the row cannot be read, keep the files
            logger.warning("Could not look up version %s after its health check ended", version_id, exc_info=True)
            return
        if row is None:
            await self.discard(run.job_id, version_id)
