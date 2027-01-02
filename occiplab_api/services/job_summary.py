"""JobSummaryService: the step each job has reached, kept on the job row so the job list needs no blob read.

The job page derives a job's ``workflow`` from its objects, its quality check, its versions and whether the draft changed since the
newest one (an object query and three blob reads). That is too much for a list of cards, so the result is saved once, as additive
columns of the job's own row: ``step``, ``flaggedPending`` and the newest ready version with its dataset and ``changedSince``.

The ONE function that builds it is :func:`summarise`, from the same :class:`WorkflowFacts` and :func:`derive_workflow` the page uses, so
the card and the page cannot disagree. It runs (``refresh``) after every write that can change it - objects and their states,
tracking, the quality check and the reviewer's decisions and overrides, publishing and deleting a version, deleting a dataset, and any
change of the job's own status, draft flag or video - and whenever the job page is read. A row that has none yet is filled when the
list is first read, at most ``FILL_PER_READ`` a time and once per job. Nothing is moved or deleted; an older API ignores the columns.

The dataset's name is not stored: the list looks it up among the caller's own datasets, so a dataset of somebody else can never show.
A refresh never raises: a summary that could not be built is simply left as it was.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from cvf_core.domain.models import TrackingJob
from occiplab_api.config.container import Container
from occiplab_api.workflow import WorkflowFacts, derive_step, derive_workflow

logger = logging.getLogger(__name__)

FILL_PER_READ = 16


def workflow_facts(job: TrackingJob, objects: list[Any], entry: dict[str, Any] | None, versions: list[dict[str, Any]],
                   changed: bool, training_statuses: tuple[str, ...] = ()) -> WorkflowFacts:
    """What the derivation looks at, from what was read about the job: the page and the summary both build it here."""
    issues = (entry or {}).get("issues") or []
    return WorkflowFacts(
        has_video=bool(job.video_file),
        object_states=tuple(o.track_state for o in objects),
        job_status=job.status.value,
        is_draft=bool(job.draft),
        quality_checked=entry is not None,
        flagged_pending=sum(1 for i in issues if i.get("status", "pending") == "pending"),
        version_count=sum(1 for v in versions if v["state"] == "ready"),
        draft_changed_since_version=changed,
        training_statuses=training_statuses,
    )


def summarise(job: TrackingJob, facts: WorkflowFacts, workflow: dict[str, Any], versions: list[dict[str, Any]],
              changed: bool) -> dict[str, Any]:
    """The card summary of a job: its step, the flagged frames still pending, and its newest ready version."""
    latest = next((v for v in versions if v["state"] == "ready"), None)
    return {
        "step": derive_step(workflow, facts.has_video),
        "flaggedPending": facts.flagged_pending,
        "latestVersionId": latest["versionId"] if latest else "",
        "latestVersionNumber": latest["number"] if latest else 0,
        "latestVersionName": latest["name"] if latest else "",
        "latestDatasetId": (latest.get("datasetId") or "") if latest else "",
        "changedSince": bool(latest) and changed,
        "summaryBasis": f"{job.status.value}|{int(bool(job.draft))}|{int(bool(job.video_file))}",
    }


class JobSummaryService:
    def __init__(self, container: Container) -> None:
        self._c = container
        self._locks: dict[str, asyncio.Lock] = {}
        self._filled: set[str] = set()

    def _lock(self, job_id: str) -> asyncio.Lock:
        return self._locks.setdefault(job_id, asyncio.Lock())

    async def refresh(self, job_id: str) -> dict[str, Any] | None:
        """Read what the step depends on, work it out and save it on the job row. Never raises; ``None`` when it could not be done."""
        try:
            async with self._lock(job_id):
                services = self._c.services
                jobs = services["job"]
                job = await jobs.get_job(job_id)
                if job is None:
                    return None
                objects = await services["objects"].list(job_id)
                entry = await services["quality"].get_reannotation(job_id)
                versions_service = services["versions"]
                versions = await versions_service.list(job_id)
                changed = await versions_service.draft_changed_since(job_id) if any(v["state"] == "ready" for v in versions) else False
                return await self._save(job, workflow_facts(job, objects, entry, versions, changed), versions, changed)
        except Exception:  # noqa: BLE001 - a summary problem must never fail the write that asked for it
            logger.warning("Could not refresh the summary of job %s", job_id, exc_info=True)
            return None

    async def remember(self, job: TrackingJob, facts: WorkflowFacts, workflow: dict[str, Any], versions: list[dict[str, Any]],
                       changed: bool) -> None:
        """Save the summary from what the job page has just read (no extra read). Never raises."""
        try:
            summary = summarise(job, facts, workflow, versions, changed)
            stored = self._c.services["job"].summary(job.job_id)
            if stored != summary:
                await self._c.services["job"].save_summary(job.job_id, summary)
        except Exception:  # noqa: BLE001
            logger.warning("Could not save the summary of job %s", job.job_id, exc_info=True)

    async def _save(self, job: TrackingJob, facts: WorkflowFacts, versions: list[dict[str, Any]], changed: bool) -> dict[str, Any] | None:
        summary = summarise(job, facts, derive_workflow(facts), versions, changed)
        jobs = self._c.services["job"]
        if jobs.summary(job.job_id) != summary and not await jobs.save_summary(job.job_id, summary):
            return None
        return summary

    async def fill(self, jobs: list[TrackingJob], limit: int = FILL_PER_READ) -> None:
        """Give the jobs of a list that have no summary one: at most ``limit`` a call, and each job only once."""
        service = self._c.services["job"]
        missing = [j for j in jobs if service.summary(j.job_id) is None and j.job_id not in self._filled]
        for job in missing[:limit]:
            self._filled.add(job.job_id)
            await self.refresh(job.job_id)

    async def refresh_many(self, job_ids: list[str]) -> None:
        for job_id in dict.fromkeys(job_ids):
            await self.refresh(job_id)


def summaries_of(container: Container) -> JobSummaryService | None:
    return container.services.get("job_summary")


__all__ = ["JobSummaryService", "FILL_PER_READ", "summarise", "workflow_facts", "summaries_of"]
