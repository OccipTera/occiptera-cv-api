"""JobService: command + query side for tracking jobs.

The table is the source of truth. A small in-memory working set mirrors the
jobs so the hot tracking path (status/progress ticks, log curation) can update
the live object without a table round-trip on every tick; every *command*
persists the changed row, and reads fall back to the table when the working
set is cold (e.g. after a restart).

The ephemeral log history/subscribers stay in the tracking service (they are
in-memory by design, not persisted).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any

from cvf_core.blob import keys as blob_keys
from cvf_core.domain.models import (
    ObjectTrack,
    TrackingJob,
    TrackingJobStatus,
)
from occiplab_api.config.container import Container
from occiplab_api.naming import clean_name, name_from_file
from occiplab_api.storage import entities
from occiplab_api.workflow import JOB_STEPS


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _display_name(job_id: str) -> str:
    """The ``Job#<id>`` display name for numeric ids, else the raw id — the
    same shape the client's ``jobDisplayName`` produces (search parity)."""
    return f"Job#{job_id}" if job_id.isdigit() else job_id


_RUNNING_STATUSES = frozenset(
    s for s in TrackingJobStatus if s not in (TrackingJobStatus.COMPLETED, TrackingJobStatus.FAILED, TrackingJobStatus.CANCELLED)
)


def _status_variant(job: TrackingJob) -> str:
    """Map a job's raw status to the UI badge variant (the client's
    ``statusBadge`` grouping): in-flight statuses collapse to ``progress``."""
    status = job.status
    if status == TrackingJobStatus.COMPLETED:
        return "completed"
    if status == TrackingJobStatus.FAILED:
        return "failed"
    if status == TrackingJobStatus.CANCELLED:
        return "cancelled"
    return "progress"


def _recency_key(job: TrackingJob) -> str:
    """Sort key for the job lists (Issue 13): most recently ACCESSED first,
    falling back to the creation time for jobs never accessed (legacy rows
    have no ``lastAccessedAt`` column). ISO-8601 UTC strings compare
    chronologically, so a plain descending sort on this key is correct."""
    return job.last_accessed_at or job.created_at or ""


class JobService:
    def __init__(self, container: Container) -> None:
        self._c = container
        # In-memory working set: job_id -> TrackingJob. Mirrors the table for
        # the lifetime of the process; the table is authoritative on reads.
        self._jobs: dict[str, TrackingJob] = {}
        self._dataset_paths: dict[str, str | None] = {}
        # (job id, video file) pairs already looked at for a name, so a video with no readable name is not read again.
        self._name_checked: set[tuple[str, str]] = set()
        # The card summary each job row holds (its step and the latest version): job id -> summary. See ``JobSummaryService``.
        self._summaries: dict[str, dict[str, Any]] = {}
        self._loaded = False

    # -- accessors ----------------------------------------------------------

    @property
    def _job_repo(self):
        if self._c.job_repo is None:
            raise RuntimeError("job repository is not configured")
        return self._c.job_repo

    @property
    def _object_repo(self):
        if self._c.object_repo is None:
            raise RuntimeError("object repository is not configured")
        return self._c.object_repo

    @property
    def _class_repo(self):
        if self._c.class_repo is None:
            raise RuntimeError("class repository is not configured")
        return self._c.class_repo

    # -- working-set access -------------------------------------------------

    def get_live(self, job_id: str) -> TrackingJob | None:
        """Return the in-memory job if present (no table read)."""
        return self._jobs.get(job_id)

    def live_ids(self) -> list[str]:
        return list(self._jobs.keys())

    def _user_sees_job(self, job: TrackingJob, user_id: int) -> bool:
        """Ownership rule for list/stats scoping (user-scoping plan): the
        user's own jobs, plus unowned (``user_id == 0``) jobs in ``disabled``
        mode — where the dev user is the only user, so legacy/fixture rows
        stay visible instead of vanishing from the lists."""
        if job.user_id == user_id:
            return True
        if job.user_id == 0:
            return self._c.settings.auth.mode == "disabled"
        return False

    # -- names --------------------------------------------------------------

    @staticmethod
    def display_name(job: TrackingJob) -> str:
        """What people call the job: its name, else a stand-in (not stored, so it updates once a video arrives)."""
        if job.name:
            return job.name
        return f"Video {job.job_id}" if job.video_file else "Untitled job"

    async def ensure_names(self, jobs: list[TrackingJob]) -> None:
        """Give each unnamed job the name its uploaded video's file name makes.

        This runs on reads, which never write: the name is made in memory (it is saved with the job's next write) and a job
        whose video has no readable name (only a generated id) is not looked up again. Such a job shows the stand-in.
        """
        video_repo = self._c.video_repo
        if video_repo is None:
            return
        for job in jobs:
            key = (job.job_id, job.video_file)
            if job.name or not job.video_file or key in self._name_checked:
                continue
            self._name_checked.add(key)
            row = await asyncio.to_thread(video_repo.get, blob_keys.normalize_video_id(job.video_file))
            made = name_from_file((row or {}).get("displayName")) or name_from_file(job.video_file)
            if made:
                job.name = made

    async def rename(self, job_id: str, name: str) -> TrackingJob:
        """Set the job's name (already validated: 1 to 80 characters once cleaned)."""
        job = await self.get_job(job_id)
        if job is None:
            raise KeyError(job_id)
        job.name = clean_name(name)
        await self.persist(job)
        return job

    # -- queries ------------------------------------------------------------

    async def get_job(self, job_id: str) -> TrackingJob | None:
        """Return a job, reading from the table when the working set is cold
        (or the job was written to the table outside the working set)."""
        return await self._resolve_job(job_id)

    async def list_jobs(self) -> list[TrackingJob]:
        await self._ensure_loaded()
        jobs = list(self._jobs.values())
        jobs.sort(key=_recency_key, reverse=True)
        return jobs

    async def list_jobs_paged(
        self,
        page: int = 1,
        limit: int = 20,
        status: str = "all",
        search: str = "",
        user_id: int | None = None,
        step: str | None = None,
    ) -> tuple[list[TrackingJob], int, dict[str, int]]:
        """Return one page of jobs (most recently accessed first, falling
        back to created — Issue 13) + the total count AFTER filtering, for
        the paginated list endpoint.

        ``status`` is the UI badge variant (``all`` / ``draft`` / ``completed``
        / ``progress`` / ``failed`` / ``cancelled``) — the same grouping the
        client tabs use, so filtering happens server-side (Issue 9). ``search``
        is a case-insensitive substring matched against the video name, the
        job id, and the ``Job#<id>`` display name. ``user_id`` scopes the list
        to one owner (user-scoping plan); ``None`` keeps the unscoped view.
        The working set is already fully loaded in memory, so this is an
        in-memory filter + slice (a future optimization can push the filter
        into the table query for very large sets).

        ``step`` keeps the jobs at that step (``JOB_STEPS``). The third value counts every step over the jobs that match the
        search (whatever ``status`` and ``step`` say), so the counts add up to the jobs the search finds. Every job is at exactly one
        step: the one of its stored summary, or - while it has none (a few are made at each read, the newest first) - worked out
        from the job row alone.
        """
        await self._ensure_loaded()
        jobs = list(self._jobs.values())
        if user_id is not None:
            jobs = [job for job in jobs if self._user_sees_job(job, user_id)]

        query = (search or "").strip().lower()
        if query:
            jobs = [
                job
                for job in jobs
                if query in (job.video_file or "").lower()
                or query in (job.job_id or "").lower()
                or query in _display_name(job.job_id).lower()
                or query in self.display_name(job).lower()
            ]

        jobs.sort(key=_recency_key, reverse=True)
        summaries = self._c.services.get("job_summary")
        if summaries is not None:
            await summaries.fill(jobs)  # the newest first, a few at a time; the rest are counted from their row until then
        counts = dict.fromkeys(JOB_STEPS, 0)
        for job in jobs:
            counts[self.step_of(job)] += 1

        if step is not None:
            jobs = [job for job in jobs if self.step_of(job) == step]
        if status == "draft":
            jobs = [job for job in jobs if job.draft]
        elif status != "all":
            jobs = [job for job in jobs if not job.draft and _status_variant(job) == status]

        total = len(jobs)
        start = (max(1, page) - 1) * limit
        return jobs[start : start + limit], total, counts

    def step_of(self, job: TrackingJob) -> str:
        """The step a job is at: its stored summary's, else (no summary could be made) what its own row says."""
        known = self._summaries.get(job.job_id)
        if known is not None and known.get("step") in JOB_STEPS:
            return str(known["step"])
        if not job.video_file:
            return "needs_video"
        if job.status in _RUNNING_STATUSES:
            return "tracking"
        return "needs_boxes"

    async def get_stats(self, user_id: int | None = None) -> dict[str, int]:
        """Aggregate Home-page stats over the caller's jobs (Issue 9;
        user-scoping plan): the total job count, the sum of ``objects_count``
        (each object track is one labeled object), and the sum of
        ``review.totalFrames`` over jobs whose in-app dataset review is
        completed. Computed server-side so the client no longer has to pull
        the whole job list just to render three numbers. ``user_id`` scopes
        the stats to one owner; ``None`` keeps the unscoped view."""
        await self._ensure_loaded()
        jobs = list(self._jobs.values())
        if user_id is not None:
            jobs = [job for job in jobs if self._user_sees_job(job, user_id)]
        objects_labeled = 0
        frames_reviewed = 0
        # Review state lives in its own table (not on the job row), so read it
        # from there; ``job.review`` is never hydrated.
        review_repo = getattr(self._c, "review_repo", None)
        reviews: dict[str, dict[str, Any]] = {}
        if review_repo is not None:
            rows = await asyncio.to_thread(review_repo.list)
            reviews = {str(r.get("PartitionKey")): r for r in rows}
        for job in jobs:
            objects_labeled += job.objects_count or len(job.objects)
            review = reviews.get(job.job_id) or job.review
            if isinstance(review, dict) and review.get("completed"):
                frames_reviewed += int(review.get("totalFrames", 0) or 0)
        return {
            "jobs": len(jobs),
            "objectsLabeled": objects_labeled,
            "framesReviewed": frames_reviewed,
        }

    def list_jobs_sync(self) -> list[TrackingJob]:
        """Table-backed job list for sync callers (no event loop).

        Loads the working set from the table when cold, then returns the
        loaded jobs. Unlike the in-process ``live_ids()``/``get_live()``
        accessors, this is correct immediately after a restart (the working
        set is cold until a request warms it) — so read paths that must see
        every job should use this (or the async ``list_jobs``) rather than
        the raw working-set accessors.
        """
        if not self._loaded:
            self._load_from_table()
            self._loaded = True
        jobs = list(self._jobs.values())
        jobs.sort(key=_recency_key, reverse=True)
        return jobs

    async def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        await asyncio.to_thread(self._load_from_table)
        self._loaded = True

    def _load_from_table(self) -> None:
        for entity in self._job_repo.list():
            try:
                job = entities.job_from_entity(entity)
            except Exception:  # noqa: BLE001 - skip a corrupt row, keep the rest
                continue
            job.objects_count = entities.job_objects_count_from_entity(entity)
            self._jobs[job.job_id] = job
            self._dataset_paths[job.job_id] = entities.dataset_path_from_entity(entity)
            self._remember_summary(job.job_id, entity)

    def _remember_summary(self, job_id: str, entity: dict[str, Any]) -> None:
        summary = entities.job_summary_from_entity(entity)
        if summary is None:
            self._summaries.pop(job_id, None)
        else:
            self._summaries[job_id] = summary

    # -- the card summary -----------------------------------------------------

    @staticmethod
    def summary_basis(job: TrackingJob) -> str:
        """What a job row's own state contributes to its summary: a change of any of these makes the stored step stale."""
        return f"{job.status.value}|{int(bool(job.draft))}|{int(bool(job.video_file))}"

    def summary(self, job_id: str) -> dict[str, Any] | None:
        """The stored card summary of a job, or ``None`` when its row has none yet (no table read)."""
        return self._summaries.get(job_id)

    async def save_summary(self, job_id: str, summary: dict[str, Any]) -> bool:
        """Write the summary columns of an existing job row (merge: nothing else on the row changes). ``False`` when the job is gone."""
        if job_id not in self._jobs and await self._resolve_job(job_id) is None:
            return False
        entity = {"PartitionKey": "jobs", "RowKey": str(job_id), **entities.job_summary_to_columns(summary)}
        if not await asyncio.to_thread(self._job_repo.update_existing, entity):
            self._summaries.pop(job_id, None)  # deleted while the summary was being worked out: do not bring the row back
            return False
        self._summaries[job_id] = entities.job_summary_from_entity(entity) or summary
        return True

    # -- persistence --------------------------------------------------------

    async def persist(self, job: TrackingJob) -> None:
        """Upsert a (slim) job row (the single write path for the job row).

        The ``objectsCount`` column is maintained by the objects service;
        this path persists whatever the in-memory mirror currently holds
        (``job.objects_count``, falling back to ``len(job.objects)`` for
        freshly created jobs before the objects service has synced).
        """
        dataset_path = self._dataset_paths.get(job.job_id)
        entity = entities.job_to_entity(job, dataset_path=dataset_path)
        await asyncio.to_thread(self._job_repo.upsert, entity)
        # A change of the job's own status, draft flag or video moves its step; anything else it depends on refreshes it itself.
        known = self._summaries.get(job.job_id)
        if known is None or known.get("summaryBasis") != self.summary_basis(job):
            summaries = self._c.services.get("job_summary")
            if summaries is not None:
                await summaries.refresh(job.job_id)

    def mark_interrupted(self) -> int:
        """Mark every non-terminal working-set job FAILED (restart recovery).

        A job mid-run when the API last exited can no longer be running, so it
        is marked FAILED. Returns the number of jobs changed.
        """
        # Load the working set from the table first (the working set is empty
        # right after a restart, before any request has triggered a lazy load).
        if not self._loaded:
            self._load_from_table()
            self._loaded = True
        terminal = (
            TrackingJobStatus.COMPLETED,
            TrackingJobStatus.FAILED,
            TrackingJobStatus.CANCELLED,
        )
        now = _now_iso()
        interrupted = 0
        for job in self._jobs.values():
            # A draft was never dispatched (no worker was ever started for
            # it), so a restart cannot have interrupted it.
            if job.draft:
                continue
            if job.status not in terminal:
                job.status = TrackingJobStatus.FAILED
                job.updated_at = now
                interrupted += 1
                # Keep the persisted dataset_path column (it lives outside the
                # in-memory job and a bare job_to_entity would clear it).
                entity = entities.job_to_entity(
                    job, dataset_path=self._dataset_paths.get(job.job_id)
                )
                self._job_repo.upsert(entity)
        return interrupted

    # -- commands -----------------------------------------------------------

    async def create_job(
        self,
        job_id: str,
        video_file: str,
        output_dir: str,
        objects: list[ObjectTrack],
        model_id: str | None = None,
        classes: list[dict[str, Any]] | None = None,
        draft: bool = False,
        user_id: int = 0,
    ) -> TrackingJob:
        """Create a job row plus its objects/classes rows (creation is the
        one place objects and classes are born together). ``user_id`` stamps
        ownership (user-scoping plan) — the single ownership column."""
        now = _now_iso()
        job = TrackingJob(
            job_id=job_id,
            user_id=user_id,
            video_file=video_file,
            output_dir=output_dir,
            objects=objects,
            status=TrackingJobStatus.QUEUED,
            progress=0.0,
            current_frame=None,
            total_frames=None,
            created_at=now,
            updated_at=now,
            model_id=model_id,
            classes=classes or [],
            draft=draft,
        )
        job.objects_count = len(objects)
        self._jobs[job_id] = job
        await self.persist(job)
        # Persist the per-entity rows (objects + classes) in their own tables.
        objects_service = self._c.services["objects"]
        classes_service = self._c.services["classes"]
        for obj in objects:
            await asyncio.to_thread(
                self._object_repo.upsert, entities.object_to_entity(job_id, obj)
            )
        for class_def in classes or []:
            await asyncio.to_thread(
                self._class_repo.upsert, entities.class_to_entity(job_id, class_def)
            )
        # The objects service re-syncs the count (idempotent here) so the
        # job row's objectsCount is authoritative from the first read.
        await objects_service._sync_objects_count(job_id)
        return job

    async def upsert_job(
        self,
        job_id: str,
        video_file: str | None = None,
        output_dir: str | None = None,
        draft: bool | None = None,
        user_id: int | None = None,
    ) -> TrackingJob:
        """Upsert a job's slim fields (the Annotate autosave), no tracking.

        Objects, classes and boxes are NOT part of this upsert — objects
        and classes have their own endpoints/services, and drawn seed boxes are
        fully derivable from the objects table. ``user_id`` stamps ownership
        when the upsert CREATES the row (draft allocation); it never changes
        the owner of an existing job.
        """
        job = self._jobs.get(job_id)
        if job is None:
            await self._ensure_loaded()
            job = self._jobs.get(job_id)
        if job is None:
            now = _now_iso()
            job = TrackingJob(
                job_id=job_id,
                user_id=int(user_id) if user_id is not None else 0,
                video_file=str(video_file or ""),
                output_dir=str(output_dir or ""),
                status=TrackingJobStatus.QUEUED,
                progress=0.0,
                created_at=now,
                updated_at=now,
                draft=bool(draft) if draft is not None else True,
            )
            self._jobs[job_id] = job
        else:
            if video_file is not None:
                job.video_file = str(video_file)
            if output_dir is not None:
                job.output_dir = str(output_dir)
            if draft is not None:
                job.draft = bool(draft)
            job.updated_at = _now_iso()
        await self.persist(job)
        return job

    async def mark_accessed(self, job_id: str) -> TrackingJob:
        """Record that the user opened the job (Issue 13): set
        ``last_accessed_at = now`` and persist. No tracking side effects —
        the job lists re-sort by this stamp (falling back to ``created_at``).
        Returns the updated job; raises ``KeyError`` when the job is missing."""
        job = await self._resolve_job(job_id)
        if job is None:
            raise KeyError(job_id)
        job.last_accessed_at = _now_iso()
        await self.persist(job)
        return job

    async def delete_job(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)
        self._dataset_paths.pop(job_id, None)
        self._summaries.pop(job_id, None)
        await asyncio.to_thread(self._job_repo.delete, job_id)
        # Clean the sibling per-job rows too (best-effort).
        for repo_name in ("reannotation_repo", "review_repo"):
            repo = getattr(self._c, repo_name, None)
            if repo is not None:
                await asyncio.to_thread(repo.delete, job_id)
        training_repo = self._c.training_repo
        if training_repo is not None:
            await asyncio.to_thread(training_repo.delete_link, job_id)
        # Jobs-endpoint decomposition: cascade the per-entity rows too.
        for repo_name in ("object_repo", "class_repo", "steps_repo"):
            repo = getattr(self._c, repo_name, None)
            if repo is not None:
                await asyncio.to_thread(repo.delete_by_job, job_id)
        # Invalidate the per-job cache entries so a deleted job's
        # rows can't be served from a stale cache entry, plus the derived
        # dataset list (the deleted job's dataset folder no longer belongs).
        await self._c.cache.delete(
            f"job:reannotation:{job_id}",
            f"job:review:{job_id}",
            f"job:training:{job_id}",
            "dataset:list",
        )

    # -- dataset-path fork (replaces the localStorage dataset_workflow key) --

    async def get_dataset_path(self, job_id: str) -> str | None:
        await self._ensure_loaded()
        return self._dataset_paths.get(job_id)

    async def set_dataset_path(self, job_id: str, dataset_path: str | None) -> str | None:
        job = await self.get_job(job_id)
        if job is None:
            raise KeyError(job_id)
        self._dataset_paths[job_id] = dataset_path
        await self.persist(job)
        return dataset_path

    # -- step bookkeeping (used by tracking/training/QC on completion) ------

    async def _resolve_job(self, job_id: str) -> TrackingJob | None:
        """Working-set lookup with a table fallback for rows written outside
        the working set (e.g. by another process or a test after the initial
        load). Mirrors ``get_job`` so step writes never silently no-op."""
        job = self._jobs.get(job_id)
        if job is not None:
            return job
        await self._ensure_loaded()
        job = self._jobs.get(job_id)
        if job is not None:
            return job
        entity = await asyncio.to_thread(self._job_repo.get, job_id)
        if entity is None:
            return None
        try:
            job = entities.job_from_entity(entity)
        except Exception:  # noqa: BLE001 - corrupt row
            return None
        job.objects_count = entities.job_objects_count_from_entity(entity)
        self._jobs[job.job_id] = job
        self._dataset_paths[job.job_id] = entities.dataset_path_from_entity(entity)
        self._remember_summary(job.job_id, entity)
        return job


__all__ = ["JobService"]
