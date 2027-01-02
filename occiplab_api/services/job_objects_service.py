"""JobObjectsService: per-job object tracks (own table, own endpoints).

The job's object tracks live in the ``JobObjects`` table (one row per
object), not in the ``TrackingJobs`` row. Every backend-internal object
mutation (re-anchor results, end-frame on tracking completion) goes through
this service, and each mutation re-syncs the job row's maintained
``objectsCount`` column so the job list keeps working without a table query.
"""

from __future__ import annotations

import asyncio
import contextvars
from datetime import datetime, timezone
from typing import Any, List

from cvf_core.domain.models import BoundingBox, ObjectTrack, TrackingJobStatus
from occiplab_api.config.container import Container
from occiplab_api.draft_state import TrackState, parse_state
from occiplab_api.storage import entities

# Columns a run holding an object writes: the state and time it had before, given back if the run does not deliver it.
_PRIOR_STATE = "priorTrackState"
_PRIOR_AT = "priorTrackedAt"
# The attempt of the run that holds the object: only that run may give it back.
_HELD_BY = "heldBy"

# While a bulk save runs, the step is refreshed once at its end, not after every object.
_in_batch: contextvars.ContextVar[bool] = contextvars.ContextVar("objects_batch", default=False)


class JobObjectsService:
    def __init__(self, container: Container) -> None:
        self._c = container
        self._jobs = container.services["job"]

    # -- accessors ----------------------------------------------------------

    @property
    def _object_repo(self):
        if self._c.object_repo is None:
            raise RuntimeError("object repository is not configured")
        return self._c.object_repo

    # -- queries ------------------------------------------------------------

    async def list(self, job_id: str) -> list[ObjectTrack]:
        rows = await asyncio.to_thread(self._object_repo.list, job_id)
        objects = [entities.object_from_entity(row) for row in rows]
        await self._fill_legacy_state(job_id, objects)
        return objects

    async def get(self, job_id: str, object_id: int | str) -> ObjectTrack | None:
        entity = await asyncio.to_thread(self._object_repo.get, job_id, object_id)
        if entity is None:
            return None
        obj = entities.object_from_entity(entity)
        await self._fill_legacy_state(job_id, [obj])
        return obj

    async def _fill_legacy_state(self, job_id: str, objects: List[ObjectTrack]) -> None:
        """Rows saved before per-object states have none: a job whose tracking finished has tracked objects, any other job new ones."""
        missing = [o for o in objects if not o.track_state]
        if not missing:
            return
        job = await self._jobs.get_job(job_id)
        tracked = job is not None and not job.draft and job.status == TrackingJobStatus.COMPLETED
        for obj in missing:
            obj.track_state = TrackState.TRACKED.value if tracked else TrackState.NEW.value

    async def set_states(
        self, job_id: str, object_ids: List[int], state: TrackState, *, tracked_at: str | None = None
    ) -> int:
        """Set the tracking state of the given objects (absent ids are skipped). Returns how many rows changed."""
        changed = 0
        for object_id in object_ids:
            entity = await asyncio.to_thread(self._object_repo.get, job_id, object_id)
            if entity is None:
                continue
            entity["trackState"] = state.value
            entity["trackedAt"] = (tracked_at or datetime.now(timezone.utc).isoformat()) if state is TrackState.TRACKED else None
            await asyncio.to_thread(self._object_repo.upsert, entity)
            changed += 1
        if changed:
            await self._refresh_summary(job_id)
        return changed

    async def begin_tracking(self, job_id: str, object_ids: List[int], hold: str) -> int:
        """Mark objects as being tracked by the run ``hold`` and remember the state and time each had, so that run can give them back."""
        changed = 0
        for object_id in object_ids:
            entity = await asyncio.to_thread(self._object_repo.get, job_id, object_id)
            if entity is None:
                continue
            obj = await self.get(job_id, object_id)  # a row saved before states reads as tracked or new by its job
            state = parse_state(obj.track_state) if obj is not None else TrackState.NEW
            if state is not TrackState.TRACKING:
                entity[_PRIOR_STATE] = state.value
                entity[_PRIOR_AT] = entity.get("trackedAt") or ""
            entity[_HELD_BY] = hold
            entity["trackState"] = TrackState.TRACKING.value
            entity["trackedAt"] = None
            await asyncio.to_thread(self._object_repo.upsert, entity)
            changed += 1
        if changed:
            await self._refresh_summary(job_id)
        return changed

    async def end_tracking(self, job_id: str, tracked_ids: set[int] | None, hold: str) -> dict[int, TrackState]:
        """Settle the objects the run ``hold`` held (objects held by another run are left alone). ``tracked_ids`` are the ones the run delivered; every other one gets back the state it had.

        ``None`` means the run did not finish: all of them are given back. An object that had results before and was delivered is
        Tracked again; one that was New is Tracked only if it is in ``tracked_ids`` (the caller checked the dataset).
        Returns the state each object ended in.
        """
        rows = await asyncio.to_thread(self._object_repo.list, job_id)
        result: dict[int, TrackState] = {}
        for entity in rows:
            if parse_state(entity.get("trackState") or "") is not TrackState.TRACKING or entity.get(_HELD_BY) != hold:
                continue
            object_id = int(entity["RowKey"])
            prior = parse_state(entity.get(_PRIOR_STATE) or TrackState.TRACKED.value)
            delivered = tracked_ids is not None and object_id in tracked_ids
            if delivered:
                state, at = TrackState.TRACKED, datetime.now(timezone.utc).isoformat()
            else:
                state, at = prior, (entity.get(_PRIOR_AT) or "")
            entity["trackState"] = state.value
            entity["trackedAt"] = at if state is TrackState.TRACKED else None
            entity.pop(_PRIOR_STATE, None)
            entity.pop(_PRIOR_AT, None)
            entity.pop(_HELD_BY, None)
            await asyncio.to_thread(self._object_repo.upsert, entity)
            result[object_id] = state
        if result:
            await self._refresh_summary(job_id)
        return result

    async def held_ids(self, job_id: str, hold: str) -> dict[int, TrackState]:
        """The objects the run ``hold`` holds now with the state each had before it."""
        rows = await asyncio.to_thread(self._object_repo.list, job_id)
        held: dict[int, TrackState] = {}
        for entity in rows:
            if parse_state(entity.get("trackState") or "") is TrackState.TRACKING and entity.get(_HELD_BY) == hold:
                object_id = int(entity["RowKey"])
                held[object_id] = parse_state(entity.get(_PRIOR_STATE) or TrackState.TRACKED.value)
        return held

    # -- commands -----------------------------------------------------------

    async def create(self, job_id: str, obj: ObjectTrack) -> ObjectTrack:
        """Create one object row and re-sync the job's ``objectsCount``."""
        entity = entities.object_to_entity(job_id, obj)
        await asyncio.to_thread(self._object_repo.upsert, entity)
        await self._sync_objects_count(job_id)
        return obj

    async def update(
        self, job_id: str, object_id: int | str, changes: dict[str, Any]
    ) -> ObjectTrack | None:
        """Partially update an object row (None when the object is absent).

        Supported partial fields: ``initial_bbox`` (dict), ``start_frame``
        (int), ``start_time`` (float|None), ``class_id``/``class_name``
        (re-classing), ``reanchors`` (list of reanchor dicts).
        """
        entity = await asyncio.to_thread(self._object_repo.get, job_id, object_id)
        if entity is None:
            return None
        if changes.get("initial_bbox") is not None:
            entity["initialBbox"] = entities._encode(
                BoundingBox.from_dict(changes["initial_bbox"]).to_dict()
            )
        if changes.get("start_frame") is not None:
            entity["startFrame"] = int(changes["start_frame"])
        if changes.get("start_time") is not None:
            entity["startTime"] = float(changes["start_time"])
        if changes.get("class_id") is not None:
            entity["classId"] = int(changes["class_id"])
        if changes.get("class_name") is not None:
            entity["className"] = str(changes["class_name"])
        if changes.get("reanchors") is not None:
            entity["reanchorsJson"] = entities._encode(changes["reanchors"])
        await asyncio.to_thread(self._object_repo.upsert, entity)
        await self._refresh_summary(job_id)
        return entities.object_from_entity(entity)

    async def delete(self, job_id: str, object_id: int | str) -> bool:
        """Delete an object row (False when absent) and re-sync the count."""
        if await asyncio.to_thread(self._object_repo.exists, job_id, object_id) is False:
            return False
        await asyncio.to_thread(self._object_repo.delete, job_id, object_id)
        await self._sync_objects_count(job_id)
        return True

    async def delete_by_job(self, job_id: str) -> None:
        await asyncio.to_thread(self._object_repo.delete_by_job, job_id)

    async def delete_all(self, job_id: str) -> int:
        """Delete EVERY object row for a job (bulk clear, Issue 12) and
        re-sync the job's ``objectsCount``. Returns the number of rows
        deleted (0 when the job had no objects — nothing to re-sync)."""
        rows = await self.list(job_id)
        if not rows:
            return 0
        await self.delete_by_job(job_id)
        await self._sync_objects_count(job_id)
        return len(rows)

    async def sync(
        self,
        job_id: str,
        create: List[ObjectTrack],
        update: List[tuple[int | str, dict[str, Any]]],
        delete: List[int | str],
    ) -> tuple[int, int, int, bool]:
        """Apply a mixed create/update/delete diff in one batch (bulk save).

        Replaces the client's N per-object round-trips with a single write
        pass. ``objectsCount`` is re-synced ONCE at the end (not per object),
        and the caller decides whether to mark the job modified based on the
        returned ``any_mutation`` flag.

        - ``create``: full ``ObjectTrack`` rows to upsert.
        - ``update``: ``(object_id, changes)`` pairs; a missing object is a
          no-op (a sync is idempotent, not an error).
        - ``delete``: object ids to remove; a missing id is a no-op.

        Returns ``(created, updated, deleted, any_mutation)``.
        """
        token = _in_batch.set(True)
        try:
            created = 0
            for obj in create:
                await self.create(job_id, obj)
                created += 1

            updated = 0
            for object_id, changes in update:
                result = await self.update(job_id, object_id, changes)
                if result is not None:
                    updated += 1

            deleted = 0
            for object_id in delete:
                if await self.delete(job_id, object_id):
                    deleted += 1

            any_mutation = created > 0 or updated > 0 or deleted > 0
            if any_mutation:
                await self._sync_objects_count(job_id)
        finally:
            _in_batch.reset(token)
        if any_mutation:
            await self._refresh_summary(job_id)
        return created, updated, deleted, any_mutation

    # -- validation ---------------------------------------------------------

    async def validate_class_id(self, job_id: str, class_id: int) -> None:
        """Raise ``ValueError`` when ``class_id`` is out of range for the
        job's classes (the 0-based index contract)."""
        await self._c.services["classes"].validate_class_id(job_id, class_id)

    # -- internals ----------------------------------------------------------

    async def _sync_objects_count(self, job_id: str) -> None:
        """Recompute the JobObjects row count and persist the slim job row.

        Keeps ``objectsCount`` (and the in-memory mirror) authoritative so
        ``to_summary_dict`` / ``to_dict`` never need a table query.
        """
        count = len(await self.list(job_id))
        job = await self._jobs.get_job(job_id)
        if job is None:
            return
        job.objects_count = count
        await self._jobs.persist(job)
        await self._refresh_summary(job_id)

    async def _refresh_summary(self, job_id: str) -> None:
        """Objects and their states move the job's step: save it again (once, after a bulk save)."""
        summaries = self._c.services.get("job_summary")
        if summaries is not None and not _in_batch.get():
            await summaries.refresh(job_id)


__all__ = ["JobObjectsService"]
