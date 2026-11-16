"""JobClassesService: per-job annotation classes (own table, own endpoints).

The job's class list (``[{"id","name","color"}]``) moved out of the
``TrackingJobs`` row into the ``JobClasses`` table (one row per class) —
plan/JOBS-ENDPOINT-DECOMPOSITION-PLAN.md D4.

**Contract:** the class ``id`` is the zero-based index string into the
ordered class list — ``ObjectTrack.class_id`` is an index into this list,
not an instance id. ``list`` therefore returns classes sorted by ``id``
(numerically when the id is an integer, else lexicographically as a stable
fallback) so the wire order is deterministic.
"""

from __future__ import annotations

import asyncio
from typing import Any

from foundry_api.config.container import Container
from foundry_api.storage import entities


def _class_sort_key(class_id: str) -> tuple[int, int, str]:
    """Stable order by the class id (the 0-based index string)."""
    try:
        return (0, int(class_id), "")
    except (TypeError, ValueError):
        return (1, 0, str(class_id))


class ClassInUseError(Exception):
    """Raised when deleting a class that object tracks still reference."""


class JobClassesService:
    def __init__(self, container: Container) -> None:
        self._c = container
        self._jobs = container.services["job"]

    # -- accessors ----------------------------------------------------------

    @property
    def _class_repo(self):
        if self._c.class_repo is None:
            raise RuntimeError("class repository is not configured")
        return self._c.class_repo

    # -- queries ------------------------------------------------------------

    async def list(self, job_id: str) -> list[dict[str, Any]]:
        """Return the job's classes in STABLE ORDER (by ``id``)."""
        rows = await asyncio.to_thread(self._class_repo.list, job_id)
        classes = [entities.class_from_entity(row) for row in rows]
        classes.sort(key=lambda item: _class_sort_key(item.get("id", "")))
        return classes

    async def get(self, job_id: str, class_id: int | str) -> dict[str, Any] | None:
        entity = await asyncio.to_thread(self._class_repo.get, job_id, class_id)
        if entity is None:
            return None
        return entities.class_from_entity(entity)

    async def count(self, job_id: str) -> int:
        return len(await self.list(job_id))

    # -- commands -----------------------------------------------------------

    async def create(self, job_id: str, class_def: dict[str, Any]) -> dict[str, Any]:
        """Create one class row.

        ``id`` defaults to ``max(existing id) + 1`` — NOT the row count: after
        a middle class is deleted the count equals an id still in use, and the
        upsert below silently overwrote that class.
        """
        class_def = dict(class_def)
        if class_def.get("id") in (None, ""):
            class_def["id"] = str(await self._next_id(job_id))
        entity = entities.class_to_entity(job_id, class_def)
        await asyncio.to_thread(self._class_repo.upsert, entity)
        return entities.class_from_entity(entity)

    async def _next_id(self, job_id: str) -> int:
        ids = [
            int(c["id"]) for c in await self.list(job_id) if str(c.get("id", "")).lstrip("-").isdigit()
        ]
        return (max(ids) + 1) if ids else 0

    async def update(
        self, job_id: str, class_id: int | str, changes: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Update a class row's ``name`` / ``color`` (None when absent)."""
        entity = await asyncio.to_thread(self._class_repo.get, job_id, class_id)
        if entity is None:
            return None
        if changes.get("name") is not None:
            entity["name"] = str(changes["name"])
        if changes.get("color") is not None:
            entity["color"] = str(changes["color"])
        await asyncio.to_thread(self._class_repo.upsert, entity)
        return entities.class_from_entity(entity)

    async def delete(self, job_id: str, class_id: int | str) -> None:
        """Delete a class row; raises :class:`ClassInUseError` when any
        object track of the job still references the class_id."""
        objects = await self._c.services["objects"].list(job_id)
        for obj in objects:
            if obj.class_id == int(class_id):
                raise ClassInUseError(
                    f"Class {class_id} is referenced by object {obj.object_id}."
                )
        await asyncio.to_thread(self._class_repo.delete, job_id, class_id)

    async def delete_by_job(self, job_id: str) -> None:
        await asyncio.to_thread(self._class_repo.delete_by_job, job_id)

    # -- validation ---------------------------------------------------------

    async def validate_class_id(self, job_id: str, class_id: int) -> None:
        """Raise ``ValueError`` when ``class_id`` is not one of the job's
        classes. Membership, not ``< len(classes)``: ids stay unique but can
        be non-contiguous after a class is deleted."""
        classes = await self.list(job_id)
        known = {int(c["id"]) for c in classes if str(c.get("id", "")).lstrip("-").isdigit()}
        if class_id not in known:
            raise ValueError(
                f"class_id {class_id} is not a class of this job "
                f"({len(classes)} class(es))."
            )


__all__ = ["JobClassesService", "ClassInUseError"]
