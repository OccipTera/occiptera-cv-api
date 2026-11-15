"""JobStepsService: per-job workflow step state (own table, own endpoints).

The step state (``{maxReached, completed, status, updatedAt}``) moved out of
the ``TrackingJobs`` row into the ``JobSteps`` table (one row per job) —
plan/JOBS-ENDPOINT-DECOMPOSITION-PLAN.md D3. The pure dict transforms
(``record_step`` / ``invalidate_steps_from`` / ``job_step_status``) stay in
``models.py``; this service is the persistence boundary: it loads the steps
dict, applies the transform, and writes the row back.
"""

from __future__ import annotations

import asyncio
from typing import Any, cast

from foundry_api.config.container import Container
from foundry_api.models import (
    WORKFLOW_STEP_INDEX,
    TrackingJob,
    _now_iso,
    invalidate_steps_from,
    record_step,
)
from foundry_api.storage import entities


class JobStepsService:
    def __init__(self, container: Container) -> None:
        self._c = container
        self._jobs = container.services["job"]

    # -- accessors ----------------------------------------------------------

    @property
    def _steps_repo(self):
        if self._c.steps_repo is None:
            raise RuntimeError("steps repository is not configured")
        return self._c.steps_repo

    # -- queries ------------------------------------------------------------

    async def get_steps(self, job_id: str) -> dict[str, Any] | None:
        """Return the job's steps dict (``None`` when no steps row exists)."""
        entity = await asyncio.to_thread(self._steps_repo.get, job_id)
        if entity is None:
            return None
        return entities.steps_from_entity(entity)

    # -- commands -----------------------------------------------------------

    async def set_steps(
        self, job_id: str, max_reached: int, completed_steps: list[int] | None = None
    ) -> dict[str, Any]:
        """Apply a client-reported stepper update and persist the row.

        Mirrors the old ``JobService.set_steps`` semantics: ``maxReached`` is
        set as reported; ``completedSteps`` (step indexes) are promoted into
        the status map (promote-only — never demoted). The job must exist
        (raises ``KeyError`` otherwise).
        """
        job = await self._jobs.get_job(job_id)
        if job is None:
            raise KeyError(job_id)
        steps = await self.get_steps(job_id) or {"completed": {}, "status": {}}
        steps["maxReached"] = max_reached
        steps["updatedAt"] = _now_iso()
        if completed_steps:
            index_to_name = {idx: name for name, idx in WORKFLOW_STEP_INDEX.items()}
            status = steps.get("status")
            if not isinstance(status, dict):
                status = {}
                steps["status"] = status
            for raw in completed_steps:
                try:
                    idx = int(raw)
                except (TypeError, ValueError):
                    continue
                name = index_to_name.get(idx)
                if name is not None:
                    status[name] = "completed"
        await self._persist(job_id, steps)
        return steps

    async def record_step(self, job_id: str, step: str) -> None:
        """Mark a workflow step completed and grow ``maxReached`` (idempotent).

        The authoritative backend write point (tracking/QC/review/training
        completion). A no-op when the job is unknown or the step name is not
        a workflow step.
        """
        if step not in WORKFLOW_STEP_INDEX:
            return
        job = await self._jobs.get_job(job_id)
        if job is None:
            return
        steps = await self.get_steps(job_id)
        if steps is None:
            steps = {}
        record_step(cast(TrackingJob, _StepsHolder(steps)), step)
        await self._persist(job_id, steps)

    async def invalidate_steps_from(self, job_id: str, step: str) -> None:
        """Drop completed entries at ``step`` and above; clamp ``maxReached``.

        No-op when the job is unknown or has no steps row yet.
        """
        job = await self._jobs.get_job(job_id)
        if job is None:
            return
        steps = await self.get_steps(job_id)
        if steps is None:
            return
        invalidate_steps_from(cast(TrackingJob, _StepsHolder(steps)), step)
        await self._persist(job_id, steps)

    async def delete_by_job(self, job_id: str) -> None:
        await asyncio.to_thread(self._steps_repo.delete_by_job, job_id)

    # -- internals ----------------------------------------------------------

    async def _persist(self, job_id: str, steps: dict[str, Any]) -> None:
        entity = entities.steps_to_entity(job_id, steps)
        await asyncio.to_thread(self._steps_repo.upsert, entity)


class _StepsHolder:
    """Minimal adapter so the pure ``models.py`` step helpers (which take a
    ``TrackingJob`` and touch ``job.steps``) can operate on a bare dict."""

    def __init__(self, steps: dict[str, Any] | None) -> None:
        self.steps = steps


__all__ = ["JobStepsService"]
