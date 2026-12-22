"""The waiting line of a pool's machine runs, stored in the ``LocalWork`` table.

The service talks to the :class:`WorkLine` protocol and does not know how the
line is stored or keyed. The row key comes from the run (priority, queued
time, attempt), never from the clock, so every write is an idempotent upsert:
the reconciler can repair a lost row without creating a second one.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Awaitable, Callable

from cvf_core.domain import workloads
from cvf_core.queue.messages import JobKind
from occiplab_api.compute.placement import PlacementNotAllowed
from occiplab_api.dispatch.runs import RunRecord

if TYPE_CHECKING:
    from occiplab_api.storage.repositories.local_work_repository import LocalWorkRepository

# The pool wake-up: called after a row is written so a held connector poll re-reads the line.
Signal = Callable[[str], Awaitable[None]]


def _row_key(run: RunRecord) -> str:
    """``{priority}-{queuedAt}-{attemptId}``: derived from the run, so a repair write hits the same row."""
    d = workloads.descriptor(run.kind)
    priority = d.priority if d.priority is not None else 9
    queued_at = run.queued_at.strftime("%Y%m%dT%H%M%S%f") if run.queued_at is not None else "00000000T000000000000"
    return f"{priority}-{queued_at}-{run.attempt_id}"


class LocalWorkLine:
    """One pool's waiting line in the ``LocalWork`` table."""

    def __init__(
        self, repo: "LocalWorkRepository", signal: Signal | None = None,
    ) -> None:
        self._repo = repo
        self._signal = signal

    def allows_machine(self, kind: JobKind) -> bool:
        return workloads.offloadable(kind)

    def _entity(self, run: RunRecord) -> dict[str, Any]:
        d = workloads.descriptor(run.kind)
        return {
            "PartitionKey": run.pool_id,
            "RowKey": _row_key(run),
            "jobId": run.job_id,
            "attemptId": run.attempt_id,
            "kind": run.kind.value,
            "machineId": run.requested_machine_id,
            "deviceId": run.requested_device_id,
            "minVramMb": d.resources.min_vram_mb if d.resources is not None else 0,
            "runtimeRole": d.runtime,
        }

    async def _wake(self, pool_id: str) -> None:
        if self._signal is not None:
            await self._signal(pool_id)

    async def put(self, run: RunRecord) -> None:
        """Upsert the run's row and wake the pool's connectors."""
        if not self.allows_machine(run.kind):
            raise PlacementNotAllowed(f"{run.kind.value} cannot run on a machine.")
        await asyncio.to_thread(self._repo.add, self._entity(run))
        await self._wake(run.pool_id)

    async def ensure(self, run: RunRecord) -> bool:
        """Write the run's row only when it is missing (and wake the pool then). True when it had to be written."""
        if not self.allows_machine(run.kind):
            raise PlacementNotAllowed(f"{run.kind.value} cannot run on a machine.")
        entity = self._entity(run)
        existing = await asyncio.to_thread(self._repo.get, run.pool_id, str(entity["RowKey"]))
        if existing is not None:
            return False
        await asyncio.to_thread(self._repo.add, entity)
        await self._wake(run.pool_id)
        return True

    async def remove(self, run: RunRecord) -> None:
        """Delete the run's row; a missing row is not an error."""
        await asyncio.to_thread(self._repo.delete, run.pool_id, _row_key(run))


__all__ = ["LocalWorkLine", "Signal"]
