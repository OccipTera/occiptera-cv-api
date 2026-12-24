"""Placement of a run, and the waiting line a machine run sits in.

A run is placed on the cloud (today's path: a queue message for the worker pool) or on one of the user's machines
(no queue message: one row in the pool's waiting line, which a connector picks up). The service does not know how the
line is stored or keyed; it talks to a :class:`WorkLine`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:
    from cvf_core.queue.messages import JobKind
    from occiplab_api.dispatch.runs import RunRecord

PlacementType = Literal["cloud", "machine"]
CLOUD: PlacementType = "cloud"
MACHINE: PlacementType = "machine"


@dataclass(frozen=True)
class Placement:
    """Where a run is to execute. ``machine_id`` empty means any machine in the pool;
    ``device_id`` empty means no device was pinned."""

    type: PlacementType = CLOUD
    pool_id: str = ""
    machine_id: str = ""
    device_id: str = ""

    @property
    def is_machine(self) -> bool:
        return self.type == MACHINE


class PlacementNotAllowed(Exception):
    """The workload is not declared for machines, or the placement is incomplete (HTTP 422)."""


class WorkLine(Protocol):
    """The waiting line of one pool. Every write is idempotent: the row key comes from the run, never from the clock."""

    def allows_machine(self, kind: JobKind) -> bool:
        """True when the kind's declaration lists the machine as a target."""

    async def put(self, run: RunRecord) -> None:
        """Upsert the run's row and wake the pool's connectors."""

    async def ensure(self, run: RunRecord) -> bool:
        """Write the run's row only when it is missing (and wake the pool then). True when it had to be written."""

    async def remove(self, run: RunRecord) -> None:
        """Delete the run's row; a missing row is not an error."""
