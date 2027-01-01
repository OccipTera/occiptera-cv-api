"""Repository for the ``JobRuns`` table (one row per dispatched attempt).

Updates are conditional on the ETag read with the row, so two writers cannot
both win a state transition.
"""

from __future__ import annotations

from typing import Any

from azure.core import MatchConditions
from azure.core.exceptions import HttpResponseError, ResourceExistsError
from azure.data.tables import TableClient, UpdateMode

from cvf_core.domain.state_machine import TERMINAL, RunState
from occiplab_api.storage.table_client import TABLE_JOB_RUNS, TableClientFactory, entity_etag

# Every state that is not terminal (DRAFT and the COMPLETED/FAILED/CANCELLED
# leaves are excluded). Derived from the state machine so the repository query
# cannot silently desync from the transition rules.
ACTIVE_STATES = tuple(
    s.value for s in RunState if s not in TERMINAL and s is not RunState.DRAFT
)


# What the all-runs list reads of a row: never the request reference, the lease or the worker's result.
LIST_COLUMNS = [
    "kind", "userId", "state", "queuedAt", "startedAt", "finishedAt", "stage", "progress", "currentFrame", "totalFrames",
    "error", "placementType", "requestedMachineId", "requestedDeviceId", "connectorId",
]


class RunRepository:
    def __init__(self, factory: TableClientFactory) -> None:
        self._factory = factory
        self._client: TableClient = factory.get(TABLE_JOB_RUNS)

    def get(self, job_id: str, attempt_id: str) -> dict[str, Any] | None:
        try:
            entity = self._factory.execute(
                lambda: self._client.get_entity(partition_key=str(job_id), row_key=str(attempt_id))
            )
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 404:
                return None
            raise
        row = dict(entity)
        etag = entity_etag(entity)
        if etag is not None:
            row["etag"] = etag
        return row

    def create(self, entity: dict[str, Any]) -> bool:
        """Insert a new run. ``False`` when the attempt id already exists."""
        try:
            self._factory.execute(lambda: self._client.create_entity(entity))
            return True
        except ResourceExistsError:
            return False

    def update_if_match(self, entity: dict[str, Any], etag: str | None) -> bool:
        """Conditional update. ``False`` when someone else changed the row first."""
        try:
            if etag is None:
                self._factory.execute(lambda: self._client.update_entity(entity=entity, mode=UpdateMode.MERGE))
            else:
                self._factory.execute(
                    lambda: self._client.update_entity(
                        entity=entity,
                        mode=UpdateMode.MERGE,
                        etag=etag,
                        match_condition=MatchConditions.IfNotModified,
                    )
                )
            return True
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 412:
                return False
            raise

    def list_for_job(self, job_id: str) -> list[dict[str, Any]]:
        rows = self._factory.execute(
            lambda: list(self._client.query_entities("PartitionKey eq @pk", parameters={"pk": str(job_id)}))
        )
        return [self._with_etag(r) for r in rows]

    def list_active(self) -> list[dict[str, Any]]:
        """Runs that are not terminal (cross-partition; the active set is small)."""
        flt = " or ".join(f"state eq '{s}'" for s in ACTIVE_STATES)
        rows = self._factory.execute(lambda: list(self._client.query_entities(flt)))
        return [self._with_etag(r) for r in rows]

    def list_for_user(self, user_id: int) -> list[dict[str, Any]]:
        """Every run row of one user, across jobs, with only the columns the runs list needs."""
        rows = self._factory.execute(
            lambda: list(self._client.query_entities(
                "userId eq @u", parameters={"u": int(user_id)}, select=LIST_COLUMNS,
            ))
        )
        return [dict(r) for r in rows]

    def delete_by_job(self, job_id: str) -> int:
        count = 0
        for row in self.list_for_job(job_id):
            try:
                self._factory.execute(
                    lambda: self._client.delete_entity(partition_key=row["PartitionKey"], row_key=row["RowKey"])
                )
                count += 1
            except HttpResponseError as exc:
                if getattr(exc, "status_code", None) != 404:
                    raise
        return count

    @staticmethod
    def _with_etag(entity: Any) -> dict[str, Any]:
        row = dict(entity)
        etag = entity_etag(entity)
        if etag is not None:
            row["etag"] = etag
        return row


__all__ = ["RunRepository", "ACTIVE_STATES", "LIST_COLUMNS"]
