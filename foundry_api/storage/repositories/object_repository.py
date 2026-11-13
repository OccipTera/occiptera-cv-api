"""Repository for the ``jobobjects`` table (one row per object track).

All methods are synchronous; services call them via ``asyncio.to_thread``.
Rows use a plain create-or-update upsert (no ETag flow — object rows are
small, per-object and written one at a time, so the job-row optimistic
concurrency machinery is not needed here).
"""

from __future__ import annotations

from typing import Any

from azure.core.exceptions import HttpResponseError
from azure.data.tables import TableClient

from foundry_api.storage.table_client import TABLE_JOB_OBJECTS, TableClientFactory


class ObjectRepository:
    def __init__(self, factory: TableClientFactory) -> None:
        self._factory = factory
        self._client: TableClient = factory.get(TABLE_JOB_OBJECTS)

    def get(self, job_id: str, object_id: int | str) -> dict[str, Any] | None:
        """Return the raw entity for an object, or ``None`` when absent."""
        try:
            entity = self._factory.execute(
                lambda: self._client.get_entity(
                    partition_key=str(job_id), row_key=str(object_id)
                )
            )
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 404:
                return None
            raise
        return dict(entity)

    def exists(self, job_id: str, object_id: int | str) -> bool:
        return self.get(job_id, object_id) is not None

    def list(self, job_id: str) -> list[dict[str, Any]]:
        """Return every object row for a job (single-partition query)."""
        # ``parameters`` is a dict keyed by the name WITHOUT the ``@`` prefix
        # (the SDK substitutes ``@pk`` -> ``parameters["pk"]``). A list of
        # tuples raises ``TypeError`` in the real SDK (the in-memory fakes
        # never surface this).
        entities = self._factory.execute(
            lambda: list(
                self._client.query_entities(
                    "PartitionKey eq @pk",
                    parameters={"pk": str(job_id)},
                )
            )
        )
        return [dict(e) for e in entities]

    def upsert(self, entity: dict[str, Any]) -> None:
        """Create-or-update an object row (unconditional upsert)."""
        existing = self.get(entity["PartitionKey"], entity["RowKey"])
        if existing is None:
            self._factory.execute(lambda: self._client.create_entity(entity))
            return
        # Unconditional update (plain create-or-update upsert, no optimistic
        # concurrency). An ``etag`` kwarg is only legal with
        # ``MatchConditions.IfNotModified``; on an unconditional op the real
        # SDK raises ``ValueError`` (the in-memory fakes never surface this).
        self._factory.execute(lambda: self._client.update_entity(entity=entity))

    def delete(self, job_id: str, object_id: int | str) -> None:
        """Delete an object row (no-op when it does not exist)."""
        try:
            self._factory.execute(
                lambda: self._client.delete_entity(
                    partition_key=str(job_id), row_key=str(object_id)
                )
            )
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 404:
                return
            raise

    def delete_by_job(self, job_id: str) -> None:
        """Delete every object row for a job (cascade on job delete)."""
        for row in self.list(job_id):
            self.delete(job_id, row["RowKey"])


__all__ = ["ObjectRepository"]
