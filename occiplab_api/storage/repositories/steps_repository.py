"""Repository for the ``jobsteps`` table (one row per job).

All methods are synchronous; services call them via ``asyncio.to_thread``.
Plain create-or-update upsert (same rationale as :class:`ObjectRepository`).
"""

from __future__ import annotations

from typing import Any

from azure.core.exceptions import HttpResponseError
from azure.data.tables import TableClient

from occiplab_api.storage.table_client import TABLE_JOB_STEPS, TableClientFactory


class StepsRepository:
    def __init__(self, factory: TableClientFactory) -> None:
        self._factory = factory
        self._client: TableClient = factory.get(TABLE_JOB_STEPS)

    def get(self, job_id: str) -> dict[str, Any] | None:
        """Return the raw entity for a job's steps, or ``None`` when absent."""
        try:
            entity = self._factory.execute(
                lambda: self._client.get_entity(
                    partition_key=str(job_id), row_key="steps"
                )
            )
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 404:
                return None
            raise
        return dict(entity)

    def exists(self, job_id: str) -> bool:
        return self.get(job_id) is not None

    def upsert(self, entity: dict[str, Any]) -> None:
        """Create-or-update the steps row (unconditional upsert)."""
        existing = self.get(entity["PartitionKey"])
        if existing is None:
            self._factory.execute(lambda: self._client.create_entity(entity))
            return
        # Unconditional update: these rows use a plain create-or-update upsert
        # (no optimistic concurrency). An ``etag`` kwarg is only legal when
        # paired with ``MatchConditions.IfNotModified``; passing it on an
        # unconditional op raises ``ValueError`` in the real SDK (the in-memory
        # fakes never surface this).
        self._factory.execute(lambda: self._client.update_entity(entity=entity))

    def delete(self, job_id: str) -> None:
        """Delete the steps row (no-op when it does not exist)."""
        try:
            self._factory.execute(
                lambda: self._client.delete_entity(
                    partition_key=str(job_id), row_key="steps"
                )
            )
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 404:
                return
            raise

    def delete_by_job(self, job_id: str) -> None:
        """Delete the job's steps row (cascade on job delete)."""
        self.delete(job_id)


__all__ = ["StepsRepository"]
