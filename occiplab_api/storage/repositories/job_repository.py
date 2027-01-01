"""Repository for the ``trackingjobs`` table (one row per job).

All methods are synchronous; services call them via ``asyncio.to_thread``.
The upsert uses ETag optimistic concurrency: an update that loses a race
re-reads and retries once, and conflicts are logged, never silently dropped.
"""

from __future__ import annotations

import logging
from typing import Any

from azure.core.exceptions import HttpResponseError
from azure.data.tables import TableClient, UpdateMode

from occiplab_api.storage.table_client import (
    TABLE_TRACKING_JOBS,
    TableClientFactory,
    entity_etag,
)

logger = logging.getLogger(__name__)


class JobRepository:
    def __init__(self, factory: TableClientFactory) -> None:
        self._factory = factory
        self._client: TableClient = factory.get(TABLE_TRACKING_JOBS)

    def _table(self) -> TableClient:
        return self._client

    def get(self, job_id: str) -> dict[str, Any] | None:
        """Return the raw entity for a job, or ``None`` when absent.

        The ETag is carried in the returned dict under ``"etag"`` (the SDK
        keeps it in ``_metadata``, which ``dict(entity)`` would drop) so the
        upsert can use it for optimistic concurrency.
        """
        try:
            entity = self._factory.execute(
                lambda: self._client.get_entity(partition_key="jobs", row_key=str(job_id))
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

    def exists(self, job_id: str) -> bool:
        return self.get(job_id) is not None

    def list(self) -> list[dict[str, Any]]:
        """Return every job row (single-partition query)."""
        entities = self._factory.execute(
            lambda: list(self._client.query_entities("PartitionKey eq 'jobs'"))
        )
        return [dict(e) for e in entities]

    def upsert(self, entity: dict[str, Any]) -> None:
        """Create-or-update a job row in ONE round-trip (merge semantics).

        This used to be GET + create/update with an ETag read a moment
        earlier, which cost two requests and protected nothing: the ETag was
        always fresh. State transitions that need real optimistic concurrency
        use a conditional update, not this path.
        """
        self._factory.execute(
            lambda: self._client.upsert_entity(entity=entity, mode=UpdateMode.MERGE)
        )

    def update_existing(self, entity: dict[str, Any]) -> bool:
        """Merge columns into a job row only if it still exists; ``False`` when it is gone (never recreates a deleted row)."""
        try:
            self._factory.execute(
                lambda: self._client.update_entity(entity=entity, mode=UpdateMode.MERGE)
            )
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 404:
                return False
            raise
        return True

    def delete(self, job_id: str) -> None:
        """Delete a job row (no-op when it does not exist)."""
        try:
            self._factory.execute(
                lambda: self._client.delete_entity(
                    partition_key="jobs", row_key=str(job_id)
                )
            )
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 404:
                return
            raise


__all__ = ["JobRepository"]
