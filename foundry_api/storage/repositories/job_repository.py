"""Repository for the ``trackingjobs`` table (one row per job).

All methods are synchronous; services call them via ``asyncio.to_thread``.
The upsert uses ETag optimistic concurrency: an update that loses a race
re-reads and retries once, and conflicts are logged, never silently dropped.
"""

from __future__ import annotations

import logging
from typing import Any

from azure.core.exceptions import ResourceExistsError
from azure.data.tables import TableClient
from azure.core.exceptions import HttpResponseError

from foundry_api.storage.table_client import (
    TABLE_TRACKING_JOBS,
    TableClientFactory,
    entity_etag,
    etag_update_kwargs,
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
        """Create-or-update a job row with ETag optimistic concurrency.

        On a lost update (HTTP 412) the row is re-read and the update retried
        once; a second conflict is logged and re-raised.
        """
        row_key = str(entity["RowKey"])
        existing = self.get(row_key)
        if existing is None:
            try:
                self._factory.execute(lambda: self._client.create_entity(entity))
                return
            except ResourceExistsError:
                # A concurrent create won the race — fall through to update.
                existing = self.get(row_key)
                if existing is None:
                    raise

        for attempt in range(2):
            try:
                self._factory.execute(
                    lambda: self._client.update_entity(
                        entity=entity, **etag_update_kwargs(existing)
                    )
                )
                return
            except HttpResponseError as exc:
                if getattr(exc, "status_code", None) == 412 and attempt == 0:
                    logger.warning(
                        "ETag conflict upserting job %s — re-reading and retrying", row_key
                    )
                    existing = self.get(row_key)
                    if existing is None:
                        self._factory.execute(lambda: self._client.create_entity(entity))
                        return
                    continue
                raise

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
