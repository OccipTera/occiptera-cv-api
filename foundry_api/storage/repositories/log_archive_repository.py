"""Repository for the ``LogArchives`` table (plan CENTRALIZED-LOGGING-PLAN.md §3.9).

One row per archived log segment. Retrieval is always per-job, so the
partition key is ``job_{job_id}`` and the row key is the segment's start
ULID — a partition scan is therefore a chronological time-range query.

All methods are synchronous; callers (the archiver / retrieval service) run
them via ``asyncio.to_thread`` so the event loop is never blocked.
"""

from __future__ import annotations

from typing import Any

from azure.core.exceptions import HttpResponseError
from azure.data.tables import TableClient

from foundry_api.storage.table_client import (
    TABLE_LOG_ARCHIVES,
    TableClientFactory,
    entity_etag,
    etag_update_kwargs,
)


def partition_key_for(job_id: str) -> str:
    """The ``LogArchives`` partition key for a job (retrieval is per-job)."""
    return f"job_{job_id}"


class LogArchiveRepository:
    def __init__(self, factory: TableClientFactory) -> None:
        self._factory = factory
        self._client: TableClient = factory.get(TABLE_LOG_ARCHIVES)

    def upsert_segment(self, job_id: str, row: dict[str, Any]) -> None:
        """Insert or overwrite one archive-segment row (idempotent by key).

        ``row`` must carry ``RowKey`` (the segment start ULID) plus the
        index columns. The partition key is derived from ``job_id`` so the
        caller cannot address another job's partition.
        """
        entity = dict(row)
        entity["PartitionKey"] = partition_key_for(job_id)
        existing = self.get_segment(job_id, str(entity["RowKey"]))
        if existing is None:
            self._factory.execute(lambda: self._client.create_entity(entity))
            return
        self._factory.execute(
            lambda: self._client.update_entity(
                entity=entity, **etag_update_kwargs(existing)
            )
        )

    def get_segment(self, job_id: str, row_key: str) -> dict[str, Any] | None:
        try:
            entity = self._factory.execute(
                lambda: self._client.get_entity(
                    partition_key=partition_key_for(job_id), row_key=row_key
                )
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

    def list_segments(self, job_id: str) -> list[dict[str, Any]]:
        """All archive-segment rows for a job, oldest first.

        RowKey is the segment start ULID, so the table's natural key order
        is chronological — no explicit sort is needed for a time-range query.
        """
        entities = self._factory.execute(
            lambda: list(
                self._client.query_entities(
                    f"PartitionKey eq '{partition_key_for(job_id)}'"
                )
            )
        )
        rows = [dict(e) for e in entities]
        rows.sort(key=lambda r: str(r.get("RowKey", "")))
        return rows

    def delete_job(self, job_id: str) -> int:
        """Delete every archive-segment row for a job. Returns the count."""
        deleted = 0
        for row in self.list_segments(job_id):
            try:
                self._factory.execute(
                    lambda r=row["RowKey"]: self._client.delete_entity(
                        partition_key=partition_key_for(job_id), row_key=r
                    )
                )
                deleted += 1
            except HttpResponseError as exc:
                if getattr(exc, "status_code", None) == 404:
                    continue
                raise
        return deleted


__all__ = ["LogArchiveRepository", "partition_key_for"]
