"""Repository for the ``LocalWork`` table (the waiting line of a pool's machine runs).

One row per queued machine run. The row key is derived from the run (priority,
queued time, attempt), so writing it again is an idempotent upsert: a lost row
is repaired by writing the same key, never by creating a second one.
"""

from __future__ import annotations

from typing import Any

from azure.core.exceptions import HttpResponseError
from azure.data.tables import TableClient

from occiplab_api.storage.table_client import TABLE_LOCAL_WORK, TableClientFactory


class LocalWorkRepository:
    def __init__(self, factory: TableClientFactory) -> None:
        self._factory = factory
        self._client: TableClient = factory.get(TABLE_LOCAL_WORK)

    def add(self, entity: dict[str, Any]) -> None:
        """Upsert the row (create or replace). The key comes from the run, so a repair write is a no-op."""
        self._factory.execute(lambda: self._client.upsert_entity(entity))

    def get(self, pool_id: str, row_key: str) -> dict[str, Any] | None:
        try:
            return dict(
                self._factory.execute(
                    lambda: self._client.get_entity(partition_key=str(pool_id), row_key=str(row_key))
                )
            )
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 404:
                return None
            raise

    def list_for_pool(self, pool_id: str) -> list[dict[str, Any]]:
        """The pool's waiting line in row-key order (priority, then oldest first)."""
        rows = self._factory.execute(
            lambda: list(self._client.query_entities("PartitionKey eq @pk", parameters={"pk": str(pool_id)}))
        )
        return sorted((dict(r) for r in rows), key=lambda r: str(r.get("RowKey", "")))

    def delete(self, pool_id: str, row_key: str) -> None:
        """Delete the row; a missing row is not an error."""
        try:
            self._factory.execute(
                lambda: self._client.delete_entity(partition_key=str(pool_id), row_key=str(row_key))
            )
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) != 404:
                raise


__all__ = ["LocalWorkRepository"]
