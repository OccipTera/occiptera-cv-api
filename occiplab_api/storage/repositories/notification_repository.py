"""Repository for the ``Notifications`` table (one row per notification, partitioned by user, newest first by row key).

All methods are synchronous; services call them via ``asyncio.to_thread``.
"""

from __future__ import annotations

from typing import Any

from azure.core.exceptions import HttpResponseError
from azure.data.tables import TableClient

from occiplab_api.storage.table_client import TABLE_NOTIFICATIONS, TableClientFactory


class NotificationRepository:
    def __init__(self, factory: TableClientFactory) -> None:
        self._factory = factory
        self._client: TableClient = factory.get(TABLE_NOTIFICATIONS)

    def list(self, user_id: int) -> list[dict[str, Any]]:
        """Every notification row of a user, newest first. A user keeps few (the service prunes), so this is one small query."""
        rows = self._factory.execute(
            lambda: list(self._client.query_entities("PartitionKey eq @pk", parameters={"pk": str(user_id)}))
        )
        return sorted((dict(r) for r in rows), key=lambda r: str(r["RowKey"]))

    def get(self, user_id: int, row_key: str) -> dict[str, Any] | None:
        try:
            entity = self._factory.execute(lambda: self._client.get_entity(partition_key=str(user_id), row_key=str(row_key)))
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 404:
                return None
            raise
        return dict(entity)

    def upsert(self, entity: dict[str, Any]) -> None:
        self._factory.execute(lambda: self._client.upsert_entity(entity=entity))

    def delete(self, user_id: int, row_key: str) -> None:
        try:
            self._factory.execute(lambda: self._client.delete_entity(partition_key=str(user_id), row_key=str(row_key)))
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 404:
                return
            raise


__all__ = ["NotificationRepository"]
