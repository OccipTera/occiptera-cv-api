"""Repository for the ``Datasets`` table (one row per named, published dataset).

Rows share one partition (like jobs); the owner is a column. All methods are synchronous; services call them via
``asyncio.to_thread``.
"""

from __future__ import annotations

from typing import Any

from azure.core.exceptions import HttpResponseError
from azure.data.tables import TableClient

from occiplab_api.storage.table_client import TABLE_DATASETS, TableClientFactory

PARTITION = "datasets"


class DatasetRepository:
    def __init__(self, factory: TableClientFactory) -> None:
        self._factory = factory
        self._client: TableClient = factory.get(TABLE_DATASETS)

    def get(self, dataset_id: str) -> dict[str, Any] | None:
        try:
            entity = self._factory.execute(
                lambda: self._client.get_entity(partition_key=PARTITION, row_key=str(dataset_id))
            )
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 404:
                return None
            raise
        return dict(entity)

    def list_for_owner(self, owner_user_id: int) -> list[dict[str, Any]]:
        rows = self._factory.execute(
            lambda: list(self._client.query_entities(
                "PartitionKey eq @pk and ownerUserId eq @owner",
                parameters={"pk": PARTITION, "owner": int(owner_user_id)},
            ))
        )
        return [dict(row) for row in rows]

    def list_all(self) -> list[dict[str, Any]]:
        rows = self._factory.execute(
            lambda: list(self._client.query_entities("PartitionKey eq @pk", parameters={"pk": PARTITION}))
        )
        return [dict(row) for row in rows]

    def upsert(self, entity: dict[str, Any]) -> None:
        self._factory.execute(lambda: self._client.upsert_entity(entity=entity))

    def delete(self, dataset_id: str) -> None:
        try:
            self._factory.execute(
                lambda: self._client.delete_entity(partition_key=PARTITION, row_key=str(dataset_id))
            )
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 404:
                return
            raise


__all__ = ["DatasetRepository"]
