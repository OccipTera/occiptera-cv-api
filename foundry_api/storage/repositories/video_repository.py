"""Repository for the ``videos`` table (uploaded media metadata, one row/file)."""

from __future__ import annotations

from typing import Any

from azure.core.exceptions import HttpResponseError
from azure.data.tables import TableClient

from foundry_api.storage.table_client import (
    TABLE_VIDEOS,
    TableClientFactory,
    entity_etag,
    etag_update_kwargs,
)


class VideoRepository:
    def __init__(self, factory: TableClientFactory) -> None:
        self._factory = factory
        self._client: TableClient = factory.get(TABLE_VIDEOS)

    def get(self, filename: str) -> dict[str, Any] | None:
        try:
            entity = self._factory.execute(
                lambda: self._client.get_entity(
                    partition_key="videos", row_key=str(filename)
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

    def exists(self, filename: str) -> bool:
        return self.get(filename) is not None

    def list(self) -> list[dict[str, Any]]:
        entities = self._factory.execute(
            lambda: list(self._client.query_entities("PartitionKey eq 'videos'"))
        )
        return [dict(e) for e in entities]

    def upsert(self, entity: dict[str, Any]) -> None:
        existing = self.get(entity["RowKey"])
        if existing is None:
            self._factory.execute(lambda: self._client.create_entity(entity))
            return
        self._factory.execute(
            lambda: self._client.update_entity(entity=entity, **etag_update_kwargs(existing))
        )

    def delete(self, filename: str) -> None:
        try:
            self._factory.execute(
                lambda: self._client.delete_entity(
                    partition_key="videos", row_key=str(filename)
                )
            )
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 404:
                return
            raise


__all__ = ["VideoRepository"]
