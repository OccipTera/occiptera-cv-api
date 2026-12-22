"""Repository for the ``jobreview`` table (dataset review state, one row/job)."""

from __future__ import annotations

from typing import Any

from azure.core.exceptions import HttpResponseError
from azure.data.tables import TableClient

from occiplab_api.storage.table_client import (
    TABLE_JOB_REVIEW,
    TableClientFactory,
    entity_etag,
    etag_update_kwargs,
)


class ReviewRepository:
    def __init__(self, factory: TableClientFactory) -> None:
        self._factory = factory
        self._client: TableClient = factory.get(TABLE_JOB_REVIEW)

    def get(self, job_id: str) -> dict[str, Any] | None:
        try:
            entity = self._factory.execute(
                lambda: self._client.get_entity(
                    partition_key=str(job_id), row_key="review"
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

    def list(self) -> list[dict[str, Any]]:
        """Every review row (one per job that has review state)."""
        rows = self._factory.execute(lambda: list(self._client.query_entities("RowKey eq 'review'")))
        return [dict(row) for row in rows]

    def upsert(self, entity: dict[str, Any]) -> None:
        existing = self.get(entity["PartitionKey"])
        if existing is None:
            self._factory.execute(lambda: self._client.create_entity(entity))
            return
        self._factory.execute(
            lambda: self._client.update_entity(entity=entity, **etag_update_kwargs(existing))
        )

    def delete(self, job_id: str) -> None:
        try:
            self._factory.execute(
                lambda: self._client.delete_entity(
                    partition_key=str(job_id), row_key="review"
                )
            )
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 404:
                return
            raise


__all__ = ["ReviewRepository"]
