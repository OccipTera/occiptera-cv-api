"""Repository for the ``DatasetVersions`` table (one row per published version, partitioned by job).

All methods are synchronous; services call them via ``asyncio.to_thread``.
"""

from __future__ import annotations

from typing import Any

from azure.core.exceptions import HttpResponseError
from azure.data.tables import TableClient

from foundry_api.storage.table_client import TABLE_DATASET_VERSIONS, TableClientFactory


class DatasetVersionRepository:
    def __init__(self, factory: TableClientFactory) -> None:
        self._factory = factory
        self._client: TableClient = factory.get(TABLE_DATASET_VERSIONS)

    def get(self, job_id: str, version_id: str) -> dict[str, Any] | None:
        try:
            entity = self._factory.execute(
                lambda: self._client.get_entity(partition_key=str(job_id), row_key=str(version_id))
            )
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 404:
                return None
            raise
        return dict(entity)

    def list(self, job_id: str) -> list[dict[str, Any]]:
        """Every version row of a job (single-partition query), unordered."""
        rows = self._factory.execute(
            lambda: list(self._client.query_entities("PartitionKey eq @pk", parameters={"pk": str(job_id)}))
        )
        return [dict(row) for row in rows]

    def upsert(self, entity: dict[str, Any]) -> None:
        self._factory.execute(lambda: self._client.upsert_entity(entity=entity))

    def delete(self, job_id: str, version_id: str) -> None:
        try:
            self._factory.execute(
                lambda: self._client.delete_entity(partition_key=str(job_id), row_key=str(version_id))
            )
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 404:
                return
            raise

    def delete_by_job(self, job_id: str) -> None:
        for row in self.list(job_id):
            self.delete(job_id, str(row["RowKey"]))


__all__ = ["DatasetVersionRepository"]
