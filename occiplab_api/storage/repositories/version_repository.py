"""Repository for the ``DatasetVersions`` table (one row per published version, partitioned by job).

All methods are synchronous; services call them via ``asyncio.to_thread``.
"""

from __future__ import annotations

from typing import Any

from azure.core.exceptions import HttpResponseError
from azure.data.tables import EdmType, EntityProperty, TableClient, UpdateMode

from occiplab_api.storage.table_client import TABLE_DATASET_VERSIONS, TableClientFactory


# A version's total size can be larger than 2 GiB. The SDK sends a plain int as
# Edm.Int32, so the column is written as Edm.Int64, and it reads an Int64 column
# back as an ``EntityProperty``. Both are handled here, so callers only ever see
# plain ints (the same way the video repository handles its ``sizeBytes``).
def _to_table(entity: dict[str, Any]) -> dict[str, Any]:
    out = dict(entity)
    if out.get("sizeBytes") is not None:
        out["sizeBytes"] = EntityProperty(int(out["sizeBytes"]), EdmType.INT64)
    return out


def _from_table(entity: Any) -> dict[str, Any]:
    row = dict(entity)
    if isinstance(row.get("sizeBytes"), EntityProperty):
        row["sizeBytes"] = int(row["sizeBytes"].value)
    return row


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
        return _from_table(entity)

    def list(self, job_id: str) -> list[dict[str, Any]]:
        """Every version row of a job (single-partition query), unordered."""
        rows = self._factory.execute(
            lambda: list(self._client.query_entities("PartitionKey eq @pk", parameters={"pk": str(job_id)}))
        )
        return [_from_table(row) for row in rows]

    def upsert(self, entity: dict[str, Any]) -> None:
        self._factory.execute(lambda: self._client.upsert_entity(entity=_to_table(entity)))

    def update_size(self, job_id: str, version_id: str, size_bytes: int) -> bool:
        """Merge the size into an existing row; False when the row is gone.

        Never upserts: a version deleted meanwhile must not come back.
        """
        try:
            self._factory.execute(
                lambda: self._client.update_entity(
                    entity={
                        "PartitionKey": str(job_id),
                        "RowKey": str(version_id),
                        "sizeBytes": EntityProperty(int(size_bytes), EdmType.INT64),
                    },
                    mode=UpdateMode.MERGE,
                )
            )
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 404:
                return False
            raise
        return True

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
