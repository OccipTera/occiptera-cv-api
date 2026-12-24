"""Repository for the ``videos`` table (uploaded media metadata, one row/file)."""

from __future__ import annotations

import builtins  # the class has a method called `list`, which hides the built-in inside it
from typing import Any

from azure.core.exceptions import HttpResponseError
from azure.data.tables import EdmType, EntityProperty, TableClient, UpdateMode

from occiplab_api.storage.table_client import (
    TABLE_VIDEOS,
    TableClientFactory,
    entity_etag,
)

# A video can be larger than 2 GiB. The SDK sends a plain int as Edm.Int32, so
# these columns are written as Edm.Int64, and it reads an Int64 column back as an
# ``EntityProperty``. Both are handled here, so callers only ever see plain ints.
_INT64_COLUMNS = ("sizeBytes", "bitRate")


def _to_table(entity: dict[str, Any]) -> dict[str, Any]:
    out = dict(entity)
    for name in _INT64_COLUMNS:
        if out.get(name) is not None:
            out[name] = EntityProperty(int(out[name]), EdmType.INT64)
    return out


def _from_table(entity: Any) -> dict[str, Any]:
    row = dict(entity)
    for name in _INT64_COLUMNS:
        if isinstance(row.get(name), EntityProperty):
            row[name] = int(row[name].value)
    return row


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
        row = _from_table(entity)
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
        return [_from_table(e) for e in entities]

    def list_for_job(self, job_id: str) -> builtins.list[dict[str, Any]]:
        """The video rows of one job. The filter runs in the service, so only that job's rows travel."""
        safe = str(job_id).replace("'", "''")
        entities = self._factory.execute(
            lambda: list(self._client.query_entities(f"PartitionKey eq 'videos' and jobId eq '{safe}'"))
        )
        return [_from_table(e) for e in entities]

    def list_in_progress(self) -> builtins.list[dict[str, Any]]:
        """Uploads still being sent (every user's): the set a quota check needs, without reading every video."""
        entities = self._factory.execute(
            lambda: list(self._client.query_entities("PartitionKey eq 'videos' and status eq 'uploading'"))
        )
        return [_from_table(e) for e in entities]

    def upsert(self, entity: dict[str, Any]) -> None:
        row = _to_table(entity)
        self._factory.execute(
            lambda: self._client.upsert_entity(entity=row, mode=UpdateMode.MERGE)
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
