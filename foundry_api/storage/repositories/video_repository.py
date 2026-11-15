"""Repository for the ``videos`` table (uploaded media metadata, one row/file)."""

from __future__ import annotations

import builtins  # the class has a method called `list`, which hides the built-in inside it
from typing import Any

from azure.core.exceptions import HttpResponseError
from azure.data.tables import TableClient, UpdateMode

from foundry_api.storage.table_client import (
    TABLE_VIDEOS,
    TableClientFactory,
    entity_etag,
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

    def list_for_job(self, job_id: str) -> builtins.list[dict[str, Any]]:
        """The video rows of one job. The filter runs in the service, so only that job's rows travel."""
        safe = str(job_id).replace("'", "''")
        entities = self._factory.execute(
            lambda: list(self._client.query_entities(f"PartitionKey eq 'videos' and jobId eq '{safe}'"))
        )
        return [dict(e) for e in entities]

    def list_in_progress(self) -> builtins.list[dict[str, Any]]:
        """Uploads still being sent (every user's): the set a quota check needs, without reading every video."""
        entities = self._factory.execute(
            lambda: list(self._client.query_entities("PartitionKey eq 'videos' and status eq 'uploading'"))
        )
        return [dict(e) for e in entities]

    def upsert(self, entity: dict[str, Any]) -> None:
        self._factory.execute(
            lambda: self._client.upsert_entity(entity=entity, mode=UpdateMode.MERGE)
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
