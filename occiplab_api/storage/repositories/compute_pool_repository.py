"""Repository for the ``ComputePools`` table (one personal pool per user).

PartitionKey ``user:{userId}``, RowKey ``poolId``. A user's pool is created
the first time they pair a machine; every read in the hot path is a point
read or a single-partition query.
"""

from __future__ import annotations

from typing import Any

from azure.core import MatchConditions
from azure.core.exceptions import HttpResponseError
from azure.data.tables import TableClient, UpdateMode

from occiplab_api.storage.table_client import TABLE_COMPUTE_POOLS, TableClientFactory, entity_etag


class ComputePoolRepository:
    def __init__(self, factory: TableClientFactory) -> None:
        self._factory = factory
        self._client: TableClient = factory.get(TABLE_COMPUTE_POOLS)

    def add(self, entity: dict[str, Any]) -> None:
        """Upsert the pool row (a repair write hits the same key)."""
        self._factory.execute(lambda: self._client.upsert_entity(entity))

    def get(self, owner: str, pool_id: str) -> dict[str, Any] | None:
        try:
            entity = self._factory.execute(
                lambda: self._client.get_entity(partition_key=str(owner), row_key=str(pool_id))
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

    def update_if_match(self, entity: dict[str, Any], etag: str | None) -> bool:
        """Conditional update. ``False`` when someone else changed the row first."""
        try:
            if etag is None:
                self._factory.execute(lambda: self._client.update_entity(entity=entity, mode=UpdateMode.MERGE))
            else:
                self._factory.execute(
                    lambda: self._client.update_entity(
                        entity=entity,
                        mode=UpdateMode.MERGE,
                        etag=etag,
                        match_condition=MatchConditions.IfNotModified,
                    )
                )
            return True
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 412:
                return False
            raise

    def delete(self, owner: str, pool_id: str) -> None:
        """Delete the row; a missing row is not an error."""
        try:
            self._factory.execute(
                lambda: self._client.delete_entity(partition_key=str(owner), row_key=str(pool_id))
            )
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) != 404:
                raise

    def list_for_owner(self, owner: str) -> list[dict[str, Any]]:
        """The owner's pools (one today; the partition is small)."""
        rows = self._factory.execute(
            lambda: list(self._client.query_entities("PartitionKey eq @pk", parameters={"pk": str(owner)}))
        )
        out = []
        for r in rows:
            row = dict(r)
            etag = entity_etag(r)
            if etag is not None:
                row["etag"] = etag
            out.append(row)
        return out


__all__ = ["ComputePoolRepository"]
