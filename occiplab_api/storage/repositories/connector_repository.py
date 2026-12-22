"""Repository for the ``Connectors`` table (one row per paired machine).

PartitionKey ``poolId``, RowKey ``connectorId``. The credential is stored as
a SHA-256 hash only; the row's ETag guards the pairing write so two
simultaneous pairs of the same code cannot both win.
"""

from __future__ import annotations

from typing import Any

from azure.core import MatchConditions
from azure.core.exceptions import HttpResponseError
from azure.data.tables import TableClient, UpdateMode

from occiplab_api.storage.table_client import TABLE_CONNECTORS, TableClientFactory, entity_etag


class ConnectorRepository:
    def __init__(self, factory: TableClientFactory) -> None:
        self._factory = factory
        self._client: TableClient = factory.get(TABLE_CONNECTORS)

    def add(self, entity: dict[str, Any]) -> None:
        """Upsert the connector row."""
        self._factory.execute(lambda: self._client.upsert_entity(entity))

    def get(self, pool_id: str, connector_id: str) -> dict[str, Any] | None:
        try:
            entity = self._factory.execute(
                lambda: self._client.get_entity(partition_key=str(pool_id), row_key=str(connector_id))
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

    def delete(self, pool_id: str, connector_id: str) -> None:
        """Delete the row; a missing row is not an error."""
        try:
            self._factory.execute(
                lambda: self._client.delete_entity(partition_key=str(pool_id), row_key=str(connector_id))
            )
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) != 404:
                raise

    def list_for_pool(self, pool_id: str) -> list[dict[str, Any]]:
        """The pool's machines (small; the partition is one user's machines)."""
        rows = self._factory.execute(
            lambda: list(self._client.query_entities("PartitionKey eq @pk", parameters={"pk": str(pool_id)}))
        )
        out = []
        for r in rows:
            row = dict(r)
            etag = entity_etag(r)
            if etag is not None:
                row["etag"] = etag
            out.append(row)
        return out


__all__ = ["ConnectorRepository"]
