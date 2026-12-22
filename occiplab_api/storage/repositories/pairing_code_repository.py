"""Repository for the ``PairingCodes`` table (one-time pairing codes).

PartitionKey ``codeHash``, RowKey ``"code"`` — a lookup by the code's hash is
a point read, and the code itself is never stored. The table is small (a few
rows per user, ten-minute life), so the per-user and expiry queries are plain
filtered queries.
"""

from __future__ import annotations

from typing import Any

from azure.core import MatchConditions
from azure.core.exceptions import HttpResponseError
from azure.data.tables import TableClient, UpdateMode

from occiplab_api.storage.table_client import TABLE_PAIRING_CODES, TableClientFactory, entity_etag


class PairingCodeRepository:
    def __init__(self, factory: TableClientFactory) -> None:
        self._factory = factory
        self._client: TableClient = factory.get(TABLE_PAIRING_CODES)

    def add(self, entity: dict[str, Any]) -> None:
        """Upsert the code row."""
        self._factory.execute(lambda: self._client.upsert_entity(entity))

    def get(self, code_hash: str) -> dict[str, Any] | None:
        try:
            entity = self._factory.execute(
                lambda: self._client.get_entity(partition_key=str(code_hash), row_key="code")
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

    def delete(self, code_hash: str) -> None:
        """Delete the row; a missing row is not an error."""
        try:
            self._factory.execute(
                lambda: self._client.delete_entity(partition_key=str(code_hash), row_key="code")
            )
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) != 404:
                raise

    def list_for_user(self, user_id: int) -> list[dict[str, Any]]:
        """The user's codes (at most a handful; the table is small)."""
        rows = self._factory.execute(
            lambda: list(
                self._client.query_entities("userId eq @uid", parameters={"uid": int(user_id)})
            )
        )
        out = []
        for r in rows:
            row = dict(r)
            etag = entity_etag(r)
            if etag is not None:
                row["etag"] = etag
            out.append(row)
        return out

    def list_expired_for_user(self, user_id: int, before_iso: str) -> list[dict[str, Any]]:
        """The user's codes whose expiry is before ``before_iso`` (ISO strings compare in order)."""
        rows = self._factory.execute(
            lambda: list(
                self._client.query_entities(
                    "userId eq @uid and expiresAt lt @exp",
                    parameters={"uid": int(user_id), "exp": str(before_iso)},
                )
            )
        )
        out = []
        for r in rows:
            row = dict(r)
            etag = entity_etag(r)
            if etag is not None:
                row["etag"] = etag
            out.append(row)
        return out


__all__ = ["PairingCodeRepository"]
