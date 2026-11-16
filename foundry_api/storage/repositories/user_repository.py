"""Repository for the ``users`` table (one row per internal user).

All methods are synchronous; services call them via ``asyncio.to_thread``.
Updates use ETag optimistic concurrency (profile edits, status changes).
"""

from __future__ import annotations

import logging
from typing import Any

from azure.core.exceptions import HttpResponseError
from azure.data.tables import TableClient

from foundry_api.storage.table_client import (
    TABLE_USERS,
    TableClientFactory,
    entity_etag,
    etag_update_kwargs,
)

logger = logging.getLogger(__name__)


class UserRepository:
    def __init__(self, factory: TableClientFactory) -> None:
        self._factory = factory
        self._client: TableClient = factory.get(TABLE_USERS)

    def get(self, user_id: int | str) -> dict[str, Any] | None:
        """Return the raw entity for a user (with ``etag``), or ``None``."""
        try:
            entity = self._factory.execute(
                lambda: self._client.get_entity(
                    partition_key="users", row_key=str(user_id)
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

    def create(self, entity: dict[str, Any]) -> None:
        """Create a user row. Raises ``ResourceExistsError`` on duplicate."""
        self._factory.execute(lambda: self._client.create_entity(entity))

    def update(self, entity: dict[str, Any]) -> None:
        """Update a user row with ETag optimistic concurrency (single retry)."""
        row_key = str(entity["RowKey"])
        existing = self.get(row_key)
        if existing is None:
            # Created concurrently between get and update — create it.
            self._factory.execute(lambda: self._client.create_entity(entity))
            return
        for attempt in range(2):
            try:
                self._factory.execute(
                    lambda: self._client.update_entity(
                        entity=entity, **etag_update_kwargs(existing)
                    )
                )
                return
            except HttpResponseError as exc:
                if getattr(exc, "status_code", None) == 412 and attempt == 0:
                    logger.warning(
                        "ETag conflict updating user %s — re-reading and retrying",
                        row_key,
                    )
                    existing = self.get(row_key)
                    if existing is None:
                        self._factory.execute(
                            lambda: self._client.create_entity(entity)
                        )
                        return
                    continue
                raise

    def list_recent(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return up to ``limit`` user rows, most recently created first.

        Used to adopt the newest orphaned user on a partial-failure retry
        (plan §2.5). A single-partition query; the table is small.
        """
        result = self._factory.execute(
            lambda: list(self._client.query_entities("PartitionKey eq 'users'"))
        )
        rows = [dict(e) for e in result]
        rows.sort(key=lambda r: str(r.get("createdAt") or ""), reverse=True)
        return rows[:limit]


__all__ = ["UserRepository"]
