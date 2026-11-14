"""Repository for the ``userIdentities`` table (external identity -> user).

One row per verified ``(issuer, subject)`` pair. ``create`` is the
duplicate-registration guard: Table Storage has no unique constraints, so a
concurrent first-login race is resolved by the caller catching the 409
(``ResourceExistsError``) and re-reading the winner's row (plan §2.5).
"""

from __future__ import annotations

import logging
from typing import Any

from azure.core.exceptions import HttpResponseError
from azure.data.tables import TableClient

from foundry_api.storage import entities
from foundry_api.storage.table_client import (
    TABLE_USER_IDENTITIES,
    TableClientFactory,
)

logger = logging.getLogger(__name__)


class UserIdentitiesRepository:
    def __init__(self, factory: TableClientFactory) -> None:
        self._factory = factory
        self._client: TableClient = factory.get(TABLE_USER_IDENTITIES)

    @staticmethod
    def _partition_key(issuer: str) -> str:
        return entities._issuer_partition_key(issuer)

    def get(self, issuer: str, subject: str) -> dict[str, Any] | None:
        """Return the identity row for ``(issuer, subject)``, or ``None``."""
        try:
            entity = self._factory.execute(
                lambda: self._client.get_entity(
                    partition_key=self._partition_key(issuer),
                    row_key=str(subject),
                )
            )
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 404:
                return None
            raise
        return dict(entity)

    def create(self, entity: dict[str, Any]) -> None:
        """Create an identity row.

        Raises ``ResourceExistsError`` (HTTP 409) when the ``(issuer,
        subject)`` pair already exists — the caller resolves the race.
        """
        self._factory.execute(lambda: self._client.create_entity(entity))

    def list_by_user(self, user_id: int) -> list[dict[str, Any]]:
        """Return every identity mapped to ``user_id`` (all partitions).

        Cross-partition query; only used for admin/debugging, not the hot
        resolve path.
        """
        result = self._factory.execute(
            lambda: list(
                self._client.query_entities(f"userId eq {int(user_id)}")
            )
        )
        return [dict(e) for e in result]


__all__ = ["UserIdentitiesRepository"]
