"""Repository for the ``appcounters`` table (monotonic counters).

Azure Table has no atomic increment, so allocation is a read-modify-write with
ETag optimistic concurrency and a bounded retry. At this scale (a single API
process, rare allocations) conflicts are near-zero; the retry makes it correct
if the API ever scales out.
"""

from __future__ import annotations

import logging
from typing import Any

from azure.core.exceptions import HttpResponseError
from azure.data.tables import TableClient

from occiplab_api.storage import entities
from occiplab_api.storage.table_client import (
    TABLE_APP_COUNTERS,
    TableClientFactory,
    entity_etag,
    etag_update_kwargs,
)

logger = logging.getLogger(__name__)

# Bounded retry for the allocation read-modify-write.
_ALLOCATE_MAX_ATTEMPTS = 5


class CounterRepository:
    def __init__(self, factory: TableClientFactory) -> None:
        self._factory = factory
        self._client: TableClient = factory.get(TABLE_APP_COUNTERS)

    def get(self, name: str) -> int | None:
        try:
            entity = self._factory.execute(
                lambda: self._client.get_entity(partition_key="counters", row_key=str(name))
            )
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 404:
                return None
            raise
        return entities.counter_from_entity(entity)

    def set(self, name: str, value: int) -> None:
        """Create-or-update a counter to an absolute value."""
        entity = entities.counter_to_entity(name, value)
        existing = self._get_entity(name)
        if existing is None:
            self._factory.execute(lambda: self._client.create_entity(entity))
            return
        self._factory.execute(
            lambda: self._client.update_entity(entity=entity, **etag_update_kwargs(existing))
        )

    def _get_entity(self, name: str) -> dict[str, Any] | None:
        try:
            entity = self._factory.execute(
                lambda: self._client.get_entity(partition_key="counters", row_key=str(name))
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

    def allocate(self, name: str, default: int) -> int:
        """Hand out the next value and advance the counter (ETag-retried).

        Returns the value just handed out and stores ``value + 1``. When the
        counter row does not yet exist it is created at ``default + 1`` and
        ``default`` is returned.
        """
        for attempt in range(_ALLOCATE_MAX_ATTEMPTS):
            existing = self._get_entity(name)
            if existing is None:
                try:
                    self._factory.execute(
                        lambda: self._client.create_entity(
                            entities.counter_to_entity(name, default + 1)
                        )
                    )
                    return default
                except HttpResponseError as exc:
                    if getattr(exc, "status_code", None) == 409:
                        # A concurrent create won — loop to read it back.
                        continue
                    raise
            current = entities.counter_from_entity(existing)
            update_kwargs = etag_update_kwargs(existing)
            try:
                self._factory.execute(
                    lambda: self._client.update_entity(
                        entity=entities.counter_to_entity(name, current + 1),
                        **update_kwargs,
                    )
                )
                return current
            except HttpResponseError as exc:
                if getattr(exc, "status_code", None) == 412:
                    logger.warning(
                        "Counter %s allocation conflict (attempt %d) — retrying",
                        name,
                        attempt + 1,
                    )
                    continue
                raise
        raise RuntimeError(f"Could not allocate counter {name} after {_ALLOCATE_MAX_ATTEMPTS} attempts")


__all__ = ["CounterRepository"]
