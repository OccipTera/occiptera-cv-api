"""Repository for the ``QualityIssues`` table (quality-check findings and review state, one row per job).

The table used to be called ``JobReannotations``. Rows are copied across at start-up (``storage/migrations.py``), and until the
old table is dropped on purpose a read that finds nothing in the new table looks in the old one, so a row the copy has not
reached yet (or one written by a replica still running the old code) is not lost. Writes go to the new table only.
"""

from __future__ import annotations

from functools import partial
from typing import Any

from azure.core.exceptions import HttpResponseError
from azure.data.tables import TableClient

from occiplab_api.storage.table_client import (
    LEGACY_TABLE_JOB_REANNOTATION,
    TABLE_JOB_REANNOTATION,
    TableClientFactory,
    entity_etag,
    etag_update_kwargs,
)

ROW_KEY = "reannotation"


def table_is_missing(exc: HttpResponseError) -> bool:
    """True when a 404 means the whole table does not exist (as opposed to one row).

    The service names it ``TableNotFound`` in the error code and in the message; the SDK's own ``error_code`` may be an enum,
    so look at both.
    """
    if getattr(exc, "status_code", None) != 404:
        return False
    code = getattr(exc, "error_code", "")
    return "tablenotfound" in f"{getattr(code, 'value', code)} {exc}".lower().replace("_", "")


class ReannotationRepository:
    def __init__(self, factory: TableClientFactory) -> None:
        self._factory = factory
        self._client: TableClient = factory.get(TABLE_JOB_REANNOTATION)
        self._legacy: TableClient = factory.get(LEGACY_TABLE_JOB_REANNOTATION)
        # None = not known yet; False = the old table does not exist (so there is nothing to fall back to).
        self._legacy_exists: bool | None = None

    def _read(self, client: TableClient, job_id: str) -> dict[str, Any] | None:
        entity = self._factory.execute(lambda: client.get_entity(partition_key=str(job_id), row_key=ROW_KEY))
        row = dict(entity)
        etag = entity_etag(entity)
        if etag is not None:
            row["etag"] = etag
        return row

    def _get_new(self, job_id: str) -> dict[str, Any] | None:
        try:
            return self._read(self._client, job_id)
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 404:
                return None
            raise

    def _get_legacy(self, job_id: str) -> dict[str, Any] | None:
        if self._legacy_exists is False:
            return None
        try:
            row = self._read(self._legacy, job_id)
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) != 404:
                raise
            if table_is_missing(exc):
                self._legacy_exists = False
            return None
        self._legacy_exists = True
        return row

    def get(self, job_id: str) -> dict[str, Any] | None:
        row = self._get_new(job_id)
        if row is not None:
            return row
        legacy = self._get_legacy(job_id)
        if legacy is not None:
            legacy.pop("etag", None)  # a version of the old table's row means nothing in the new table
        return legacy

    def upsert(self, entity: dict[str, Any]) -> None:
        # Compare with the NEW table only: a row that exists just in the old table is created fresh here.
        existing = self._get_new(entity["PartitionKey"])
        if existing is None:
            self._factory.execute(lambda: self._client.create_entity(entity))
            return
        self._factory.execute(
            lambda: self._client.update_entity(entity=entity, **etag_update_kwargs(existing))
        )

    def delete(self, job_id: str) -> None:
        """Remove the job's row from both tables (a row left in the old one would reappear through the fallback)."""
        clients = [self._client] if self._legacy_exists is False else [self._client, self._legacy]
        for client in clients:
            try:
                self._factory.execute(partial(client.delete_entity, partition_key=str(job_id), row_key=ROW_KEY))
            except HttpResponseError as exc:
                if getattr(exc, "status_code", None) == 404:
                    continue
                raise


__all__ = ["ReannotationRepository", "table_is_missing"]
