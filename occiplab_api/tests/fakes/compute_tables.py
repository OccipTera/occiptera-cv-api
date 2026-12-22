"""In-memory fakes for the compute tables (ComputePools, Connectors, PairingCodes).

Same method surface and ETag semantics as the real repositories: ``get``
stamps an ``etag``, ``update_if_match`` returns ``False`` on a stale ETag,
delete is a no-op when the row is absent.
"""

from __future__ import annotations

import copy
from typing import Any


class _VersionedRows:
    """Rows keyed by (partition, row) with a per-store version counter as ETag."""

    def __init__(self) -> None:
        self._rows: dict[tuple[str, str], dict[str, Any]] = {}
        self._version = 0

    def _key(self, entity: dict[str, Any]) -> tuple[str, str]:
        return str(entity["PartitionKey"]), str(entity["RowKey"])

    def _stamp(self, row: dict[str, Any]) -> dict[str, Any]:
        self._version += 1
        row["etag"] = f"v{self._version}"
        return row

    def _with_etag(self, row: dict[str, Any]) -> dict[str, Any]:
        out = copy.deepcopy(row)
        out["etag"] = row.get("etag")
        return out

    def add(self, entity: dict[str, Any]) -> None:
        self._rows[self._key(entity)] = self._stamp(copy.deepcopy(entity))

    def get(self, partition: str, row_key: str) -> dict[str, Any] | None:
        row = self._rows.get((str(partition), str(row_key)))
        return self._with_etag(row) if row is not None else None

    def update_if_match(self, entity: dict[str, Any], etag: str | None) -> bool:
        key = self._key(entity)
        current = self._rows.get(key)
        if current is None:
            return False
        if etag is not None and current.get("etag") != etag:
            return False
        merged = {**current, **copy.deepcopy(entity)}
        merged.pop("etag", None)
        self._rows[key] = self._stamp(merged)
        return True

    def delete(self, partition: str, row_key: str) -> None:
        self._rows.pop((str(partition), str(row_key)), None)

    def all(self) -> list[dict[str, Any]]:
        return [self._with_etag(r) for r in self._rows.values()]


class FakeComputePoolRepository(_VersionedRows):
    def list_for_owner(self, owner: str) -> list[dict[str, Any]]:
        return [
            self._with_etag(row)
            for (pk, _rk), row in self._rows.items()
            if pk == str(owner)
        ]


class FakeConnectorRepository(_VersionedRows):
    def list_for_pool(self, pool_id: str) -> list[dict[str, Any]]:
        return [
            self._with_etag(row)
            for (pk, _rk), row in self._rows.items()
            if pk == str(pool_id)
        ]


class FakePairingCodeRepository(_VersionedRows):
    def get(self, code_hash: str) -> dict[str, Any] | None:  # type: ignore[override]
        return super().get(code_hash, "code")

    def delete(self, code_hash: str) -> None:  # type: ignore[override]
        super().delete(code_hash, "code")

    def list_for_user(self, user_id: int) -> list[dict[str, Any]]:
        return [
            self._with_etag(row)
            for row in self._rows.values()
            if int(row.get("userId", 0) or 0) == int(user_id)
        ]

    def list_expired_for_user(self, user_id: int, before_iso: str) -> list[dict[str, Any]]:
        return [
            self._with_etag(row)
            for row in self._rows.values()
            if int(row.get("userId", 0) or 0) == int(user_id)
            and str(row.get("expiresAt") or "") < str(before_iso)
        ]


__all__ = [
    "FakeComputePoolRepository",
    "FakeConnectorRepository",
    "FakePairingCodeRepository",
]
