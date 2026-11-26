"""The rows of the compute tables (design 01 §3), and how they map to table entities.

``ComputePools``  PartitionKey ``user:{userId}``, RowKey ``poolId``
``Connectors``    PartitionKey ``poolId``, RowKey ``connectorId``
``PairingCodes``  PartitionKey ``codeHash``, RowKey ``"code"``

Every column has a default, so a row written by an older release still reads.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

ONLINE_WINDOW = timedelta(seconds=90)
CONNECTOR_STATUSES = ("idle", "busy", "paused", "revoked")


def _iso(value: datetime | None) -> str:
    return value.isoformat() if value else ""


def _parse(value: Any) -> datetime | None:
    return datetime.fromisoformat(str(value)) if value else None


def owner_key(user_id: int) -> str:
    return f"user:{int(user_id)}"


@dataclass
class PoolRecord:
    pool_id: str
    owner: str
    name: str = "My machines"
    kind: str = "personal"
    created_at: datetime | None = None
    etag: str | None = None

    def to_entity(self) -> dict[str, Any]:
        return {
            "PartitionKey": self.owner, "RowKey": self.pool_id, "name": self.name, "kind": self.kind,
            "createdAt": _iso(self.created_at),
        }

    @classmethod
    def from_entity(cls, e: dict[str, Any]) -> "PoolRecord":
        return cls(
            pool_id=str(e["RowKey"]), owner=str(e["PartitionKey"]), name=str(e.get("name") or "My machines"),
            kind=str(e.get("kind") or "personal"), created_at=_parse(e.get("createdAt")), etag=e.get("etag"),
        )


@dataclass
class ConnectorRecord:
    connector_id: str
    pool_id: str
    user_id: int
    name: str = ""
    os: str = ""
    os_version: str = ""
    arch: str = ""
    connector_version: str = ""
    credential_hash: str = ""
    credential_created_at: datetime | None = None
    capabilities: dict[str, Any] = field(default_factory=dict)
    capabilities_hash: str = ""
    # Which workload kinds the server may send this machine; None = never set (the descriptors' ``machine_default``).
    allowed_kinds: list[str] | None = None
    last_seen_at: datetime | None = None
    status: str = "idle"            # idle | busy | paused | revoked (as last reported, or set by the server)
    busy_until: datetime | None = None   # set after repeated releases: no work until then
    preparing: dict[str, Any] = field(default_factory=dict)
    # What the machine reported it is running (job and attempt ids), and how many runs in a row it gave back unstarted.
    running: list[dict[str, Any]] = field(default_factory=list)
    release_streak: int = 0
    created_at: datetime | None = None
    revoked_at: datetime | None = None
    etag: str | None = None

    @property
    def revoked(self) -> bool:
        return self.status == "revoked" or self.revoked_at is not None

    def online(self, now: datetime | None = None) -> bool:
        if self.revoked or self.last_seen_at is None:
            return False
        return (now or datetime.now(timezone.utc)) - self.last_seen_at <= ONLINE_WINDOW

    def to_entity(self) -> dict[str, Any]:
        return {
            "PartitionKey": self.pool_id, "RowKey": self.connector_id, "userId": int(self.user_id),
            "name": self.name, "os": self.os, "osVersion": self.os_version, "arch": self.arch,
            "connectorVersion": self.connector_version, "credentialHash": self.credential_hash,
            "credentialCreatedAt": _iso(self.credential_created_at),
            "capabilitiesJson": json.dumps(self.capabilities), "capabilitiesHash": self.capabilities_hash,
            "allowedKindsJson": "" if self.allowed_kinds is None else json.dumps(self.allowed_kinds),
            "lastSeenAt": _iso(self.last_seen_at), "status": self.status, "busyUntil": _iso(self.busy_until),
            "preparingJson": json.dumps(self.preparing), "runningJson": json.dumps(self.running),
            "releaseStreak": int(self.release_streak), "createdAt": _iso(self.created_at),
            "revokedAt": _iso(self.revoked_at),
        }

    @classmethod
    def from_entity(cls, e: dict[str, Any]) -> "ConnectorRecord":
        allowed = e.get("allowedKindsJson")
        return cls(
            connector_id=str(e["RowKey"]), pool_id=str(e["PartitionKey"]), user_id=int(e.get("userId", 0)),
            name=str(e.get("name") or ""), os=str(e.get("os") or ""), os_version=str(e.get("osVersion") or ""),
            arch=str(e.get("arch") or ""), connector_version=str(e.get("connectorVersion") or ""),
            credential_hash=str(e.get("credentialHash") or ""),
            credential_created_at=_parse(e.get("credentialCreatedAt")),
            capabilities=json.loads(e.get("capabilitiesJson") or "{}"),
            capabilities_hash=str(e.get("capabilitiesHash") or ""),
            allowed_kinds=json.loads(allowed) if allowed else None,
            last_seen_at=_parse(e.get("lastSeenAt")), status=str(e.get("status") or "idle"),
            busy_until=_parse(e.get("busyUntil")), preparing=json.loads(e.get("preparingJson") or "{}"),
            running=json.loads(e.get("runningJson") or "[]"), release_streak=int(e.get("releaseStreak") or 0),
            created_at=_parse(e.get("createdAt")), revoked_at=_parse(e.get("revokedAt")), etag=e.get("etag"),
        )


@dataclass
class PairingCodeRecord:
    code_hash: str
    user_id: int
    pool_id: str
    expires_at: datetime
    created_at: datetime | None = None
    used_at: datetime | None = None
    connector_id: str = ""
    etag: str | None = None

    def usable(self, now: datetime) -> bool:
        return self.used_at is None and now < self.expires_at

    def to_entity(self) -> dict[str, Any]:
        return {
            "PartitionKey": self.code_hash, "RowKey": "code", "userId": int(self.user_id), "poolId": self.pool_id,
            "expiresAt": _iso(self.expires_at), "createdAt": _iso(self.created_at), "usedAt": _iso(self.used_at),
            "connectorId": self.connector_id,
        }

    @classmethod
    def from_entity(cls, e: dict[str, Any]) -> "PairingCodeRecord":
        return cls(
            code_hash=str(e["PartitionKey"]), user_id=int(e.get("userId", 0)), pool_id=str(e.get("poolId") or ""),
            expires_at=_parse(e.get("expiresAt")) or datetime.fromtimestamp(0, timezone.utc),
            created_at=_parse(e.get("createdAt")), used_at=_parse(e.get("usedAt")),
            connector_id=str(e.get("connectorId") or ""), etag=e.get("etag"),
        )


__all__ = [
    "CONNECTOR_STATUSES", "ONLINE_WINDOW", "ConnectorRecord", "PairingCodeRecord", "PoolRecord", "owner_key",
]
