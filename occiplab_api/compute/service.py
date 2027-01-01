"""The compute service: pools, paired machines (connectors) and pairing codes.

Everything a user or a connector does on the machines side goes through here:
creating pairing codes, pairing a machine, heartbeats, and the queries the
connector API and the (later) machines routes need. The run side (claiming,
releasing, stopping a run) stays in ``RunService``; this service only owns
the machine rows and the codes.

Neither a pairing code nor a connector credential is ever stored: only a
SHA-256 of each. A pairing code is single-use and ten minutes old at most; a
credential lives until the machine is removed.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from cvf_core.domain import workloads
from cvf_core.queue.messages import JobKind, new_attempt_id
from occiplab_api.audit import audit
from occiplab_api.compute import workloads as workloads_view
from occiplab_api.compute.credentials import (
    display_code,
    hash_code,
    hash_secret,
    make_credential,
    new_pairing_code,
    new_secret,
    normalize_code,
)
from occiplab_api.compute.models import (
    CONNECTOR_STATUSES,
    ConnectorRecord,
    PairingCodeRecord,
    PoolRecord,
    owner_key,
)
from occiplab_api.config import MAX_VERSION_LENGTH
from occiplab_api.config import VERSION_RE as _VERSION_RE
from occiplab_api.dispatch.runs import utcnow

# A pairing code lives this long, and a user may hold at most this many unused ones.
CODE_LIFETIME = timedelta(minutes=10)
MAX_UNUSED_CODES = 3
# A machine that keeps releasing work is held out of the line this long.
BUSY_AFTER_RELEASES = 3
BUSY_WINDOW = timedelta(minutes=5)


class PairingCodeInvalid(Exception):
    """Wrong, used or expired code — one message for all three (HTTP 400)."""


class MachineNotFoundError(Exception):
    """The machine does not exist in this pool (HTTP 404)."""


@dataclass(frozen=True)
class PairingCode:
    code: str          # display spelling, with the dash
    expires_at: datetime
    command: str


@dataclass(frozen=True)
class PairedMachine:
    connector: ConnectorRecord
    credential: str    # shown exactly once, to the pairing client
    pool_id: str




def _version_tuple(text: str) -> tuple[int, ...] | None:
    value = str(text)
    if len(value) > MAX_VERSION_LENGTH or not _VERSION_RE.fullmatch(value):
        return None
    return tuple(int(p) for p in value.split("."))


def _clean_version(value: Any) -> str:
    """The version as stored: itself when it matches the pattern, otherwise empty."""
    text = str(value or "")
    return text if _version_tuple(text) is not None else ""


def version_below(version: str, minimum: str) -> bool:
    """Dotted-number comparison; an unparseable version is treated as below the minimum."""
    got = _version_tuple(version)
    floor = _version_tuple(minimum)
    if got is None or floor is None:
        return True
    width = max(len(got), len(floor))
    got = got + (0,) * (width - len(got))
    floor = floor + (0,) * (width - len(floor))
    return got < floor


def _capabilities_hash(capabilities: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(capabilities, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class ComputeService:
    """Pools, connectors and pairing codes, over their three tables.

    ``runs`` is the ``RunService`` (a release puts a run back in its pool's
    line through it) and ``line`` the pool's waiting line.
    """

    def __init__(self, pool_repo, connector_repo, pairing_repo, runs, line, line_repo) -> None:
        self._pools = pool_repo
        self._connectors = connector_repo
        self._pairing = pairing_repo
        self._runs = runs
        self._line = line
        self._line_repo = line_repo

    async def list_line(self, pool_id: str) -> list[dict[str, Any]]:
        """The pool's waiting line in row-key order (priority, then oldest first)."""
        return await asyncio.to_thread(self._line_repo.list_for_pool, pool_id)

    async def delete_line_row(self, pool_id: str, row_key: str) -> None:
        """Drop one row from the line (a missing row is not an error)."""
        await asyncio.to_thread(self._line_repo.delete, pool_id, row_key)

    # -- pools ---------------------------------------------------------------

    async def ensure_pool(self, user_id: int) -> PoolRecord:
        """The user's personal pool, created the first time they pair a machine."""
        owner = owner_key(user_id)
        rows = await asyncio.to_thread(self._pools.list_for_owner, owner)
        if rows:
            return PoolRecord.from_entity(rows[0])
        pool = PoolRecord(
            pool_id="PL" + new_attempt_id(), owner=owner, created_at=utcnow(),
        )
        await asyncio.to_thread(self._pools.add, pool.to_entity())
        return pool

    # -- pairing codes ---------------------------------------------------------

    async def create_pairing_code(self, user_id: int, *, now: datetime | None = None) -> PairingCode:
        """A fresh one-time code. Expired rows are swept and the user keeps at most 3 unused codes."""
        now = now or utcnow()
        rows = await asyncio.to_thread(self._pairing.list_for_user, user_id)
        # Drop the expired ones (they are worthless and would count against the limit).
        for row in rows:
            record = PairingCodeRecord.from_entity(row)
            if record.expires_at <= now:
                await asyncio.to_thread(self._pairing.delete, record.code_hash)
        unused = [
            PairingCodeRecord.from_entity(r)
            for r in await asyncio.to_thread(self._pairing.list_for_user, user_id)
            if PairingCodeRecord.from_entity(r).usable(now)
        ]
        unused.sort(key=lambda r: r.created_at or now)
        for oldest in unused[: max(0, len(unused) - MAX_UNUSED_CODES + 1)]:
            await asyncio.to_thread(self._pairing.delete, oldest.code_hash)

        pool = await self.ensure_pool(user_id)
        code = new_pairing_code()
        record = PairingCodeRecord(
            code_hash=hash_code(code), user_id=user_id, pool_id=pool.pool_id,
            expires_at=now + CODE_LIFETIME, created_at=now,
        )
        await asyncio.to_thread(self._pairing.add, record.to_entity())
        shown = display_code(code)
        return PairingCode(code=shown, expires_at=record.expires_at, command=f"occiplab-connector pair {shown}")

    async def pair(self, code: str, machine: dict[str, Any], *, now: datetime | None = None) -> PairedMachine:
        """Pair a machine with a code: mark the code used (ETag-guarded, single use),
        create the connector, and hand back its credential.

        Wrong, used and expired codes all raise :class:`PairingCodeInvalid` —
        one message, no hint which.
        """
        now = now or utcnow()
        stored = normalize_code(code)
        if stored is None:
            raise PairingCodeInvalid()
        row = await asyncio.to_thread(self._pairing.get, hash_code(stored))
        if row is None:
            raise PairingCodeInvalid()
        record = PairingCodeRecord.from_entity(row)
        if not record.usable(now):
            raise PairingCodeInvalid()
        # Two simultaneous pairs of the same code: only the ETag holder wins.
        marked = await asyncio.to_thread(
            self._pairing.update_if_match,
            {"PartitionKey": record.code_hash, "RowKey": "code", "usedAt": now.isoformat()},
            record.etag,
        )
        if not marked:
            raise PairingCodeInvalid()

        pool = await self.ensure_pool(record.user_id)
        connector_id = "AG" + new_attempt_id()
        secret = new_secret()
        connector = ConnectorRecord(
            connector_id=connector_id,
            pool_id=pool.pool_id,
            user_id=record.user_id,
            name=str(machine.get("name") or ""),
            os=str(machine.get("os") or ""),
            os_version=str(machine.get("osVersion") or ""),
            arch=str(machine.get("arch") or ""),
            connector_version=_clean_version(machine.get("connectorVersion")),
            credential_hash=hash_secret(secret),
            credential_created_at=now,
            created_at=now,
        )
        await asyncio.to_thread(self._connectors.add, connector.to_entity())
        used = await asyncio.to_thread(self._pairing.get, record.code_hash)
        if used is not None:  # the row changed when it was marked used: write the connector id against its new ETag
            await asyncio.to_thread(
                self._pairing.update_if_match,
                {"PartitionKey": record.code_hash, "RowKey": "code", "connectorId": connector_id},
                used.get("etag"),
            )
        audit("compute.machine_paired", user=record.user_id, pool=pool.pool_id, connector=connector_id)
        credential = make_credential(pool.pool_id, connector_id, secret)
        return PairedMachine(connector=connector, credential=credential, pool_id=pool.pool_id)

    # -- connectors ------------------------------------------------------------

    async def get_connector(self, pool_id: str, connector_id: str) -> ConnectorRecord | None:
        row = await asyncio.to_thread(self._connectors.get, pool_id, connector_id)
        return ConnectorRecord.from_entity(row) if row is not None else None

    async def heartbeat(
        self, connector: ConnectorRecord, body: dict[str, Any], *, now: datetime | None = None,
    ) -> ConnectorRecord:
        """Record a heartbeat: last seen, status, preparing, and capabilities only when they changed.

        A heartbeat never un-revokes: a revoked connector stays revoked until the user removes it.
        """
        now = now or utcnow()
        status = str(body.get("status") or "idle")
        if connector.revoked:
            status = "revoked"
        elif status not in CONNECTOR_STATUSES:
            status = "idle"
        capabilities = body.get("capabilities")
        capabilities = capabilities if isinstance(capabilities, dict) else {}
        capabilities_hash = _capabilities_hash(capabilities)
        capabilities_changed = capabilities_hash != connector.capabilities_hash
        preparing = body.get("preparing")
        preparing = preparing if isinstance(preparing, dict) else {}
        running = [
            {"jobId": str(r.get("jobId") or ""), "attemptId": str(r.get("attemptId") or "")}
            for r in (body.get("running") or []) if isinstance(r, dict)
        ][:8]
        reported = str(body.get("connectorVersion") or "")
        if not reported:
            version = connector.connector_version
        elif _version_tuple(reported) is None:
            version = ""  # not a version we can read: stored empty, so it reads as below the minimum
        else:
            version = reported

        entity: dict[str, Any] = {
            "PartitionKey": connector.pool_id,
            "RowKey": connector.connector_id,
            "connectorVersion": version,
            "lastSeenAt": now.isoformat(),
            "status": status,
            "preparingJson": json.dumps(preparing),
            "runningJson": json.dumps(running),
        }
        if capabilities_changed:
            entity["capabilitiesJson"] = json.dumps(capabilities)
            entity["capabilitiesHash"] = capabilities_hash
        # Otherwise the columns are left out of the merge: a steady machine costs one small write per heartbeat.

        ok = await asyncio.to_thread(self._connectors.update_if_match, entity, connector.etag)
        if not ok:
            # Someone else wrote the row first (a remove, or a racing heartbeat); re-read and apply once more.
            fresh = await self.get_connector(connector.pool_id, connector.connector_id)
            if fresh is None:
                raise MachineNotFoundError()
            if fresh.revoked:
                entity["status"] = "revoked"
            ok = await asyncio.to_thread(self._connectors.update_if_match, entity, fresh.etag)
            if not ok:
                raise MachineNotFoundError()
            fresh = await self.get_connector(connector.pool_id, connector.connector_id)
            assert fresh is not None
            return fresh
        connector.last_seen_at = now
        connector.status = status
        connector.preparing = preparing
        connector.running = running
        connector.connector_version = version
        if capabilities_changed:
            connector.capabilities = capabilities
            connector.capabilities_hash = capabilities_hash
        return connector

    async def revoke(self, pool_id: str, connector_id: str, *, now: datetime | None = None) -> None:
        """Revoke a machine (the user removes it). A revoked connector can do nothing from then on."""
        now = now or utcnow()
        entity = {
            "PartitionKey": pool_id, "RowKey": connector_id,
            "status": "revoked", "revokedAt": now.isoformat(),
        }
        # A racing heartbeat can win the ETag: read again and retry, because a removal that does not stick is a security bug.
        for _ in range(5):
            connector = await self.get_connector(pool_id, connector_id)
            if connector is None:
                raise MachineNotFoundError()
            if connector.revoked:
                return
            if await asyncio.to_thread(self._connectors.update_if_match, entity, connector.etag):
                audit("compute.machine_removed", user=connector.user_id, pool=pool_id, connector=connector_id)
                return
        raise RuntimeError("Could not revoke the machine; try again.")

    async def update_machine(
        self, pool_id: str, connector_id: str, *, name: str | None = None, allowed_kinds: list[str] | None = None,
    ) -> ConnectorRecord:
        """Rename a machine and/or choose which workloads it may run.

        A kind must be one the descriptors let a machine run; anything else raises ``ValueError`` (the route answers 422). A
        racing heartbeat can win the ETag, so the write is read again and retried.
        """
        if allowed_kinds is not None:
            offloadable = {k.value for k in JobKind if workloads.offloadable(k)}
            if any(kind not in offloadable for kind in allowed_kinds):
                raise ValueError("unknown workload")
            allowed_kinds = sorted(set(allowed_kinds))
        for _ in range(5):
            connector = await self.get_connector(pool_id, connector_id)
            if connector is None or connector.revoked:
                raise MachineNotFoundError()
            entity: dict[str, Any] = {"PartitionKey": pool_id, "RowKey": connector_id}
            if name is not None:
                entity["name"] = name.strip()
            if allowed_kinds is not None:
                entity["allowedKindsJson"] = json.dumps(allowed_kinds)
            if len(entity) == 2:
                return connector
            if await asyncio.to_thread(self._connectors.update_if_match, entity, connector.etag):
                updated = await self.get_connector(pool_id, connector_id)
                assert updated is not None
                return updated
        raise RuntimeError("Could not update the machine; try again.")

    async def list_machines(self, user_id: int) -> list[ConnectorRecord]:
        """The user's machines (their personal pool)."""
        pool = await self.ensure_pool(user_id)
        rows = await asyncio.to_thread(self._connectors.list_for_pool, pool.pool_id)
        return [ConnectorRecord.from_entity(r) for r in rows]

    def allowed_kinds_for(self, connector: ConnectorRecord) -> list[str]:
        """The kinds the server will send this machine: its setting, or the descriptors' machine defaults."""
        if connector.allowed_kinds is not None:
            kinds = list(connector.allowed_kinds)
        else:
            kinds = [
                d.kind.value
                for d in (workloads.descriptor(k) for k in JobKind)
                if d.offloadable and d.machine_default
            ]
        # A kind that loads weights needs the Windows sandbox and a bundle that has its handler: the server never sends it
        # to a Linux connector or while the published bundle predates it (the setting cannot override this).
        return [k for k in kinds if self._machine_may_run(connector, k)]

    @staticmethod
    def _machine_may_run(connector: ConnectorRecord, kind: str) -> bool:
        if kind not in (JobKind.MODEL_EXPORT.value, JobKind.MODEL_EVALUATE.value, JobKind.MODEL_PREDICT.value):
            return True
        return connector.os.strip().lower().startswith("win") and workloads_view.bundle_supports(JobKind(kind))

    def update_required(self, connector: ConnectorRecord, minimum: str) -> bool:
        """True when the connector is below the minimum the server still hands work to."""
        return version_below(connector.connector_version, minimum)

    # -- releases (the connector gave a run back) -------------------------------

    async def release(self, pool_id: str, connector_id: str, job_id: str, attempt_id: str) -> None:
        """A connector could not start a run: back in the line, and the try it counted is given back.

        Three releases of the same run by the same connector in a row hold the machine out of the
        line for 5 minutes (a broken machine must not grab work in a loop).
        """
        try:
            await self._runs.release_to_line(job_id, attempt_id, connector_id=connector_id)
        except Exception:
            # The run is already gone (cancelled, failed, claimed again): nothing to release.
            return
        connector = await self.get_connector(pool_id, connector_id)
        if connector is None:
            return
        # The streak has a column of its own: a heartbeat rewrites the other columns every 30 seconds, and must not reset it.
        # It ends when the machine takes work again (reset_release_streak).
        consecutive = connector.release_streak + 1
        entity: dict[str, Any] = {"PartitionKey": pool_id, "RowKey": connector_id}
        if consecutive >= BUSY_AFTER_RELEASES:
            now = utcnow()
            entity["status"] = "busy"
            entity["busyUntil"] = (now + BUSY_WINDOW).isoformat()
            entity["releaseStreak"] = 0
        else:
            entity["releaseStreak"] = consecutive
        ok = await asyncio.to_thread(self._connectors.update_if_match, entity, connector.etag)
        if not ok:
            # A racing heartbeat wrote the row first: re-read and apply the streak once more.
            fresh = await self.get_connector(pool_id, connector_id)
            if fresh is not None:
                await asyncio.to_thread(self._connectors.update_if_match, entity, fresh.etag)

    async def reset_release_streak(self, pool_id: str, connector_id: str) -> None:
        """A run that started (or ended) means the releases were not a loop: the streak is over."""
        connector = await self.get_connector(pool_id, connector_id)
        if connector is None or not connector.release_streak:
            return
        entity = {"PartitionKey": pool_id, "RowKey": connector_id, "releaseStreak": 0}
        await asyncio.to_thread(self._connectors.update_if_match, entity, connector.etag)

    def busy_until(self, connector: ConnectorRecord, *, now: datetime | None = None) -> datetime | None:
        """When a held-out machine may take work again (None when it may take it now)."""
        now = now or utcnow()
        # By the timestamp alone: the status is what the connector last reported, and its next heartbeat overwrites it.
        if connector.busy_until is None:
            return None
        return connector.busy_until if connector.busy_until > now else None
