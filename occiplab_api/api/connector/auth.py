"""``require_connector``: the connector's own credential, ``Authorization: Connector <credential>``.

The credential carries the pool and connector ids, so the row is one point read; its secret is compared by hash in
constant time. A credential works on ``/connector/v1`` only: it is not a worker token and not a user token, and the
pipeline never accepts it anywhere else. Every refusal is audited with opaque ids and a reason, never the credential.
"""

from __future__ import annotations

from typing import Any, Protocol

from fastapi import HTTPException, Request

from occiplab_api.audit import audit
from occiplab_api.compute.credentials import parse_credential, verify_against_missing, verify_secret
from occiplab_api.compute.models import ConnectorRecord

SCHEME = "connector"


class ConnectorDirectory(Protocol):
    async def get_connector(self, pool_id: str, connector_id: str) -> ConnectorRecord | None: ...


def get_compute_service(request: Request) -> Any:
    settings = request.app.state.container.settings
    service = request.app.state.container.services.get("compute")
    if not settings.compute_machines_enabled or service is None:
        raise HTTPException(status_code=503, detail="Machines are not enabled.")
    return service


def _reject(reason: str, *, pool_id: str | None = None, connector_id: str | None = None) -> None:
    audit("compute.connector_rejected", reason=reason, pool=pool_id, connector=connector_id)


async def require_connector(request: Request) -> ConnectorRecord:
    """Resolve the calling connector, or refuse (401; a revoked one is told so, once, on every call)."""
    service: ConnectorDirectory = get_compute_service(request)
    header = request.headers.get("authorization", "")
    scheme, _, presented = header.partition(" ")
    if scheme.lower() != SCHEME or not presented:
        _reject("missing")
        raise HTTPException(status_code=401, detail="Unauthorized")
    parsed = parse_credential(presented.strip())
    if parsed is None:
        _reject("malformed")
        raise HTTPException(status_code=401, detail="Unauthorized")
    row = await service.get_connector(parsed.pool_id, parsed.connector_id)
    if row is None:
        verify_against_missing(parsed.secret)  # an unknown id costs the same as a wrong secret
        _reject("unknown", pool_id=parsed.pool_id, connector_id=parsed.connector_id)
        raise HTTPException(status_code=401, detail="Unauthorized")
    if not verify_secret(parsed.secret, row.credential_hash):
        _reject("bad_secret", pool_id=row.pool_id, connector_id=row.connector_id)
        raise HTTPException(status_code=401, detail="Unauthorized")
    if row.revoked:
        _reject("revoked", pool_id=row.pool_id, connector_id=row.connector_id)
        raise HTTPException(status_code=401, detail="Connector revoked")
    request.state.connector = row
    return row


__all__ = ["ConnectorDirectory", "get_compute_service", "require_connector"]
