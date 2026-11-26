"""``/api/v1/compute`` — the user side of local compute.

A signed-in user creates a one-time pairing code and hands it to the machine
(it runs ``foundry-connector pair <code>``). The code is shown once, lives ten
minutes and is single use; a user keeps at most three unused codes. The
write route is rate limited like the others (the middleware) and, on top of
that, at most 10 codes per hour per user.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque

from fastapi import APIRouter, Depends, HTTPException, Request

from cvf_core.domain.models import User
from foundry_api.api.connector.auth import get_compute_service
from foundry_api.api.schemas import CamelModel
from foundry_api.dependencies import get_current_user

router = APIRouter(prefix="/api/v1/compute", tags=["Compute"])

# On top of the write budget: a code costs a table row and a pairing attempt.
MAX_CODES_PER_HOUR = 10
_CODE_WINDOW = 3600.0
_code_hits: dict[int, deque[float]] = defaultdict(deque)


def reset_code_rate_limit() -> None:
    """Clear the per-user code budget (tests)."""
    _code_hits.clear()


class PairingCodeOut(CamelModel):
    code: str
    expires_at: str
    command: str


def _within_limit(user_id: int) -> int | None:
    """Seconds until the user may create another code, or None when they may."""
    now = time.monotonic()
    hits = _code_hits[user_id]
    while hits and now - hits[0] >= _CODE_WINDOW:
        hits.popleft()
    if len(hits) >= MAX_CODES_PER_HOUR:
        return max(1, int(_CODE_WINDOW - (now - hits[0])) + 1)
    hits.append(now)
    return None


@router.post("/pairing-codes", status_code=201, response_model=PairingCodeOut,
             operation_id="compute_createPairingCode", summary="Create a pairing code for a machine")
async def create_pairing_code(
    request: Request,
    user: User = Depends(get_current_user),
):
    """A one-time code for pairing a machine: shown once, ten minutes, single use."""
    service = get_compute_service(request)
    retry_after = _within_limit(user.user_id)
    if retry_after is not None:
        raise HTTPException(
            status_code=429,
            detail="Too many pairing codes. Please slow down.",
            headers={"Retry-After": str(retry_after)},
        )
    code = await service.create_pairing_code(user.user_id)
    return PairingCodeOut(code=code.code, expires_at=code.expires_at.isoformat(), command=code.command)
