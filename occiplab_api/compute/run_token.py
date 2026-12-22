"""The run token: what a worker process on a user's machine presents to the worker API.

An HS256 JWT signed with ``RUN_TOKEN_SIGNING_KEY``. It names one run attempt and the claim (``try``) that
produced it, so it dies with the run: every claim bumps the run's ``dequeueCount``, and a token from an earlier try of the
same attempt no longer matches. It carries no authority beyond that one run's worker-API routes.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import jwt

ISSUER = "cvf-api"
AUDIENCE = "cvf-worker"
SUBJECT_PREFIX = "connector:"
_REQUIRED = ("iss", "aud", "sub", "job", "att", "try", "kind", "iat", "exp")
MIN_KEY_BYTES = 32


class RunTokenInvalid(Exception):
    """Not a run token we issued, or it has expired (HTTP 401)."""


@dataclass(frozen=True)
class RunTokenClaims:
    subject: str       # "connector:{connectorId}", the worker id the run's lease is held under
    job_id: str
    attempt_id: str
    try_number: int
    kind: str


def mint_run_token(
    key: str, *, connector_id: str, job_id: str, attempt_id: str, try_number: int, kind: str,
    lifetime_seconds: int, now: datetime | None = None,
) -> str:
    if len(key.encode("utf-8")) < MIN_KEY_BYTES:
        raise ValueError("the run token signing key is missing or shorter than 32 bytes")
    issued = now or datetime.now(timezone.utc)
    claims = {
        "iss": ISSUER, "aud": AUDIENCE, "sub": f"{SUBJECT_PREFIX}{connector_id}",
        "job": job_id, "att": attempt_id, "try": int(try_number), "kind": kind,
        "iat": int(issued.timestamp()), "exp": int((issued + timedelta(seconds=lifetime_seconds)).timestamp()),
    }
    return jwt.encode(claims, key, algorithm="HS256")


def looks_like_jwt(token: str) -> bool:
    return token.count(".") == 2 and token.startswith("eyJ")


def verify_run_token(key: str, token: str, *, leeway_seconds: int = 5) -> RunTokenClaims:
    """The claims of a valid token. Anything else raises :class:`RunTokenInvalid` without saying why."""
    if not key or len(key.encode("utf-8")) < MIN_KEY_BYTES:
        raise RunTokenInvalid()
    try:
        claims = jwt.decode(
            token, key, algorithms=["HS256"], audience=AUDIENCE, issuer=ISSUER, leeway=leeway_seconds,
            options={"require": list(_REQUIRED)},
        )
    except jwt.PyJWTError as exc:
        raise RunTokenInvalid() from exc
    try:
        subject, job, attempt, try_number, kind = (
            claims["sub"], claims["job"], claims["att"], claims["try"], claims["kind"],
        )
        if not all(isinstance(v, str) and v for v in (subject, job, attempt, kind)) or not subject.startswith(
            SUBJECT_PREFIX
        ):
            raise RunTokenInvalid()
        if not isinstance(try_number, int) or isinstance(try_number, bool) or try_number < 0:
            raise RunTokenInvalid()
    except KeyError as exc:  # pragma: no cover - 'require' already refused it
        raise RunTokenInvalid() from exc
    return RunTokenClaims(subject, job, attempt, try_number, kind)


__all__ = [
    "AUDIENCE", "ISSUER", "RunTokenClaims", "RunTokenInvalid", "looks_like_jwt", "mint_run_token", "verify_run_token",
]
