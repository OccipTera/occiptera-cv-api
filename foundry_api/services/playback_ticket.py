"""Short-lived playback tickets (Q26: no storage URL in the browser).

The ``<video>`` element cannot send a bearer token, so the video route
(``GET /api/v1/jobs/{job_id}/video``) authenticates with a ticket in the query
string instead. A ticket is an HMAC-signed, base64url token bound to one job
and one video, valid for TICKET_TTL_SECONDS:

    base64url(payload).base64url(hmac_sha256(secret, payload))

The payload is ``job_id|video_file|expires_at``. A ticket is only issued after
an ownership check, and for a ``<video>`` request (no sign-in) it is the only
authorisation: the route checks that the job still exists but does not re-check
who owns it. Whoever holds a valid ticket can read that video until it expires,
and whoever holds the secret can mint one, so the secret must be random and
private.

The signing secret comes from ``Settings.video_ticket_secret``
(``VIDEO_TICKET_SECRET``). A production start (``AUTH_REQUIRE_PRODUCTION``)
requires at least 32 bytes. When it is empty (local development) a per-process
random secret is used: tickets do not survive a restart, which is fine because
the client asks for a fresh one whenever the player fails.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

# Long enough that a whole viewing session needs one ticket: a new ticket means a new link, and swapping the link reloads the
# player. The ticket reads one job's video only, and only the owner is given one.
TICKET_TTL_SECONDS = 30 * 60
_FALLBACK_SECRET: bytes | None = None


def _secret(configured: str) -> bytes:
    """The ticket signing secret: the configured value, else a per-process one."""
    if configured:
        return configured.encode()
    global _FALLBACK_SECRET
    if _FALLBACK_SECRET is None:
        _FALLBACK_SECRET = secrets.token_bytes(32)
    return _FALLBACK_SECRET


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


@dataclass(frozen=True)
class PlaybackTicket:
    job_id: str
    video_file: str
    expires_at: datetime


def issue(secret: str, job_id: str, video_file: str, now: datetime | None = None) -> str:
    """A ticket for one job's video, valid for ``TICKET_TTL_SECONDS``."""
    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    expires = moment + timedelta(seconds=TICKET_TTL_SECONDS)
    payload = f"{job_id}|{video_file}|{expires.isoformat()}".encode()
    signature = hmac.new(_secret(secret), payload, hashlib.sha256).digest()
    return f"{_b64url(payload)}.{_b64url(signature)}"


def verify(secret: str, token: str, job_id: str, video_file: str, now: datetime | None = None) -> bool:
    """True when the token is a valid, unexpired ticket for this job's video."""
    parts = token.split(".")
    if len(parts) != 2:
        return False
    try:
        payload = _b64url_decode(parts[0])
        expected = hmac.new(_secret(secret), payload, hashlib.sha256).digest()
        if not hmac.compare_digest(expected, _b64url_decode(parts[1])):
            return False
        ticket = parse(payload)
    except (ValueError, TypeError):
        return False
    if ticket is None:
        return False
    if ticket.job_id != job_id or ticket.video_file != video_file:
        return False
    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    return ticket.expires_at > moment


def parse(payload: bytes) -> PlaybackTicket | None:
    """The ticket a payload encodes, or None when it is malformed."""
    try:
        raw = payload.decode("ascii")
        job_id, video_file, expires_raw = raw.split("|")
        return PlaybackTicket(job_id, video_file, datetime.fromisoformat(expires_raw))
    except (UnicodeDecodeError, ValueError):
        return None


__all__ = ["PlaybackTicket", "TICKET_TTL_SECONDS", "issue", "verify", "parse"]
