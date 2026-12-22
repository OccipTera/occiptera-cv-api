"""Short-lived playback tickets (Q26: no storage URL in the browser).

The ``<video>`` element cannot send a bearer token, so the video route
(``GET /api/v1/jobs/{job_id}/video``) authenticates with a ticket in the query
string instead. A ticket is an HMAC-signed, base64url token bound to one job,
one video, the user it was issued to and a rendition, valid for TICKET_TTL_SECONDS:

    base64url(payload).base64url(hmac_sha256(secret, payload))

The payload is ``job_id|video_file|user_id|rendition|expires_at`` (``rendition``
is ``source`` — the uploaded video — or ``playback`` — the smaller copy made
for browsers that struggle with the original). A ticket is only issued after an
ownership check, and every read made with it checks again that its user still
owns the job
(``auth.access.require_video_access``). Whoever holds a valid ticket can read that
video until it expires or the job stops being that user's, and whoever holds the
secret can mint one, so the secret must be random and private.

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
RENDITION_SOURCE = "source"
RENDITION_PLAYBACK = "playback"
_RENDITIONS = frozenset({RENDITION_SOURCE, RENDITION_PLAYBACK})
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
    user_id: int
    rendition: str
    expires_at: datetime

    def seconds_left(self, now: datetime | None = None) -> int:
        moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        return max(0, int((self.expires_at - moment).total_seconds()))


def issue(secret: str, job_id: str, video_file: str, user_id: int, now: datetime | None = None,
          rendition: str = RENDITION_SOURCE) -> str:
    """A ticket for ``user_id`` to read one job's video, valid for ``TICKET_TTL_SECONDS``."""
    if rendition not in _RENDITIONS:
        raise ValueError("unknown rendition")
    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    expires = moment + timedelta(seconds=TICKET_TTL_SECONDS)
    payload = f"{job_id}|{video_file}|{int(user_id)}|{rendition}|{expires.isoformat()}".encode()
    signature = hmac.new(_secret(secret), payload, hashlib.sha256).digest()
    return f"{_b64url(payload)}.{_b64url(signature)}"


def verify(secret: str, token: str, job_id: str, now: datetime | None = None) -> PlaybackTicket | None:
    """The ticket, when the token is a valid, unexpired ticket for this job; else ``None``.

    The caller still has to compare ``video_file`` with the job's video and check that ``user_id`` owns the job.
    """
    parts = token.split(".")
    if len(parts) != 2:
        return None
    try:
        payload = _b64url_decode(parts[0])
        expected = hmac.new(_secret(secret), payload, hashlib.sha256).digest()
        if not hmac.compare_digest(expected, _b64url_decode(parts[1])):
            return None
        ticket = parse(payload)
    except (ValueError, TypeError):
        return None
    if ticket is None or ticket.job_id != job_id or ticket.rendition not in _RENDITIONS:
        return None
    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    return ticket if ticket.expires_at > moment else None


def parse(payload: bytes) -> PlaybackTicket | None:
    """The ticket a payload encodes, or None when it is malformed (as one without a user is)."""
    try:
        raw = payload.decode("utf-8")
        job_id, video_file, user_raw, rendition, expires_raw = raw.split("|")
        expires = datetime.fromisoformat(expires_raw)
        if expires.tzinfo is None:
            return None
        return PlaybackTicket(job_id, video_file, int(user_raw), rendition, expires)
    except (UnicodeDecodeError, ValueError):
        return None


__all__ = ["PlaybackTicket", "RENDITION_PLAYBACK", "RENDITION_SOURCE", "TICKET_TTL_SECONDS", "issue", "verify", "parse"]
