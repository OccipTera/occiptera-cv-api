"""Unit tests for the short-lived video playback ticket (Q26).

The ticket is the only credential the ``<video>`` element can present: it must
round-trip, refuse tampering, refuse the wrong job or video, and expire.
"""

import hashlib
import hmac
from datetime import datetime, timedelta, timezone

from occiplab_api.services import playback_ticket as pt

SECRET = "unit-test-secret"
NOW = datetime(2026, 11, 14, 12, 0, 0, tzinfo=timezone.utc)


def test_issue_then_verify_round_trips():
    token = pt.issue(SECRET, "1001", "clip.mp4", 7, now=NOW)
    assert pt.verify(SECRET, token, "1001", now=NOW) is not None
    # Still valid just before the 30 s lifetime is up.
    assert pt.verify(SECRET, token, "1001", now=NOW + timedelta(seconds=29)) is not None


def test_the_payload_encodes_the_job_the_video_the_user_the_rendition_and_the_expiry():
    ticket = pt.parse(pt._b64url_decode(pt.issue(SECRET, "1001", "clip.mp4", 7, now=NOW).split(".")[0]))
    assert ticket is not None
    assert (ticket.job_id, ticket.video_file, ticket.user_id, ticket.rendition) == ("1001", "clip.mp4", 7, "source")
    assert ticket.seconds_left(NOW + timedelta(seconds=100)) == pt.TICKET_TTL_SECONDS - 100
    assert ticket.expires_at == NOW + timedelta(seconds=pt.TICKET_TTL_SECONDS)


def test_an_expired_ticket_is_refused():
    token = pt.issue(SECRET, "1001", "clip.mp4", 7, now=NOW)
    assert pt.verify(SECRET, token, "1001", now=NOW + timedelta(seconds=pt.TICKET_TTL_SECONDS)) is None
    assert pt.verify(SECRET, token, "1001", now=NOW + timedelta(seconds=pt.TICKET_TTL_SECONDS + 5)) is None


def test_a_ticket_is_bound_to_its_job():
    token = pt.issue(SECRET, "1001", "clip.mp4", 7, now=NOW)
    assert pt.verify(SECRET, token, "1002", now=NOW) is None


def test_a_ticket_from_before_users_were_bound_is_refused():
    payload = f"1001|clip.mp4|{(NOW + timedelta(minutes=5)).isoformat()}".encode()
    signature = hmac.new(SECRET.encode(), payload, hashlib.sha256).digest()
    assert pt.verify(SECRET, f"{pt._b64url(payload)}.{pt._b64url(signature)}", "1001", now=NOW) is None


def test_a_tampered_token_is_refused():
    token = pt.issue(SECRET, "1001", "clip.mp4", 7, now=NOW)
    payload, signature = token.split(".")
    # Flip one character of the signature.
    flipped = ("0" if signature[0] != "0" else "1") + signature[1:]
    assert pt.verify(SECRET, f"{payload}.{flipped}", "1001", now=NOW) is None
    # A payload signed by a different secret does not verify.
    other = pt.issue("another-secret", "1001", "clip.mp4", 7, now=NOW)
    assert pt.verify(SECRET, other, "1001", now=NOW) is None


def test_malformed_tokens_are_refused_without_raising():
    for token in ("", "nodot", "a.b.c", "!!!.###", "a.", ".b"):
        assert pt.verify(SECRET, token, "1001", now=NOW) is None


def test_parse_rejects_garbage_payloads():
    import base64

    for raw in (b"", b"onlyonefield", b"a|b", b"a|b|not-a-date", b"\xff\xfe\x00"):
        assert pt.parse(base64.urlsafe_b64encode(raw)) is None


def test_an_empty_configured_secret_falls_back_to_a_process_secret():
    # Two tickets issued with no configured secret verify against each other
    # (same process) but not against a configured secret.
    a = pt.issue("", "1001", "clip.mp4", 7, now=NOW)
    b = pt.issue("", "1001", "clip.mp4", 7, now=NOW)
    assert pt.verify("", a, "1001", now=NOW) is not None
    assert pt.verify("", b, "1001", now=NOW) is not None
    assert pt.verify(SECRET, a, "1001", now=NOW) is None


def _signed(payload: bytes) -> str:
    return f"{pt._b64url(payload)}.{pt._b64url(hmac.new(SECRET.encode(), payload, hashlib.sha256).digest())}"


def test_the_signature_binds_the_rendition():
    token = pt.issue(SECRET, "1001", "clip.mp4", 7, now=NOW)
    payload, signature = token.split(".")
    forged = pt._b64url(pt._b64url_decode(payload).replace(b"|source|", b"|playback|")) + "." + signature
    assert pt.verify(SECRET, forged, "1001", now=NOW) is None  # the old signature does not cover the new rendition


def test_a_signed_ticket_with_an_unknown_rendition_is_refused():
    expires = (NOW + timedelta(seconds=60)).isoformat()
    for rendition in ("bogus", "", "PLAYBACK"):
        assert pt.verify(SECRET, _signed(f"1001|clip.mp4|7|{rendition}|{expires}".encode()), "1001", now=NOW) is None
    assert pt.verify(SECRET, _signed(f"1001|clip.mp4|7|playback|{expires}".encode()), "1001", now=NOW) is not None


def test_a_ticket_issued_before_renditions_existed_still_reads_the_source():
    expires = (NOW + timedelta(seconds=60)).isoformat()
    ticket = pt.verify(SECRET, _signed(f"1001|clip.mp4|7|source|{expires}".encode()), "1001", now=NOW)
    assert ticket is not None and ticket.rendition == "source"


def test_only_known_renditions_can_be_issued():
    import pytest

    with pytest.raises(ValueError):
        pt.issue(SECRET, "1001", "clip.mp4", 7, now=NOW, rendition="a|b")
