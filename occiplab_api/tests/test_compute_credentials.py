"""Pairing codes, connector credentials, run tokens and the pool signal."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import jwt
import pytest

from occiplab_api.compute import credentials as cred
from occiplab_api.compute.run_token import RunTokenInvalid, mint_run_token, verify_run_token
from occiplab_api.compute.signal import PoolSignal

KEY = "k" * 40


def test_a_pairing_code_uses_only_the_unambiguous_alphabet():
    for _ in range(200):
        code = cred.new_pairing_code()
        assert len(code) == 8 and set(code) <= set(cred.CODE_ALPHABET)
    assert not set("01OIL") & set(cred.CODE_ALPHABET)
    assert len(cred.CODE_ALPHABET) == 31


def test_what_a_person_types_is_normalised_or_refused():
    assert cred.normalize_code("k7qm-2xrt") == "K7QM2XRT"
    assert cred.normalize_code(" K7QM 2XRT ") == "K7QM2XRT"
    assert cred.display_code("K7QM2XRT") == "K7QM-2XRT"
    for bad in ("", "K7QM-2XR", "K7QM-2XRTT", "K7QM-2XR0", "K7QM-2XRI", "K7QM-2XR!"):
        assert cred.normalize_code(bad) is None


def test_the_code_hash_is_stable_and_not_the_code():
    assert cred.hash_code("K7QM2XRT") == cred.hash_code("K7QM2XRT")
    assert "K7QM2XRT" not in cred.hash_code("K7QM2XRT")


def test_a_credential_round_trips_and_its_secret_is_checked_by_hash():
    secret = cred.new_secret()
    assert len(secret) == 43
    text = cred.make_credential("PL1", "AG1", secret)
    parsed = cred.parse_credential(text)
    assert (parsed.pool_id, parsed.connector_id, parsed.secret) == ("PL1", "AG1", secret)
    stored = cred.hash_secret(secret)
    assert cred.verify_secret(parsed.secret, stored)
    assert not cred.verify_secret(secret + "x", stored)
    assert not cred.verify_secret(secret, "")


@pytest.mark.parametrize("text", ["", "cvfc_", "cvfc_a.b", "cvfc_a.b.c.d", "cvfc_a..c", "xyz_a.b.c", "cvfc_" + "a." * 200])
def test_anything_not_shaped_like_a_credential_is_refused(text):
    assert cred.parse_credential(text) is None


def test_an_id_with_a_dot_cannot_make_a_credential():
    with pytest.raises(ValueError):
        cred.make_credential("PL.1", "AG1", "s")


def _token(**over):
    args = dict(connector_id="AG1", job_id="1001", attempt_id="A1", try_number=2, kind="tracking.run", lifetime_seconds=300)
    args.update(over)
    return mint_run_token(KEY, **args)


def test_a_run_token_carries_exactly_its_run():
    claims = verify_run_token(KEY, _token())
    assert (claims.subject, claims.job_id, claims.attempt_id, claims.try_number, claims.kind) == (
        "connector:AG1", "1001", "A1", 2, "tracking.run",
    )


def test_a_run_token_from_another_key_or_expired_or_for_another_audience_is_refused():
    with pytest.raises(RunTokenInvalid):
        verify_run_token("z" * 40, _token())
    old = datetime.now(timezone.utc) - timedelta(hours=1)
    with pytest.raises(RunTokenInvalid):
        verify_run_token(KEY, _token(now=old))
    other = jwt.encode(
        {"iss": "cvf-api", "aud": "someone-else", "sub": "connector:AG1", "job": "1", "att": "a", "try": 1,
         "kind": "k", "iat": 1, "exp": 9999999999}, KEY, algorithm="HS256",
    )
    with pytest.raises(RunTokenInvalid):
        verify_run_token(KEY, other)


def test_a_token_with_no_algorithm_or_a_missing_claim_is_refused():
    unsigned = jwt.encode({"iss": "cvf-api", "aud": "cvf-worker"}, key="", algorithm="none")
    with pytest.raises(RunTokenInvalid):
        verify_run_token(KEY, unsigned)
    partial = jwt.encode({"iss": "cvf-api", "aud": "cvf-worker", "sub": "connector:AG1", "exp": 9999999999}, KEY, "HS256")
    with pytest.raises(RunTokenInvalid):
        verify_run_token(KEY, partial)


def test_a_short_signing_key_is_refused_both_ways():
    with pytest.raises(ValueError):
        mint_run_token("short", connector_id="a", job_id="1", attempt_id="a", try_number=1, kind="k", lifetime_seconds=5)
    with pytest.raises(RunTokenInvalid):
        verify_run_token("short", _token())


def test_the_pool_signal_wakes_a_held_wait_and_times_out_otherwise():
    async def go():
        signal = PoolSignal()
        assert await signal.wait("p1", 0.01) is False
        waiter = asyncio.create_task(signal.wait("p1", 5))
        other = asyncio.create_task(signal.wait("p2", 0.2))
        await asyncio.sleep(0.01)
        await signal.publish("p1")
        assert await asyncio.wait_for(waiter, 1) is True
        assert await other is False  # another pool's line is not woken

    asyncio.run(go())
