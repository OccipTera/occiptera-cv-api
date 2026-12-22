"""The worker API accepts the shared secret (local) or an Entra app token with the Worker role (cloud) - and nothing else."""

import asyncio
import base64
import time
from types import SimpleNamespace

import jwt as pyjwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException

from cvf_core.auth import claims as claims_module
from occiplab_api.api.internal.worker import require_worker
from occiplab_api.config import AuthSettings

ISSUER = "https://login.microsoftonline.com/test-tenant/v2.0"
CLIENT_ID = "api-client-id"
KID = "worker-kid"
SECRET = "s" * 40


@pytest.fixture()
def key():
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    numbers = private.public_key().public_numbers()

    def b64(n: int) -> str:
        return base64.urlsafe_b64encode(n.to_bytes((n.bit_length() + 7) // 8, "big")).rstrip(b"=").decode()

    claims_module._JWKS_CACHE.put(ISSUER, {KID: {"kty": "RSA", "kid": KID, "use": "sig", "alg": "RS256", "n": b64(numbers.n), "e": b64(numbers.e)}})
    return private


def _token(key, **overrides) -> str:
    now = int(time.time())
    payload = {"iss": ISSUER, "aud": CLIENT_ID, "sub": "worker-1", "oid": "worker-oid", "iat": now, "exp": now + 3600, "nbf": now - 10}
    payload.update(overrides)
    return pyjwt.encode(payload, key, algorithm="RS256", headers={"kid": KID})


def _request(*, header: str | None, secret: str = "", mode: str = "oidc"):
    auth = AuthSettings(mode=mode, issuers=(ISSUER,), client_id=CLIENT_ID, dev_user="local-dev", require_production=False, jwks_host_override="")
    settings = SimpleNamespace(
        worker_shared_secret=secret, auth=auth, compute_machines_enabled=False, run_token_signing_key="",
    )
    app = SimpleNamespace(state=SimpleNamespace(container=SimpleNamespace(settings=settings)))
    return SimpleNamespace(app=app, headers={"authorization": header} if header is not None else {})


def _status(request) -> int | None:
    """None when the worker is let in, else the refusing status code."""
    try:
        asyncio.run(require_worker(request))
    except HTTPException as exc:
        return exc.status_code
    return None


def test_the_shared_secret_still_works_while_it_is_set():
    assert _status(_request(header=f"Bearer {SECRET}", secret=SECRET)) is None
    assert _status(_request(header=f"Bearer {SECRET}x", secret=SECRET, mode="disabled")) == 401


def test_a_token_with_the_worker_role_is_accepted_when_no_secret_is_set(key):
    assert _status(_request(header=f"Bearer {_token(key, roles=['Worker'])}")) is None


def test_a_token_with_the_worker_role_is_accepted_even_if_a_secret_is_also_set(key):
    assert _status(_request(header=f"Bearer {_token(key, roles=['Worker'])}", secret=SECRET)) is None


def test_a_persons_token_is_refused(key):
    person = _token(key, scp="access_as_user", name="Alice", upn="alice@example.com")
    assert _status(_request(header=f"Bearer {person}")) == 401


def test_a_token_with_another_role_is_refused(key):
    assert _status(_request(header=f"Bearer {_token(key, roles=['Admin'])}")) == 401


def test_an_id_token_is_refused(key):
    assert _status(_request(header=f"Bearer {_token(key)}")) == 401  # no scope and no role


def test_an_expired_or_wrong_audience_token_is_refused(key):
    now = int(time.time())
    assert _status(_request(header=f"Bearer {_token(key, roles=['Worker'], exp=now - 3600, iat=now - 7200)}")) == 401
    assert _status(_request(header=f"Bearer {_token(key, roles=['Worker'], aud='someone-else')}")) == 401


def test_a_token_signed_by_another_key_is_refused(key):
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    assert _status(_request(header=f"Bearer {_token(other, roles=['Worker'])}")) == 401


def test_garbage_is_a_401_not_a_500(key):
    assert _status(_request(header="Bearer not.a.jwt")) == 401
    assert _status(_request(header="Basic abc")) == 401


def test_no_credential_at_all(key):
    assert _status(_request(header=None)) == 401  # sign-in is on: refused
    assert _status(_request(header=None, mode="disabled")) == 503  # no secret and no sign-in: the worker API is off
    assert _status(_request(header=f"Bearer {SECRET}", mode="disabled")) == 503
