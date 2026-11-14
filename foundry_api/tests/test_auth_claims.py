"""Tests for OIDC Bearer JWT validation (Stage 1, plan AUTH-USER-MANAGEMENT-PLAN.md).

Uses a locally-generated RSA key pair and a stubbed JWKS cache — no network,
no real Entra. Verifies the signature, ``iss``/``aud``/``exp`` checks, and the
rejection of tampered / wrong-audience / expired / ``alg=none`` tokens.
"""

import base64
import json
import time

import jwt as pyjwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from foundry_api.auth import claims as claims_module
from foundry_api.auth.claims import IdentityValidationError, validate_bearer
from foundry_api.config import AuthSettings

ISSUER = "https://login.microsoftonline.com/test-tenant/v2.0"
CLIENT_ID = "test-client-id"
KID = "test-kid-1"


def _settings():
    return AuthSettings(
        mode="oidc",
        issuers=(ISSUER,),
        client_id=CLIENT_ID,
        dev_user="local-dev",
        require_production=False,
        jwks_host_override="",
        accept_id_token=True,  # these tests are about ID tokens; the default now rejects them
    )


@pytest.fixture()
def rsa_keypair():
    """Generate an RSA key pair and prime the JWKS cache with the public JWK."""
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()
    # Build the JWK (the shape the issuer's /discovery/keys returns).
    pub_numbers = public_key.public_numbers()

    def _b64url(n: int) -> str:
        length = (n.bit_length() + 7) // 8
        return base64.urlsafe_b64encode(n.to_bytes(length, "big")).rstrip(b"=").decode()

    jwk = {
        "kty": "RSA",
        "kid": KID,
        "use": "sig",
        "alg": "RS256",
        "n": _b64url(pub_numbers.n),
        "e": _b64url(pub_numbers.e),
    }
    # Prime the module-level cache so no network fetch happens.
    claims_module._JWKS_CACHE.put(ISSUER, {KID: jwk})
    return private_key


def _make_token(private_key, **overrides):
    now = int(time.time())
    payload = {
        "iss": ISSUER,
        "aud": CLIENT_ID,
        "sub": "sub-1",
        "oid": "oid-1",
        "name": "Alice",
        "upn": "alice@x.com",
        "iat": now,
        "exp": now + 3600,
        "nbf": now - 10,
    }
    payload.update(overrides)
    token = pyjwt.encode(
        payload, private_key, algorithm="RS256", headers={"kid": KID}
    )
    return token


def test_valid_bearer_token(rsa_keypair):
    token = _make_token(rsa_keypair)
    identity = _run(validate_bearer, f"Bearer {token}", _settings())
    assert identity.subject == "oid-1"
    assert identity.issuer == ISSUER
    assert identity.email == "alice@x.com"
    assert identity.provider == "entra"


def test_federated_bearer_token(rsa_keypair):
    token = _make_token(
        rsa_keypair, idtyp="ref", ident="Facebook", oid="oid-fed"
    )
    identity = _run(validate_bearer, f"Bearer {token}", _settings())
    assert identity.provider == "facebook"
    assert identity.subject == "oid-fed"


def test_missing_authorization_header(rsa_keypair):
    with pytest.raises(IdentityValidationError):
        _run(validate_bearer, None, _settings())


def test_non_bearer_scheme(rsa_keypair):
    token = _make_token(rsa_keypair)
    with pytest.raises(IdentityValidationError):
        _run(validate_bearer, f"Basic {token}", _settings())


def test_wrong_audience_rejected(rsa_keypair):
    token = _make_token(rsa_keypair, aud="some-other-client")
    with pytest.raises(IdentityValidationError):
        _run(validate_bearer, f"Bearer {token}", _settings())


def test_wrong_issuer_rejected(rsa_keypair):
    token = _make_token(rsa_keypair, iss="https://evil.example/v2.0")
    with pytest.raises(IdentityValidationError):
        _run(validate_bearer, f"Bearer {token}", _settings())


def test_expired_token_rejected(rsa_keypair):
    token = _make_token(rsa_keypair, exp=int(time.time()) - 100)
    with pytest.raises(IdentityValidationError):
        _run(validate_bearer, f"Bearer {token}", _settings())


def test_tampered_token_rejected(rsa_keypair):
    token = _make_token(rsa_keypair)
    # Flip a character in the payload segment to break the signature.
    header, payload, sig = token.split(".")
    payload_bytes = base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))
    tampered = json.loads(payload_bytes)
    tampered["oid"] = "attacker-oid"
    new_payload = base64.urlsafe_b64encode(
        json.dumps(tampered).encode()
    ).rstrip(b"=").decode()
    tampered_token = f"{header}.{new_payload}.{sig}"
    with pytest.raises(IdentityValidationError):
        _run(validate_bearer, f"Bearer {tampered_token}", _settings())


def test_alg_none_rejected(rsa_keypair):
    # An unsigned (alg=none) token must be rejected outright.
    now = int(time.time())
    payload = {
        "iss": ISSUER,
        "aud": CLIENT_ID,
        "oid": "oid-1",
        "iat": now,
        "exp": now + 3600,
    }
    header = base64.urlsafe_b64encode(
        json.dumps({"alg": "none", "typ": "JWT"}).encode()
    ).rstrip(b"=").decode()
    body = base64.urlsafe_b64encode(json.dumps(payload).encode()).rstrip(b"=").decode()
    token = f"{header}.{body}."
    with pytest.raises(IdentityValidationError):
        _run(validate_bearer, f"Bearer {token}", _settings())


def test_unknown_kid_rejected(rsa_keypair, monkeypatch):
    # A token signed with a kid the issuer doesn't publish. Stub the JWKS
    # fetch to return only the known kid, so no network is touched.
    async def _no_fetch(issuer, client_id, jwks_host_override=""):
        return {KID: claims_module._JWKS_CACHE._keys[ISSUER][KID]}

    monkeypatch.setattr(claims_module, "_fetch_jwks", _no_fetch)
    other_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    now = int(time.time())
    payload = {
        "iss": ISSUER,
        "aud": CLIENT_ID,
        "oid": "oid-1",
        "iat": now,
        "exp": now + 3600,
    }
    token = pyjwt.encode(
        payload, other_key, algorithm="RS256", headers={"kid": "unknown-kid"}
    )
    with pytest.raises(IdentityValidationError):
        _run(validate_bearer, f"Bearer {token}", _settings())


def test_jwks_host_override_swaps_host_only():
    """External ID: token `iss` is the default host, but the JWKS is served
    from the custom-domain host. The override must swap scheme+netloc only,
    preserving the tenant path."""
    from foundry_api.auth.claims import _apply_jwks_host_override

    default_iss = (
        "https://70e32804-8661-4b90-969c-f364920c5e57.ciamlogin.com/"
        "70e32804-8661-4b90-969c-f364920c5e57/v2.0"
    )
    custom_host = "https://occipterafoundry.ciamlogin.com"
    result = _apply_jwks_host_override(default_iss, custom_host)
    assert result == (
        "https://occipterafoundry.ciamlogin.com/"
        "70e32804-8661-4b90-969c-f364920c5e57/v2.0"
    )


def test_jwks_host_override_noop_when_blank():
    """A blank override leaves the issuer untouched (standard tenants)."""
    from foundry_api.auth.claims import _apply_jwks_host_override

    iss = "https://login.microsoftonline.com/t/v2.0"
    assert _apply_jwks_host_override(iss, "") == iss


def test_jwks_url_uses_v2_path_and_appid_for_external_id():
    """Entra External ID tenants require ``/discovery/v2.0/keys?appid=...``.

    Regression: the original fetch used ``/discovery/keys`` (no ``appid``),
    which 404s on External ID (customer-identity) tenants.
    """
    import urllib.request

    captured: dict[str, str] = {}

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return json.dumps({"keys": [{"kid": KID, "n": "n", "e": "e"}]}).encode()

    def _fake_urlopen(url, timeout=None):
        captured["url"] = url
        return _FakeResp()

    original = urllib.request.urlopen
    urllib.request.urlopen = _fake_urlopen
    try:
        keys = claims_module._fetch_jwks_sync(ISSUER, CLIENT_ID)
    finally:
        urllib.request.urlopen = original

    assert keys == {KID: {"kid": KID, "n": "n", "e": "e"}}
    # The discovery path is anchored at the tenant base (issuer minus /v2.0).
    tenant_base = ISSUER[: -len("/v2.0")]
    assert captured["url"] == (
        f"{tenant_base}/discovery/v2.0/keys?appid={CLIENT_ID}"
    )


def test_jwks_url_omits_appid_when_client_id_blank():
    """A blank client id must not append a dangling ``?appid=`` param."""
    import urllib.request

    captured: dict[str, str] = {}

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return json.dumps({"keys": [{"kid": KID, "n": "n", "e": "e"}]}).encode()

    def _fake_urlopen(url, timeout=None):
        captured["url"] = url
        return _FakeResp()

    original = urllib.request.urlopen
    urllib.request.urlopen = _fake_urlopen
    try:
        claims_module._fetch_jwks_sync(ISSUER, "")
    finally:
        urllib.request.urlopen = original

    tenant_base = ISSUER[: -len("/v2.0")]
    assert captured["url"] == f"{tenant_base}/discovery/v2.0/keys"


def _run(coro_func, *args):
    import asyncio

    return asyncio.run(coro_func(*args))


# ---------------------------------------------------------------------------
# bearer_token_exp_seconds (log-gateway session re-validation)
# ---------------------------------------------------------------------------


def _b64url(data: dict) -> str:
    return (
        base64.urlsafe_b64encode(json.dumps(data).encode()).rstrip(b"=").decode()
    )


def test_bearer_token_exp_seconds_reads_exp_claim():
    from foundry_api.auth.claims import bearer_token_exp_seconds

    token = f"{_b64url({'alg': 'RS256'})}.{_b64url({'exp': 1234567890})}.sig"
    assert bearer_token_exp_seconds(f"Bearer {token}") == 1234567890.0


def test_bearer_token_exp_seconds_none_on_malformed_or_missing():
    from foundry_api.auth.claims import bearer_token_exp_seconds

    assert bearer_token_exp_seconds(None) is None
    assert bearer_token_exp_seconds("Bearer not-a-jwt") is None
    # No exp claim -> None (the session is never force-terminated).
    token = f"{_b64url({'alg': 'RS256'})}.{_b64url({'sub': 'x'})}.sig"
    assert bearer_token_exp_seconds(f"Bearer {token}") is None


# --- plan 08: access tokens, id-token policy, JWKS refetch limits ------------

def _config(**kw):
    from auth_core.claims import AuthConfig

    base = dict(mode="oidc", issuers=(ISSUER,), client_id=CLIENT_ID, api_audience="api://cvf-api")
    base.update(kw)
    return AuthConfig(**base)


def test_access_token_with_scope_is_accepted(rsa_keypair):
    token = _make_token(rsa_keypair, aud="api://cvf-api", scp="access_as_user")
    identity = _run(validate_bearer, f"Bearer {token}", _config(accept_id_token=False))
    assert identity.subject == "oid-1"


def test_access_token_without_required_scope_is_forbidden(rsa_keypair):
    from auth_core.claims import InsufficientScopeError

    token = _make_token(rsa_keypair, aud="api://cvf-api", scp="something_else")
    with pytest.raises(InsufficientScopeError):
        _run(validate_bearer, f"Bearer {token}", _config())


def test_worker_role_token_is_accepted(rsa_keypair):
    token = _make_token(rsa_keypair, aud="api://cvf-api", roles=["Worker"])
    assert _run(validate_bearer, f"Bearer {token}", _config()).subject == "oid-1"


def test_id_token_rejected_when_policy_off_but_allowed_during_transition(rsa_keypair):
    token = _make_token(rsa_keypair)  # aud = client id, no scp/roles = an id token
    with pytest.raises(IdentityValidationError):
        _run(validate_bearer, f"Bearer {token}", _config(accept_id_token=False))
    assert _run(validate_bearer, f"Bearer {token}", _config(accept_id_token=True)).subject == "oid-1"


def test_token_for_another_audience_is_rejected(rsa_keypair):
    token = _make_token(rsa_keypair, aud="api://someone-else", scp="access_as_user")
    with pytest.raises(IdentityValidationError):
        _run(validate_bearer, f"Bearer {token}", _config())


def test_unknown_kid_causes_at_most_one_jwks_fetch(rsa_keypair, monkeypatch):
    """1000 tokens with random kids within the refresh window refetch once."""
    import asyncio

    calls = {"n": 0}

    async def fake_fetch(issuer, client_id, override=""):
        calls["n"] += 1
        return dict(claims_module._JWKS_CACHE._keys[issuer])

    import auth_core.claims as core

    monkeypatch.setattr(core, "_fetch_jwks", fake_fetch)

    def token_with_kid(kid):
        now = int(time.time())
        payload = {"iss": ISSUER, "aud": CLIENT_ID, "oid": "o", "iat": now, "exp": now + 600}
        return pyjwt.encode(payload, rsa_keypair, algorithm="RS256", headers={"kid": kid})

    async def attempt(i):
        try:
            await validate_bearer(f"Bearer {token_with_kid(f'bogus-{i}')}", _config())
        except IdentityValidationError:
            pass

    async def storm():
        await asyncio.gather(*(attempt(i) for i in range(200)))

    asyncio.run(storm())
    assert calls["n"] <= 1
