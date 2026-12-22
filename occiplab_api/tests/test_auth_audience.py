"""Which `aud` values an access token may carry.

Entra v2.0 access tokens name the API by its app (client) id, not by its Application ID URI; the default URI is
``api://<client id>``. So with a sign-in app and a separate API app, the API must accept the API app's id even though it was
configured by URI (``AUTH_API_AUDIENCE=api://<id>``), or every sign-in is refused.
"""

import asyncio
import base64
import time

import jwt as pyjwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from cvf_core.auth import claims as claims_module
from cvf_core.auth.claims import IdentityValidationError, validate_bearer
from occiplab_api.config import AuthSettings, auth_config_from_settings

ISSUER = "https://login.microsoftonline.com/test-tenant/v2.0"
SPA_CLIENT_ID = "11111111-1111-1111-1111-111111111111"
API_APP_ID = "22222222-2222-2222-2222-222222222222"
KID = "aud-kid"


@pytest.fixture()
def key():
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    numbers = private.public_key().public_numbers()

    def b64(n: int) -> str:
        return base64.urlsafe_b64encode(n.to_bytes((n.bit_length() + 7) // 8, "big")).rstrip(b"=").decode()

    claims_module._JWKS_CACHE.put(ISSUER, {KID: {"kty": "RSA", "kid": KID, "use": "sig", "alg": "RS256", "n": b64(numbers.n), "e": b64(numbers.e)}})
    return private


def _settings(api_audience: str):
    return auth_config_from_settings(AuthSettings(mode="oidc", issuers=(ISSUER,), client_id=SPA_CLIENT_ID, dev_user="local-dev",
                        require_production=False, jwks_host_override="", api_audience=api_audience))


def _validate(key, audience, api_audience: str) -> bool:
    now = int(time.time())
    token = pyjwt.encode(
        {"iss": ISSUER, "aud": audience, "sub": "s", "oid": "o", "name": "A", "scp": "access_as_user", "iat": now, "exp": now + 600, "nbf": now - 5},
        key, algorithm="RS256", headers={"kid": KID},
    )
    try:
        asyncio.run(validate_bearer(f"Bearer {token}", _settings(api_audience)))
        return True
    except IdentityValidationError:
        return False


def test_a_v2_token_for_the_api_app_is_accepted_when_the_audience_is_set_by_uri(key):
    assert _validate(key, API_APP_ID, f"api://{API_APP_ID}")


def test_a_v1_style_token_naming_the_uri_is_still_accepted(key):
    assert _validate(key, f"api://{API_APP_ID}", f"api://{API_APP_ID}")


def test_the_sign_in_apps_own_id_is_still_accepted(key):
    assert _validate(key, SPA_CLIENT_ID, f"api://{API_APP_ID}")


def test_another_apps_id_is_refused(key):
    assert not _validate(key, "33333333-3333-3333-3333-333333333333", f"api://{API_APP_ID}")


def test_a_custom_uri_does_not_make_up_an_id(key):
    # With a custom Application ID URI there is no id to derive: only the URI and the sign-in app's id are accepted.
    assert _validate(key, "api://my-api", "api://my-api")
    assert not _validate(key, API_APP_ID, "api://my-api")


def test_without_an_api_audience_only_the_sign_in_apps_id_is_accepted(key):
    assert _validate(key, SPA_CLIENT_ID, "")
    assert not _validate(key, API_APP_ID, "")
