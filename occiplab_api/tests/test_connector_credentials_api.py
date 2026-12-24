"""The connector credential: point lookup, hash compare, revoked everywhere,
and a credential for pool A cannot touch pool B."""

from __future__ import annotations

from occiplab_api.compute.credentials import CREDENTIAL_PREFIX, hash_secret, new_secret
from occiplab_api.tests.test_connector_fixtures import (  # noqa: F401  (env is a fixture)
    env,
    offer,
    pair_machine,
)

AUTHED_ROUTES = [
    ("POST", "/connector/v1/heartbeat", {"connectorVersion": "0.1.0", "status": "idle", "capabilities": {}}),
    ("POST", "/connector/v1/assignments:next", offer()),
    ("GET", "/connector/v1/bundles/tracking", None),
]


def _auth(credential: str) -> dict:
    return {"Authorization": f"Connector {credential}"}


def test_a_valid_credential_passes_on_every_route(env):
    client, _, _ = env
    body = pair_machine(client)
    headers = _auth(body["credential"])
    assert client.post("/connector/v1/heartbeat", json=AUTHED_ROUTES[0][2], headers=headers).status_code == 200
    assert client.post("/connector/v1/assignments:next", json=AUTHED_ROUTES[1][2], headers=headers).status_code == 204
    # No bundle yet, but authed.
    assert client.get("/connector/v1/bundles/tracking", params={"platform": "win-x64"}, headers=headers).status_code == 404


def _call(client, method, path, payload, headers=None):
    return client.request(method, path, json=payload, headers=headers) if payload is not None else client.request(method, path, headers=headers)


def test_no_credential_is_a_401_on_every_route_but_pair(env):
    client, _, _ = env
    for method, path, payload in AUTHED_ROUTES:
        assert _call(client, method, path, payload).status_code == 401, path
    # pair needs no credential (the code is the proof).
    res = client.post("/connector/v1/pair", json={"code": "2345-6789", "machine": {"name": "A"}})
    assert res.status_code == 400  # the code is checked, not a 401


def test_a_wrong_secret_and_an_unknown_id_are_both_401(env):
    client, _, fakes = env
    body = pair_machine(client)
    # Wrong secret, known id.
    bad_secret = f"{CREDENTIAL_PREFIX}{body['poolId']}.{body['connectorId']}.{new_secret()}"
    assert client.post("/connector/v1/heartbeat", json=AUTHED_ROUTES[0][2], headers=_auth(bad_secret)).status_code == 401
    # Unknown id, well-shaped secret.
    unknown = f"{CREDENTIAL_PREFIX}{body['poolId']}.AG0000000000000000000000000.{new_secret()}"
    assert client.post("/connector/v1/heartbeat", json=AUTHED_ROUTES[0][2], headers=_auth(unknown)).status_code == 401
    # Malformed: not a credential at all.
    assert client.post("/connector/v1/heartbeat", json=AUTHED_ROUTES[0][2], headers=_auth("not-a-credential")).status_code == 401
    # The row's hash is the only secret at rest.
    row = fakes["connector_repo"].get(body["poolId"], body["connectorId"])
    assert row["credentialHash"] == hash_secret(body["credential"].split(".", 2)[2])


def test_a_credential_for_pool_a_cannot_touch_pool_b(env):
    client, _, fakes = env
    a = pair_machine(client, name="Machine A")
    b = pair_machine(client, name="Machine B")
    assert a["poolId"] == b["poolId"]  # one personal pool per user: the cross-pool case is a foreign pool
    # A credential shaped for a pool the connector is not in: the row is not there.
    foreign = f"{CREDENTIAL_PREFIX}PL0000000000000000000000000.{a['connectorId']}.{a['credential'].split('.', 2)[2]}"
    res = client.post("/connector/v1/heartbeat", json=AUTHED_ROUTES[0][2], headers=_auth(foreign))
    assert res.status_code == 401
    # And the connector's own pool id is the one from its row: a request under another pool's id fails too.
    other_pool = f"{CREDENTIAL_PREFIX}PL9999999999999999999999999.{a['connectorId']}.{a['credential'].split('.', 2)[2]}"
    assert client.post("/connector/v1/heartbeat", json=AUTHED_ROUTES[0][2], headers=_auth(other_pool)).status_code == 401


def test_a_revoked_connector_gets_401_connector_revoked_on_every_route(env):
    client, container, fakes = env
    body = pair_machine(client)
    import asyncio

    asyncio.run(container.services["compute"].revoke(body["poolId"], body["connectorId"]))
    headers = _auth(body["credential"])
    for method, path, payload in AUTHED_ROUTES:
        res = _call(client, method, path, payload, headers)
        assert res.status_code == 401, path
        assert res.json()["detail"] == "Connector revoked", path
        assert res.json()["code"] == "connector.revoked", path
