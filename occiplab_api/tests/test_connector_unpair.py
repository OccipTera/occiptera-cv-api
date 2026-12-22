"""``POST /connector/v1/unpair``: a machine removes only itself, by its own credential."""

from __future__ import annotations

import logging

from occiplab_api.tests.test_connector_fixtures import env, pair_machine  # noqa: F401  (env is a fixture)

HB = {"connectorVersion": "0.1.0", "status": "idle", "capabilities": {"gpus": []}}


def _auth(credential: str) -> dict:
    return {"Authorization": f"Connector {credential}"}


def _ids(client) -> list[str]:
    return [m["machineId"] for m in client.get("/api/v1/compute/machines").json()["items"]]


def test_unpair_removes_the_machine_and_the_next_heartbeat_is_revoked(env):
    client, _, _ = env
    body = pair_machine(client)
    assert body["connectorId"] in _ids(client)
    res = client.post("/connector/v1/unpair", headers=_auth(body["credential"]))
    assert res.status_code == 204
    assert res.content == b""
    assert _ids(client) == []
    hb = client.post("/connector/v1/heartbeat", json=HB, headers=_auth(body["credential"]))
    assert hb.status_code == 401
    assert hb.json()["code"] == "connector.revoked"


def test_unpair_revokes_only_the_caller(env):
    client, _, _ = env
    a = pair_machine(client, name="A")
    b = pair_machine(client, name="B")
    assert client.post("/connector/v1/unpair", headers=_auth(a["credential"])).status_code == 204
    assert _ids(client) == [b["connectorId"]]
    assert client.post("/connector/v1/heartbeat", json=HB, headers=_auth(b["credential"])).status_code == 200
    assert client.post("/connector/v1/heartbeat", json=HB, headers=_auth(a["credential"])).status_code == 401


def test_no_input_can_pick_another_machine(env):
    client, _, _ = env
    a = pair_machine(client, name="A")
    b = pair_machine(client, name="B")
    # An id in the body, the query or the path is ignored or does not route; B is untouched.
    res = client.post(
        "/connector/v1/unpair", params={"connectorId": b["connectorId"], "poolId": b["poolId"]},
        json={"connectorId": b["connectorId"], "poolId": b["poolId"]}, headers=_auth(a["credential"]),
    )
    assert res.status_code == 204
    assert client.post(f"/connector/v1/unpair/{b['connectorId']}", headers=_auth(a["credential"])).status_code in (404, 405)
    assert _ids(client) == [b["connectorId"]]
    assert client.post("/connector/v1/heartbeat", json=HB, headers=_auth(b["credential"])).status_code == 200


def test_unauthenticated_unpair_is_refused_and_removes_nothing(env):
    client, _, _ = env
    body = pair_machine(client)
    assert client.post("/connector/v1/unpair").status_code == 401
    assert client.post("/connector/v1/unpair", headers={"Authorization": "Connector junk"}).status_code == 401
    assert client.post("/connector/v1/unpair", headers={"Authorization": f"Bearer {body['credential']}"}).status_code == 401
    bad = body["credential"].rsplit(".", 1)[0] + ".wrongsecret"
    assert client.post("/connector/v1/unpair", headers=_auth(bad)).status_code == 401
    assert _ids(client) == [body["connectorId"]]


def test_a_second_unpair_with_the_same_credential_is_refused(env):
    client, _, _ = env
    body = pair_machine(client)
    assert client.post("/connector/v1/unpair", headers=_auth(body["credential"])).status_code == 204
    again = client.post("/connector/v1/unpair", headers=_auth(body["credential"]))
    assert again.status_code == 401
    assert again.json()["code"] == "connector.revoked"


def test_unpair_is_audited_once_without_the_credential(env, caplog):
    client, _, _ = env
    body = pair_machine(client)
    with caplog.at_level(logging.INFO, logger="occiplab.audit"):
        client.post("/connector/v1/unpair", headers=_auth(body["credential"]))
        client.post("/connector/v1/unpair", headers=_auth(body["credential"]))
    events = [r for r in caplog.records if getattr(r, "audit_event", None) == "compute.machine_removed"]
    assert len(events) == 1
    fields = events[0].audit_fields
    assert fields["pool"] == body["poolId"] and fields["connector"] == body["connectorId"]
    assert body["credential"] not in events[0].getMessage()
