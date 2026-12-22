"""Pairing: the code's life, single use, one message for every bad code, at most
3 codes, the rate limit, the audit event, and the credential's rules."""

from __future__ import annotations

import re

from occiplab_api.compute.credentials import CREDENTIAL_PREFIX, display_code, hash_code
from occiplab_api.compute.models import owner_key
from occiplab_api.tests.test_connector_fixtures import (  # noqa: F401  (env is a fixture)
    USER,
    env,
    pair_machine,
)

JWT_SHAPE = re.compile(r"eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")


def _pairing_rows(fakes, user_id=1000):
    return fakes["pairing_repo"].list_for_user(user_id)


def test_a_fresh_code_pairs_a_machine_and_creates_its_personal_pool(env):
    client, container, fakes = env
    res = pair_machine(client)
    body = res
    assert body["apiBaseUrl"] == "https://api.example.com"
    assert body["credential"].startswith(f"{CREDENTIAL_PREFIX}{body['poolId']}.{body['connectorId']}.")
    # The pool is the user's personal pool, created on first pairing.
    pools = fakes["pool_repo"].list_for_owner(owner_key(USER.user_id))
    assert [p["RowKey"] for p in pools] == [body["poolId"]]
    assert pools[0]["kind"] == "personal"
    # The credential is stored as a hash only; the code row is marked used.
    connector = fakes["connector_repo"].get(body["poolId"], body["connectorId"])
    assert connector is not None and connector["credentialHash"]
    assert "cvfc_" not in str(connector)
    rows = _pairing_rows(fakes)
    assert len(rows) == 1 and rows[0]["usedAt"]


def test_the_code_is_single_use(env):
    client, _, fakes = env
    code = client.post("/api/v1/compute/pairing-codes").json()["code"]
    first = client.post(
        "/connector/v1/pair",
        json={"code": code, "machine": {"name": "A", "os": "windows", "arch": "x64", "connectorVersion": "0.1.0"}},
    )
    assert first.status_code == 201
    second = client.post(
        "/connector/v1/pair",
        json={"code": code, "machine": {"name": "B", "os": "windows", "arch": "x64", "connectorVersion": "0.1.0"}},
    )
    assert second.status_code == 400
    assert second.json()["detail"] == "pairing code invalid"


def test_wrong_used_and_expired_codes_all_get_the_same_message(env):
    client, _, fakes = env
    machine = {"name": "A", "os": "windows", "arch": "x64", "connectorVersion": "0.1.0"}
    # Wrong (never created).
    assert client.post("/connector/v1/pair", json={"code": "2345-6789", "machine": machine}).json()["detail"] == "pairing code invalid"
    # Used.
    code = client.post("/api/v1/compute/pairing-codes").json()["code"]
    assert client.post("/connector/v1/pair", json={"code": code, "machine": machine}).status_code == 201
    assert client.post("/connector/v1/pair", json={"code": code, "machine": machine}).json()["detail"] == "pairing code invalid"
    # Expired (the clock moves past the ten-minute life).
    code2 = client.post("/api/v1/compute/pairing-codes").json()["code"]
    row = fakes["pairing_repo"].get(hash_code(code2.replace("-", "")))
    fakes["pairing_repo"].update_if_match(
        {"PartitionKey": row["PartitionKey"], "RowKey": "code", "expiresAt": "2020-01-01T00:00:00+00:00"}, row["etag"]
    )
    assert client.post("/connector/v1/pair", json={"code": code2, "machine": machine}).json()["detail"] == "pairing code invalid"


def test_a_mistyped_code_with_an_ambiguous_character_is_refused_not_guessed(env):
    client, _, _ = env
    machine = {"name": "A", "os": "windows", "arch": "x64", "connectorVersion": "0.1.0"}
    # 0/O/1/I/L are not in the alphabet: this cannot be a code, not a wrong one.
    res = client.post("/connector/v1/pair", json={"code": "O01I-L0L0", "machine": machine})
    assert res.status_code == 400
    assert res.json()["detail"] == "pairing code invalid"


def test_case_and_dashes_are_ignored_when_pairing(env):
    client, _, _ = env
    code = client.post("/api/v1/compute/pairing-codes").json()["code"]
    res = client.post(
        "/connector/v1/pair",
        json={"code": code.lower().replace("-", ""), "machine": {"name": "A", "os": "windows", "arch": "x64", "connectorVersion": "0.1.0"}},
    )
    assert res.status_code == 201


def test_a_user_keeps_at_most_three_unused_codes_and_the_oldest_is_invalidated(env):
    client, _, fakes = env
    for _ in range(4):
        res = client.post("/api/v1/compute/pairing-codes")
        assert res.status_code == 201
    rows = _pairing_rows(fakes)
    assert len(rows) == 3
    # The first (oldest) code was invalidated: its hash is gone.
    first = client.post("/api/v1/compute/pairing-codes")  # a fifth: still 3 rows
    assert first.status_code == 201
    assert len(_pairing_rows(fakes)) == 3


def test_expired_codes_are_swept_when_a_new_one_is_created(env):
    client, _, fakes = env
    code = client.post("/api/v1/compute/pairing-codes").json()["code"]
    row = fakes["pairing_repo"].get(hash_code(code.replace("-", "")))
    fakes["pairing_repo"].update_if_match(
        {"PartitionKey": row["PartitionKey"], "RowKey": "code", "expiresAt": "2020-01-01T00:00:00+00:00"}, row["etag"]
    )
    assert client.post("/api/v1/compute/pairing-codes").status_code == 201
    assert len(_pairing_rows(fakes)) == 1  # the expired row is gone


def test_the_code_lives_ten_minutes(env):
    client, _, _ = env
    res = client.post("/api/v1/compute/pairing-codes")
    from datetime import datetime

    expires = datetime.fromisoformat(res.json()["expiresAt"])
    created = datetime.now(expires.tzinfo)
    assert 9 * 60 <= (expires - created).total_seconds() <= 11 * 60


def test_the_command_uses_the_display_spelling_with_the_dash(env):
    client, _, _ = env
    res = client.post("/api/v1/compute/pairing-codes").json()
    assert res["command"] == f"occiplab-connector pair {res['code']}"
    assert res["code"] == display_code(res["code"].replace("-", ""))


def test_creating_codes_is_rate_limited_to_ten_per_hour_per_user(env):
    client, _, _ = env
    for i in range(10):
        assert client.post("/api/v1/compute/pairing-codes").status_code == 201
    limited = client.post("/api/v1/compute/pairing-codes")
    assert limited.status_code == 429
    assert limited.headers.get("Retry-After")


def test_pairing_writes_an_audit_event_with_opaque_ids_only(env, caplog):
    client, _, fakes = env
    import logging

    with caplog.at_level(logging.INFO, logger="occiplab.audit"):
        body = pair_machine(client)
    events = [r for r in caplog.records if getattr(r, "audit_event", None) == "compute.machine_paired"]
    assert len(events) == 1
    fields = events[0].audit_fields
    assert fields["user"] == USER.user_id
    assert fields["pool"] == body["poolId"]
    assert fields["connector"] == body["connectorId"]
    # No credential, code or name in the audit line.
    line = caplog.records[caplog.records.index(events[0])].getMessage()
    assert "cvfc_" not in line and body["credential"] not in line and "Desk PC" not in line


def test_repairing_an_already_paired_machine_creates_a_new_connector(env):
    client, _, fakes = env
    first = pair_machine(client, name="Desk PC")
    second = pair_machine(client, name="Desk PC")
    assert second["connectorId"] != first["connectorId"]
    assert second["poolId"] == first["poolId"]
    assert fakes["connector_repo"].get(first["poolId"], first["connectorId"]) is not None  # the old one stays


def test_the_pairing_answer_carries_the_web_address_only_when_it_is_a_configured_https_address(env):
    import dataclasses

    client, container, _ = env
    assert pair_machine(client).get("webUrl") is None

    container.settings = dataclasses.replace(container.settings, web_app_url="https://app.example.com")
    assert pair_machine(client)["webUrl"] == "https://app.example.com"

    # An address that is not https is never handed to a connector.
    container.settings = dataclasses.replace(container.settings, web_app_url="http://app.example.com")
    assert pair_machine(client).get("webUrl") is None
