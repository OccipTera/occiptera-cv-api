"""Heartbeats: online/offline from lastSeenAt, capabilities written once when
unchanged, the version gate, and a heartbeat never un-revokes."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

from occiplab_api.compute.models import ONLINE_WINDOW
from occiplab_api.tests.test_connector_fixtures import env, pair_machine  # noqa: F401  (env is a fixture)


def _auth(credential: str) -> dict:
    return {"Authorization": f"Connector {credential}"}


def _hb(status: str = "idle", version: str = "0.1.0", capabilities: dict | None = None, preparing: dict | None = None) -> dict:
    body = {"connectorVersion": version, "status": status, "capabilities": capabilities or {"gpus": []}}
    if preparing is not None:
        body["preparing"] = preparing
    return body


def test_a_heartbeat_updates_last_seen_and_makes_the_machine_online(env):
    client, _, fakes = env
    body = pair_machine(client)
    headers = _auth(body["credential"])
    res = client.post("/connector/v1/heartbeat", json=_hb(), headers=headers)
    assert res.status_code == 200
    row = fakes["connector_repo"].get(body["poolId"], body["connectorId"])
    assert row["lastSeenAt"]
    from occiplab_api.compute.models import ConnectorRecord

    record = ConnectorRecord.from_entity(row)
    assert record.online() is True
    assert res.json()["revoked"] is False
    assert res.json()["message"] is None
    assert res.json()["minConnectorVersion"] == "0.1.0"
    assert isinstance(res.json()["pollSeconds"], int)
    assert res.json()["heartbeatSeconds"] > 0


def test_a_machine_is_offline_when_its_last_seen_is_older_than_the_window(env):
    client, _, fakes = env
    body = pair_machine(client)
    client.post("/connector/v1/heartbeat", json=_hb(), headers=_auth(body["credential"]))
    row = fakes["connector_repo"].get(body["poolId"], body["connectorId"])
    stale = (datetime.now(timezone.utc) - ONLINE_WINDOW - timedelta(seconds=5)).isoformat()
    fakes["connector_repo"].update_if_match(
        {"PartitionKey": row["PartitionKey"], "RowKey": row["RowKey"], "lastSeenAt": stale}, row["etag"]
    )
    from occiplab_api.compute.models import ConnectorRecord

    record = ConnectorRecord.from_entity(fakes["connector_repo"].get(body["poolId"], body["connectorId"]))
    assert record.online() is False


def test_capabilities_are_written_only_when_their_hash_changes(env):
    client, _, fakes = env
    body = pair_machine(client)
    headers = _auth(body["credential"])
    caps = {"gpus": [{"uuid": "GPU-1", "vramMb": 24576}], "diskFreeGb": 410}
    client.post("/connector/v1/heartbeat", json=_hb(capabilities=caps), headers=headers)
    first = fakes["connector_repo"].get(body["poolId"], body["connectorId"])
    assert first["capabilitiesJson"]
    # Same capabilities again: the stored JSON is untouched (one small write, not a rewrite).
    client.post("/connector/v1/heartbeat", json=_hb(capabilities=caps), headers=headers)
    second = fakes["connector_repo"].get(body["poolId"], body["connectorId"])
    assert second["capabilitiesJson"] == first["capabilitiesJson"]
    assert second["capabilitiesHash"] == first["capabilitiesHash"]
    # Changed capabilities: written again.
    caps["diskFreeGb"] = 100
    client.post("/connector/v1/heartbeat", json=_hb(capabilities=caps), headers=headers)
    third = fakes["connector_repo"].get(body["poolId"], body["connectorId"])
    assert third["capabilitiesJson"] != first["capabilitiesJson"]


def test_a_heartbeat_never_un_revokes(env):
    client, container, fakes = env
    body = pair_machine(client)
    asyncio.run(container.services["compute"].revoke(body["poolId"], body["connectorId"]))
    res = client.post("/connector/v1/heartbeat", json=_hb(status="idle"), headers=_auth(body["credential"]))
    assert res.status_code == 401  # revoked: the credential no longer passes
    row = fakes["connector_repo"].get(body["poolId"], body["connectorId"])
    assert row["status"] == "revoked"


def test_a_below_minimum_version_gets_update_required_and_426_on_assignments(env):
    client, container, fakes = env
    body = pair_machine(client, version="0.0.9")
    headers = _auth(body["credential"])
    res = client.post("/connector/v1/heartbeat", json=_hb(version="0.0.9"), headers=headers)
    assert res.status_code == 200
    assert res.json()["message"] == "update_required"
    from occiplab_api.tests.test_connector_fixtures import offer

    res = client.post("/connector/v1/assignments:next", json=offer(), headers=headers)
    assert res.status_code == 426
    assert res.json()["code"] == "connector.update_required"
    # The heartbeat of an up-to-date machine does not say update.
    ok = pair_machine(client, version="0.2.0")
    res = client.post("/connector/v1/heartbeat", json=_hb(version="0.2.0"), headers=_auth(ok["credential"]))
    assert res.json()["message"] is None


def test_version_comparison_is_by_dotted_numbers_not_strings(env):
    from occiplab_api.compute.service import version_below

    assert version_below("0.10.0", "0.9.0") is False  # "0.10.0" < "0.9.0" as strings
    assert version_below("0.9.0", "0.10.0") is True
    assert version_below("1.0", "1.0.0") is False
    assert version_below("garbage", "0.1.0") is True


def test_the_heartbeat_response_lists_the_kinds_and_bundles_the_machine_may_run(env):
    client, _, _ = env
    body = pair_machine(client)
    res = client.post("/connector/v1/heartbeat", json=_hb(), headers=_auth(body["credential"])).json()
    # No allowedKinds set: the descriptors' machine defaults (all the offloadable kinds).
    assert set(res["kinds"]) == {"tracking.run", "reanchor.run", "training.run", "compute.selftest"}
    # No bundle is published in a development checkout: the list is empty.
    assert res["bundles"] == {}


def test_preparing_is_stored_for_the_web_app_to_show(env):
    client, _, fakes = env
    body = pair_machine(client)
    preparing = {"role": "tracking", "version": "1.0.0", "doneMb": 2150, "totalMb": 3070}
    client.post("/connector/v1/heartbeat", json=_hb(preparing=preparing), headers=_auth(body["credential"]))
    import json

    row = fakes["connector_repo"].get(body["poolId"], body["connectorId"])
    assert json.loads(row["preparingJson"]) == preparing


_BAD_VERSIONS = ["", "garbage", "\u00b2", "1.2.3.4.5", "9" * 10000, "1.2.\u0663", "0.6.0\n", "\uff10.6.0", "0.6.0-dev"]


def test_unparseable_versions_read_as_below_and_never_raise():
    from occiplab_api.compute.service import version_below

    for bad in _BAD_VERSIONS:
        assert version_below(bad, "0.6.0") is True
    assert version_below("0.5.9", "0.6.0") is True
    assert version_below("0.6.0", "0.6.0") is False
    assert version_below("0.6.1", "0.6.0") is False
    assert version_below("1.0", "0.6.0") is False


def test_a_garbage_version_in_a_heartbeat_is_stored_empty_and_answers_update_required(env):
    client, _, fakes = env
    body = pair_machine(client, version="0.2.0")
    headers = _auth(body["credential"])
    from occiplab_api.tests.test_connector_fixtures import offer

    for bad in _BAD_VERSIONS[1:]:
        res = client.post("/connector/v1/heartbeat", json=_hb(version=bad), headers=headers)
        assert res.status_code == 200, bad[:20]
        assert res.json()["message"] == "update_required"
        assert fakes["connector_repo"].get(body["poolId"], body["connectorId"])["connectorVersion"] == ""
        res = client.post("/connector/v1/assignments:next", json=offer(), headers=headers)
        assert res.status_code == 426
        # a good heartbeat afterwards restores it
        res = client.post("/connector/v1/heartbeat", json=_hb(version="0.2.0"), headers=headers)
        assert res.json()["message"] is None


def test_a_garbage_version_at_pair_time_is_stored_empty(env):
    client, _, fakes = env
    for bad in _BAD_VERSIONS[1:]:
        body = pair_machine(client, version=bad)
        assert fakes["connector_repo"].get(body["poolId"], body["connectorId"])["connectorVersion"] == "", bad[:20]
    good = pair_machine(client, version="0.6.0")
    assert fakes["connector_repo"].get(good["poolId"], good["connectorId"])["connectorVersion"] == "0.6.0"
