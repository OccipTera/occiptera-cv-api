"""The SDK table stand-in honours the update mode: MERGE keeps what is not sent, REPLACE drops it."""

from __future__ import annotations

import pytest
from azure.core.exceptions import ResourceNotFoundError
from azure.data.tables import UpdateMode

from occiplab_api.tests.fakes.sdk_table import SdkTableClient


def _seeded() -> SdkTableClient:
    client = SdkTableClient()
    client.upsert_entity({"PartitionKey": "p", "RowKey": "r", "a": "one", "b": 2}, mode=UpdateMode.MERGE)
    return client


@pytest.mark.parametrize("method", ["upsert_entity", "update_entity"])
def test_merge_keeps_properties_that_are_not_sent(method):
    client = _seeded()
    getattr(client, method)({"PartitionKey": "p", "RowKey": "r", "a": "changed"}, mode=UpdateMode.MERGE)
    row = client.get_entity("p", "r")
    assert row["a"] == "changed" and row["b"] == 2


@pytest.mark.parametrize("method", ["upsert_entity", "update_entity"])
def test_replace_drops_properties_that_are_not_sent(method):
    client = _seeded()
    getattr(client, method)({"PartitionKey": "p", "RowKey": "r", "a": "changed"}, mode=UpdateMode.REPLACE)
    row = client.get_entity("p", "r")
    assert row["a"] == "changed" and "b" not in row
    assert "b" not in client.wire["r"]


@pytest.mark.parametrize("mode", [UpdateMode.MERGE, UpdateMode.REPLACE, None])
def test_update_of_a_missing_row_is_a_404_and_creates_nothing(mode):
    client = SdkTableClient()
    with pytest.raises(ResourceNotFoundError) as caught:
        client.update_entity({"PartitionKey": "p", "RowKey": "missing", "a": 1}, mode=mode)
    assert caught.value.status_code == 404
    assert client.wire == {}
