"""A stand-in ``TableClient`` that converts rows the way the real SDK does.

The in-memory repository fakes keep Python objects as they are, so they cannot
see a value the table service would refuse or return in another shape. This one
runs each row through the SDK's own request and response conversion.
"""

from __future__ import annotations

import json
from typing import Any

from azure.core.exceptions import ResourceNotFoundError
from azure.data.tables import UpdateMode
from azure.data.tables._deserialize import _convert_to_entity
from azure.data.tables._serialize import _add_entity_properties


class SdkTableClient:
    def __init__(self) -> None:
        self.wire: dict[str, dict[str, Any]] = {}  # RowKey -> the JSON the service would hold

    def upsert_entity(self, entity: dict[str, Any], mode: Any = None) -> None:
        sent = json.loads(json.dumps(_add_entity_properties(entity)))
        if mode == UpdateMode.REPLACE:  # the sent row is the whole row
            self.wire[sent["RowKey"]] = sent
            return
        stored = self.wire.setdefault(sent["RowKey"], {})
        for name in sent:  # MERGE: a property that is sent replaces its old type too
            stored.pop(f"{name}@odata.type", None)
        stored.update(sent)

    def get_entity(self, partition_key: str, row_key: str) -> Any:
        if row_key not in self.wire:
            error = ResourceNotFoundError("not found")
            error.status_code = 404  # what the repository checks
            raise error
        return _convert_to_entity(dict(self.wire[row_key]))

    def update_entity(self, entity: dict[str, Any], mode: Any = None) -> None:
        """MERGE (the default) or REPLACE an existing row; the same 404 as ``get_entity`` when it is missing."""
        sent = json.loads(json.dumps(_add_entity_properties(entity)))
        row_key = sent["RowKey"]
        if row_key not in self.wire:
            error = ResourceNotFoundError("not found")
            error.status_code = 404  # what the repository checks
            raise error
        if mode == UpdateMode.REPLACE:
            self.wire[row_key] = sent
            return
        stored = self.wire[row_key]
        for name in sent:
            if name in ("PartitionKey", "RowKey"):
                continue
            stored[name] = sent[name]

    def query_entities(self, query: str, **kwargs: Any) -> list[Any]:
        """Every row: the service-side filters are covered by the Azurite tests."""
        return [_convert_to_entity(dict(row)) for row in self.wire.values()]

    def delete_entity(self, partition_key: str, row_key: str) -> None:
        self.wire.pop(row_key, None)


class SdkTableFactory:
    def __init__(self) -> None:
        self.client = SdkTableClient()

    def get(self, table_name: str) -> SdkTableClient:
        return self.client

    def execute(self, fn: Any) -> Any:
        return fn()
