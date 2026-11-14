"""Storage layer: Azure Table client factory, entity mapping, repositories.

Public surface:
- ``TableClientFactory`` — the client + retry wrapper.
- ``entities`` — the only row <-> domain mapping module.
- ``repositories`` — one repository per table.
"""

from foundry_api.storage import entities
from foundry_api.storage.table_client import (
    ALL_TABLES,
    TableClientFactory,
)

__all__ = [
    "TableClientFactory",
    "entities",
    "ALL_TABLES",
]
