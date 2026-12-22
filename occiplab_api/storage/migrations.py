"""Storage migrations: one-off copies of data from an old table layout to the new one.

Rules every migration here follows, so one can be run at every start-up, by several replicas at once, and be rolled back:

* **Idempotent.** A row that already exists in the new table is left alone, so running it again (or two replicas running it
  together) copies nothing twice and never overwrites a newer row.
* **Non-destructive.** The old table is only read. It is dropped by a separate, explicit step (``--drop-legacy``) that first
  checks every old row is present in the new table. Until then old code can still run against the old table.
* **Counted.** It reports how many rows it saw, copied and skipped, so the log shows what happened.

    python -m occiplab_api.storage.migrations                 # copy what is missing, print the counts
    python -m occiplab_api.storage.migrations --drop-legacy   # after a release has run cleanly: drop the old table(s)
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from functools import partial
from typing import Any

from azure.core.exceptions import HttpResponseError, ResourceExistsError

from occiplab_api.storage.repositories.reannotation_repository import table_is_missing
from occiplab_api.storage.table_client import (
    LEGACY_TABLE_JOB_REANNOTATION,
    TABLE_JOB_REANNOTATION,
    TableClientFactory,
)

logger = logging.getLogger(__name__)


@dataclass
class CopyReport:
    table: str
    legacy_found: bool = False
    seen: int = 0
    copied: int = 0
    skipped: int = 0

    def line(self) -> str:
        if not self.legacy_found:
            return f"{self.table}: no old table, nothing to copy"
        return f"{self.table}: {self.seen} old rows, {self.copied} copied, {self.skipped} already there"


def _clean(entity: Any) -> dict[str, Any]:
    """The row's own columns, without the service's metadata (the copy gets its own)."""
    return {key: value for key, value in dict(entity).items() if key not in ("Timestamp", "etag")}


def copy_table(factory: TableClientFactory, legacy_name: str, new_name: str) -> CopyReport:
    """Copy every row of ``legacy_name`` that is not yet in ``new_name``. Same keys, same columns."""
    report = CopyReport(table=new_name)
    legacy = factory.get(legacy_name)
    new = factory.get(new_name)
    try:
        rows = factory.execute(lambda: list(legacy.query_entities("PartitionKey ne ''")))
    except HttpResponseError as exc:
        if table_is_missing(exc):
            return report
        raise
    report.legacy_found = True
    for entity in rows:
        report.seen += 1
        row = _clean(entity)
        try:
            factory.execute(partial(new.create_entity, row))
            report.copied += 1
        except ResourceExistsError:
            report.skipped += 1
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 409:
                report.skipped += 1
            else:
                raise
    return report


def run_migrations(factory: TableClientFactory) -> list[CopyReport]:
    """Everything that must be copied before the new layout is the only one in use."""
    reports = [copy_table(factory, LEGACY_TABLE_JOB_REANNOTATION, TABLE_JOB_REANNOTATION)]
    for report in reports:
        if report.copied:
            # Rare and worth seeing: rows were really moved.
            logger.warning("Storage migration: %s", report.line())
        elif report.legacy_found:
            logger.info("Storage migration: %s", report.line())
    return reports


def drop_legacy_tables(factory: TableClientFactory) -> list[str]:
    """Drop the old tables, but only when every row in them is already in the new ones. Returns what was dropped."""
    dropped = []
    for legacy_name, new_name in ((LEGACY_TABLE_JOB_REANNOTATION, TABLE_JOB_REANNOTATION),):
        report = copy_table(factory, legacy_name, new_name)  # copies anything still missing, then it is complete
        if not report.legacy_found:
            continue
        legacy, new = factory.get(legacy_name), factory.get(new_name)
        old_keys = {(e["PartitionKey"], e["RowKey"]) for e in factory.execute(lambda: list(legacy.query_entities("PartitionKey ne ''")))}
        new_keys = {(e["PartitionKey"], e["RowKey"]) for e in factory.execute(lambda: list(new.query_entities("PartitionKey ne ''")))}
        missing = old_keys - new_keys
        if missing:
            raise RuntimeError(f"Not dropping {legacy_name}: {len(missing)} rows are not in {new_name}")
        factory.service_client().delete_table(legacy_name)
        dropped.append(legacy_name)
    return dropped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drop-legacy", action="store_true", help="drop the old tables once everything is copied")
    args = parser.parse_args(argv)

    from occiplab_api.config import load_settings
    from occiplab_api.config.container import build_container

    container = build_container(load_settings())
    factory = container.table_factory
    if factory is None:
        print("Tables are not configured for this process.")
        return 1
    factory.ensure_tables()
    for report in run_migrations(factory):
        print(report.line())
    if args.drop_legacy:
        dropped = drop_legacy_tables(factory)
        print("dropped:", ", ".join(dropped) if dropped else "nothing (no old tables)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
