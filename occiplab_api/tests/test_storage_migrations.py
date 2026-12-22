"""Renaming ``JobReannotations`` to ``QualityIssues``: the copy, the fallback read, and dropping the old table.

These use the real Table SDK against Azurite (they skip when it is not running, and run in CI where it is):
the behaviours that matter here (a missing table, creating a row that exists, listing a table) only show up against the
real service.
"""

import socket
import uuid

import pytest

AZURITE_HOST, AZURITE_PORT = "127.0.0.1", 10002
ACCOUNT_URL = f"http://{AZURITE_HOST}:{AZURITE_PORT}/devstoreaccount1"
DEV_KEY = "Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw=="


def _reachable() -> bool:
    try:
        with socket.create_connection((AZURITE_HOST, AZURITE_PORT), timeout=1.0):
            return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(not _reachable(), reason="Azurite is not reachable on 127.0.0.1:10002")


@pytest.fixture()
def factory():
    from occiplab_api.config import StorageSettings
    from occiplab_api.storage.table_client import LEGACY_TABLE_JOB_REANNOTATION, TableClientFactory

    settings = StorageSettings(
        account_url=ACCOUNT_URL, account_key=DEV_KEY,
        connection_string=f"DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;AccountKey={DEV_KEY};TableEndpoint={ACCOUNT_URL};",
        retry_max_attempts=2, retry_backoff_seconds=0.05,
    )
    table_factory = TableClientFactory(settings)
    table_factory.ensure_tables()
    # A clean slate for the old table: it exists only inside a test that creates it.
    try:
        table_factory.service_client().delete_table(LEGACY_TABLE_JOB_REANNOTATION)
    except Exception:  # noqa: BLE001 - it usually does not exist
        pass
    yield table_factory
    try:
        table_factory.service_client().delete_table(LEGACY_TABLE_JOB_REANNOTATION)
    except Exception:  # noqa: BLE001
        pass


def _row(job: str, count: int, **extra) -> dict:
    return {"PartitionKey": job, "RowKey": "reannotation", "summaryJson": '{"flaggedFrames": %d}' % count,
            "issuesJson": "[]", "updatedAt": "2026-11-14T00:00:00+00:00", **extra}


def _make_legacy(factory, rows: list[dict]) -> None:
    from occiplab_api.storage.table_client import LEGACY_TABLE_JOB_REANNOTATION

    factory.service_client().create_table(LEGACY_TABLE_JOB_REANNOTATION)
    legacy = factory.get(LEGACY_TABLE_JOB_REANNOTATION)
    for row in rows:
        legacy.create_entity(row)


def _job() -> str:
    return f"mig-{uuid.uuid4().hex[:10]}"


def _cleanup(factory, jobs: list[str]) -> None:
    from occiplab_api.storage.repositories.reannotation_repository import ReannotationRepository

    repo = ReannotationRepository(factory)
    for job in jobs:
        repo.delete(job)


def test_the_new_table_is_called_quality_issues():
    from occiplab_api.storage.table_client import (
        ALL_TABLES,
        LEGACY_TABLE_JOB_REANNOTATION,
        TABLE_JOB_REANNOTATION,
    )

    assert TABLE_JOB_REANNOTATION == "QualityIssues"
    assert TABLE_JOB_REANNOTATION in ALL_TABLES and LEGACY_TABLE_JOB_REANNOTATION not in ALL_TABLES  # never re-created


def test_the_copy_brings_over_every_old_row_with_its_columns_and_leaves_the_old_table_alone(factory):
    from occiplab_api.storage.migrations import copy_table
    from occiplab_api.storage.table_client import LEGACY_TABLE_JOB_REANNOTATION, TABLE_JOB_REANNOTATION

    jobs = [_job(), _job(), _job()]
    _make_legacy(factory, [_row(j, i) for i, j in enumerate(jobs)])
    try:
        report = copy_table(factory, LEGACY_TABLE_JOB_REANNOTATION, TABLE_JOB_REANNOTATION)
        assert report.legacy_found and report.copied >= 3 and report.seen >= 3
        new = factory.get(TABLE_JOB_REANNOTATION)
        for index, job in enumerate(jobs):
            copied = new.get_entity(partition_key=job, row_key="reannotation")
            assert copied["summaryJson"] == '{"flaggedFrames": %d}' % index
            assert copied["updatedAt"] == "2026-11-14T00:00:00+00:00"
        legacy = factory.get(LEGACY_TABLE_JOB_REANNOTATION)
        assert legacy.get_entity(partition_key=jobs[0], row_key="reannotation")  # still there
    finally:
        _cleanup(factory, jobs)


def test_running_the_copy_again_copies_nothing_and_never_overwrites_a_newer_row(factory):
    from occiplab_api.storage.migrations import copy_table
    from occiplab_api.storage.table_client import LEGACY_TABLE_JOB_REANNOTATION, TABLE_JOB_REANNOTATION

    job = _job()
    _make_legacy(factory, [_row(job, 1)])
    try:
        assert copy_table(factory, LEGACY_TABLE_JOB_REANNOTATION, TABLE_JOB_REANNOTATION).copied >= 1
        new = factory.get(TABLE_JOB_REANNOTATION)
        new.upsert_entity(_row(job, 99))  # the app wrote a newer value after the first copy
        again = copy_table(factory, LEGACY_TABLE_JOB_REANNOTATION, TABLE_JOB_REANNOTATION)
        assert again.copied == 0 and again.skipped >= 1
        assert new.get_entity(partition_key=job, row_key="reannotation")["summaryJson"] == '{"flaggedFrames": 99}'
    finally:
        _cleanup(factory, [job])


def test_with_no_old_table_the_copy_does_nothing_and_does_not_fail(factory):
    from occiplab_api.storage.migrations import run_migrations

    reports = run_migrations(factory)
    assert [r.legacy_found for r in reports] == [False]
    assert "nothing to copy" in reports[0].line()


def test_a_read_falls_back_to_the_old_table_until_the_row_is_copied(factory):
    from occiplab_api.storage.repositories.reannotation_repository import ReannotationRepository

    job = _job()
    _make_legacy(factory, [_row(job, 7)])
    repo = ReannotationRepository(factory)
    try:
        found = repo.get(job)
        assert found is not None and found["summaryJson"] == '{"flaggedFrames": 7}'
        assert "etag" not in found  # the old table's version means nothing in the new one
        assert repo.get("mig-does-not-exist") is None
    finally:
        _cleanup(factory, [job])


def test_a_write_goes_to_the_new_table_and_wins_over_the_old_row(factory):
    from occiplab_api.storage.repositories.reannotation_repository import ReannotationRepository
    from occiplab_api.storage.table_client import LEGACY_TABLE_JOB_REANNOTATION, TABLE_JOB_REANNOTATION

    job = _job()
    _make_legacy(factory, [_row(job, 1)])
    repo = ReannotationRepository(factory)
    try:
        repo.upsert(_row(job, 2))  # the row exists only in the old table: this creates it in the new one
        assert repo.get(job)["summaryJson"] == '{"flaggedFrames": 2}'
        repo.upsert(_row(job, 3))  # and a second write updates it (with a real version)
        assert repo.get(job)["summaryJson"] == '{"flaggedFrames": 3}'
        assert factory.get(TABLE_JOB_REANNOTATION).get_entity(partition_key=job, row_key="reannotation")["summaryJson"].endswith("3}")
        assert factory.get(LEGACY_TABLE_JOB_REANNOTATION).get_entity(partition_key=job, row_key="reannotation")["summaryJson"].endswith("1}")
    finally:
        _cleanup(factory, [job])


def test_deleting_a_row_removes_it_from_both_tables_so_it_cannot_come_back(factory):
    from occiplab_api.storage.repositories.reannotation_repository import ReannotationRepository

    job = _job()
    _make_legacy(factory, [_row(job, 1)])
    repo = ReannotationRepository(factory)
    repo.upsert(_row(job, 2))
    repo.delete(job)
    assert repo.get(job) is None


def test_without_an_old_table_a_read_is_one_lookup_and_the_fallback_switches_itself_off(factory):
    from occiplab_api.storage.repositories.reannotation_repository import ReannotationRepository

    repo = ReannotationRepository(factory)
    assert repo.get("mig-nothing-here") is None
    assert repo._legacy_exists is False  # learned from the first miss: later reads do not ask the old table again


def test_dropping_the_old_table_checks_everything_is_in_the_new_one_first(factory):
    from occiplab_api.storage.migrations import drop_legacy_tables
    from occiplab_api.storage.repositories.reannotation_repository import ReannotationRepository
    from occiplab_api.storage.table_client import LEGACY_TABLE_JOB_REANNOTATION, TABLE_JOB_REANNOTATION

    jobs = [_job(), _job()]
    _make_legacy(factory, [_row(j, 5) for j in jobs])
    try:
        assert drop_legacy_tables(factory) == [LEGACY_TABLE_JOB_REANNOTATION]  # it copied the missing rows itself, then dropped
        new = factory.get(TABLE_JOB_REANNOTATION)
        for job in jobs:
            assert new.get_entity(partition_key=job, row_key="reannotation")
        assert ReannotationRepository(factory).get(jobs[0]) is not None
        assert drop_legacy_tables(factory) == []  # nothing left to drop
    finally:
        _cleanup(factory, jobs)
