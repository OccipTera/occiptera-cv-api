"""The dataset half of the migration: every old version ends up in a dataset named after the video."""

from __future__ import annotations

import asyncio

from foundry_api.migrate_core_flow import migrate_all, migrate_job
from foundry_api.storage import entities
from foundry_api.tests.test_migrate_core_flow import _old_job


def _old_version(container, job_id, version_id, number, name):
    """A version row as the old code left it: no ``datasetId`` column value."""
    container.version_repo.upsert(
        entities.version_to_entity(
            job_id,
            {"versionId": version_id, "number": number, "name": name, "state": "ready", "createdAt": "2026-11-05T00:00:00+00:00"},
        )
    )


def _datasets(container):
    return [entities.dataset_from_entity(r) for r in container.dataset_repo.list_all()]


def _version_rows(container, job_id):
    return {r["RowKey"]: entities.version_from_entity(r) for r in container.version_repo.list(job_id)}


def test_two_old_versions_get_one_dataset_named_after_the_video_and_keep_their_numbers(fake_container):
    job = "j1"
    _old_job(fake_container, job, with_dataset=False)
    _old_version(fake_container, job, "dsv_old1", 1, "v1")
    _old_version(fake_container, job, "dsv_old2", 2, "v2")

    report = asyncio.run(migrate_job(fake_container, job, dry_run=False))

    datasets = _datasets(fake_container)
    assert len(datasets) == 1
    dataset = datasets[0]
    assert dataset["name"] == "clip"
    assert dataset["ownerUserId"] == 1
    assert dataset["sourceJobIds"] == [job]
    rows = _version_rows(fake_container, job)
    assert rows["dsv_old1"]["datasetId"] == dataset["datasetId"]
    assert rows["dsv_old2"]["datasetId"] == dataset["datasetId"]
    assert rows["dsv_old1"]["number"] == 1 and rows["dsv_old2"]["number"] == 2
    assert report["dataset"] == "clip with 2 version(s)"


def test_a_job_with_no_versions_and_no_review_gets_no_dataset(fake_container):
    job = "j2"
    _old_job(fake_container, job, with_dataset=False)

    report = asyncio.run(migrate_job(fake_container, job, dry_run=False))

    assert report["dataset"] is None
    assert _datasets(fake_container) == []


def test_a_dry_run_reports_the_dataset_it_would_make_and_changes_nothing(fake_container):
    job = "j3"
    _old_job(fake_container, job, with_dataset=False)
    _old_version(fake_container, job, "dsv_old1", 1, "v1")
    _old_version(fake_container, job, "dsv_old2", 2, "v2")

    report = asyncio.run(migrate_job(fake_container, job, dry_run=True))

    assert report["dataset"] == "clip with 2 version(s) (new)"
    assert fake_container.dataset_repo.list_all() == []
    rows = _version_rows(fake_container, job)
    assert rows["dsv_old1"]["datasetId"] == "" and rows["dsv_old2"]["datasetId"] == ""


def test_running_the_migration_twice_makes_the_dataset_once(fake_container):
    job = "j4"
    _old_job(fake_container, job, with_dataset=False)
    _old_version(fake_container, job, "dsv_old1", 1, "v1")
    _old_version(fake_container, job, "dsv_old2", 2, "v2")

    asyncio.run(migrate_job(fake_container, job, dry_run=False))
    again = asyncio.run(migrate_job(fake_container, job, dry_run=False))

    assert again["dataset"] is None
    assert len(_datasets(fake_container)) == 1


def test_migrating_one_job_leaves_the_other_jobs_versions_unlinked(fake_container):
    _old_job(fake_container, "ja", with_dataset=False)
    _old_job(fake_container, "jb", with_dataset=False)
    _old_version(fake_container, "ja", "dsv_old1", 1, "v1")
    _old_version(fake_container, "jb", "dsv_old1", 1, "v1")

    reports = asyncio.run(migrate_all(fake_container, dry_run=False, only="ja"))

    assert [r["jobId"] for r in reports] == ["ja"]
    assert reports[0]["dataset"] == "clip with 1 version(s)"
    assert _version_rows(fake_container, "ja")["dsv_old1"]["datasetId"] != ""
    assert _version_rows(fake_container, "jb")["dsv_old1"]["datasetId"] == ""
    assert [d["sourceJobIds"] for d in _datasets(fake_container)] == [["ja"]]


def test_a_reviewed_job_imports_a_version_that_belongs_to_its_dataset(fake_container):
    job = "jr"
    _old_job(fake_container, job, reviewed=True)

    report = asyncio.run(migrate_job(fake_container, job, dry_run=False))

    assert report["importedVersion"] is not None
    rows = _version_rows(fake_container, job)
    assert len(rows) == 1
    version = next(iter(rows.values()))
    assert version["datasetId"] != ""
    dataset = next(d for d in _datasets(fake_container) if d["datasetId"] == version["datasetId"])
    assert dataset["name"] == "clip"
