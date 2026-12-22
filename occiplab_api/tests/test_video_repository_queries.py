"""The upload checks read only the rows they need (one job's videos, or the uploads still in progress), not every video."""

import socket
import uuid

import pytest

from occiplab_api.tests.test_storage_migrations import ACCOUNT_URL, AZURITE_HOST, AZURITE_PORT, DEV_KEY


def _reachable() -> bool:
    try:
        with socket.create_connection((AZURITE_HOST, AZURITE_PORT), timeout=1.0):
            return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(not _reachable(), reason="Azurite is not reachable on 127.0.0.1:10002")


@pytest.fixture()
def repo():
    from occiplab_api.config import StorageSettings
    from occiplab_api.storage.repositories.video_repository import VideoRepository
    from occiplab_api.storage.table_client import TableClientFactory

    settings = StorageSettings(
        account_url=ACCOUNT_URL, account_key=DEV_KEY,
        connection_string=f"DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;AccountKey={DEV_KEY};TableEndpoint={ACCOUNT_URL};",
        retry_max_attempts=2, retry_backoff_seconds=0.05,
    )
    factory = TableClientFactory(settings)
    factory.ensure_tables()
    video_repo = VideoRepository(factory)
    created: list[str] = []
    yield video_repo, created
    for name in created:
        video_repo.delete(name)


def _add(video_repo, created, job: str, status: str) -> str:
    name = f"{uuid.uuid4().hex}.mp4"
    video_repo.upsert({"PartitionKey": "videos", "RowKey": name, "jobId": job, "status": status, "sizeBytes": 10})
    created.append(name)
    return name


def test_one_jobs_videos_come_back_and_no_one_elses(repo):
    video_repo, created = repo
    job_a, job_b = f"jq-{uuid.uuid4().hex[:8]}", f"jq-{uuid.uuid4().hex[:8]}"
    mine = {_add(video_repo, created, job_a, "ready"), _add(video_repo, created, job_a, "uploading")}
    _add(video_repo, created, job_b, "ready")
    assert {row["RowKey"] for row in video_repo.list_for_job(job_a)} == mine
    assert video_repo.list_for_job("jq-no-such-job") == []


def test_a_job_id_with_a_quote_cannot_widen_the_query(repo):
    video_repo, created = repo
    job = f"jq-{uuid.uuid4().hex[:8]}"
    _add(video_repo, created, job, "ready")
    assert video_repo.list_for_job("x' or PartitionKey eq 'videos") == []  # treated as one odd id, not as filter text


def test_only_uploads_still_in_progress_are_listed(repo):
    video_repo, created = repo
    job = f"jq-{uuid.uuid4().hex[:8]}"
    sending = _add(video_repo, created, job, "uploading")
    _add(video_repo, created, job, "ready")
    _add(video_repo, created, job, "rejected")
    names = {row["RowKey"] for row in video_repo.list_in_progress()}
    assert sending in names
    assert all(row["status"] == "uploading" for row in video_repo.list_in_progress())


def test_a_size_over_two_gib_is_stored_and_read_back_as_an_int(repo):
    video_repo, created = repo
    job = f"jq-{uuid.uuid4().hex[:8]}"
    name = _add(video_repo, created, job, "uploading")
    video_repo.upsert({"PartitionKey": "videos", "RowKey": name, "sizeBytes": 3_187_318_281})
    rows = [video_repo.get(name), video_repo.list_for_job(job)[0]]
    rows += [r for r in video_repo.list_in_progress() if r["RowKey"] == name]
    rows += [r for r in video_repo.list() if r["RowKey"] == name]
    assert [r["sizeBytes"] for r in rows] == [3_187_318_281] * 4
