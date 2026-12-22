"""A finished job's events are copied to Blob Storage and served from there."""

import asyncio
import gzip
import json

import pytest
from fastapi.testclient import TestClient

from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from occiplab_api.realtime.archive import LogArchive, archive_blob_key
from occiplab_api.realtime.hub import RealtimeHub
from occiplab_api.realtime.publisher import EventPublisher, job_events_key
from occiplab_api.realtime.streams import InMemoryStreams
from occiplab_api.storage import entities

JOB = "1001"


@pytest.fixture()
def env(fake_container):
    from occiplab_api.auth.service import USER_ID_BASE
    from occiplab_api.main import app
    from occiplab_api.tests.fakes.tables import FakeLogArchiveRepository

    c = fake_container
    c.log_archive_repo = FakeLogArchiveRepository()
    backend = InMemoryStreams()
    c.events = EventPublisher(backend)
    c.realtime_hub = RealtimeHub(backend)
    c.blob_client.ensure_containers([c.settings.blob.logs_container])
    archive = LogArchive(backend, c.log_archive_repo, c.blob_client, c.settings.blob.logs_container, c.events.key_prefix)
    c.services["log_archive"] = archive
    job = TrackingJob(
        job_id=JOB, video_file="v.mp4", output_dir="x", objects=[], status=TrackingJobStatus.TRACKING,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00", user_id=USER_ID_BASE,
    )
    c.job_repo.upsert(entities.job_to_entity(job))
    with TestClient(app) as client:
        yield client, c, backend, archive


def publish(c, message):
    from occiplab_api.auth.service import USER_ID_BASE

    return asyncio.run(c.events.publish(
        USER_ID_BASE, {"jobId": JOB, "type": "log", "level": "info", "scope": "tracking", "event": "x", "message": message}
    ))


def test_archiving_writes_one_gzip_file_and_an_index_row(env):
    from occiplab_api.auth.service import USER_ID_BASE

    _, c, _, archive = env
    for i in range(5):
        publish(c, f"m{i}")
    assert asyncio.run(archive.archive_job(USER_ID_BASE, JOB)) == 5
    data = c.blob_client.download_bytes(c.settings.blob.logs_container, archive_blob_key(USER_ID_BASE, JOB))
    lines = [json.loads(x) for x in gzip.decompress(data).decode().splitlines()]
    assert [e["message"] for e in lines] == [f"m{i}" for i in range(5)]
    row = c.log_archive_repo.get_segment(JOB, "v2-events")
    assert row["Count"] == 5 and row["BlobName"].endswith("events.v2.jsonl.gz")
    # Archiving again replaces the file (idempotent) and an empty stream writes nothing.
    assert asyncio.run(archive.archive_job(USER_ID_BASE, JOB)) == 5
    assert asyncio.run(archive.archive_job(USER_ID_BASE, "nope")) == 0


def test_a_terminal_status_schedules_the_archive(env):
    from occiplab_api.auth.service import USER_ID_BASE

    _, c, _, archive = env
    scheduled = []
    c.events.on_terminal = lambda user, job: scheduled.append((user, job))
    publish(c, "working")
    asyncio.run(c.events.publish(USER_ID_BASE, {
        "jobId": JOB, "type": "status", "scope": "tracking", "event": "done", "data": {"status": "COMPLETED"},
    }))
    assert scheduled == [(USER_ID_BASE, JOB)]


def test_history_falls_back_to_the_archive_once_redis_has_expired_it(env):
    from occiplab_api.auth.service import USER_ID_BASE

    client, c, backend, archive = env
    for i in range(6):
        publish(c, f"m{i}")
    asyncio.run(archive.archive_job(USER_ID_BASE, JOB))
    live = client.get(f"/api/v1/jobs/{JOB}/logs", params={"limit": 3}).json()
    assert live["source"] == "live"

    backend._streams.pop(job_events_key(c.events.key_prefix, JOB), None)  # Redis expired it
    page = client.get(f"/api/v1/jobs/{JOB}/logs", params={"limit": 3}).json()
    assert page["source"] == "archive"
    assert [e["message"] for e in page["items"]] == ["m3", "m4", "m5"] and page["hasOlder"] is True
    older = client.get(f"/api/v1/jobs/{JOB}/logs", params={"limit": 3, "before": page["prevCursor"]}).json()
    assert [e["message"] for e in older["items"]] == ["m0", "m1", "m2"] and older["hasOlder"] is False
    newer = client.get(f"/api/v1/jobs/{JOB}/logs", params={"after": older["items"][-1]["id"]}).json()
    assert [e["message"] for e in newer["items"]] == ["m3", "m4", "m5"]


def test_the_archive_is_only_readable_by_the_job_owner(env):
    from occiplab_api.auth.service import USER_ID_BASE

    client, c, backend, archive = env
    other = TrackingJob(
        job_id="9999", video_file="v.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00", user_id=USER_ID_BASE + 9,
    )
    c.job_repo.upsert(entities.job_to_entity(other))
    assert client.get("/api/v1/jobs/9999/logs").status_code == 404


def test_a_finished_training_run_also_schedules_the_archive(env):
    from occiplab_api.auth.service import USER_ID_BASE

    _, c, _, _ = env
    scheduled = []
    c.events.on_terminal = lambda user, job: scheduled.append(job)
    asyncio.run(c.events.publish(USER_ID_BASE, {
        "jobId": JOB, "type": "log", "scope": "training", "event": "training.completed",
        "data": {"stage": "training", "trainingStatus": "COMPLETED", "runId": "r1"},
    }))
    assert scheduled == [JOB]


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _stream_mechanics_only(monkeypatch):
    """These tests are about ids, cursors, resume and bounds, so their free-text lines pass the user-view gate untouched
    (the gate has its own tests in test_user_events.py)."""
    for module in ("occiplab_api.realtime.publisher", "occiplab_api.realtime.hub", "occiplab_api.api.v1.realtime"):
        monkeypatch.setattr(f"{module}.for_user", lambda event: dict(event))
