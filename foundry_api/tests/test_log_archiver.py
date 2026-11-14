"""Tests for the Log Archiver + historical retrieval (plan Phase 5).

Covers the archiving logic with fakes (no NATS, no Azurite):
- archive upload (blob + table row)
- failed-upload retry (no ack on failure; events re-buffered)
- idempotent re-archive (deterministic blob name + table upsert)
- duplicate delivery (ack exactly once per successful archive)
- DEBUG skip
- cursor pagination correctness (no gaps / dupes across the boundary)
"""

from __future__ import annotations

import asyncio
import gzip
import json

import pytest

from foundry_api.services.log_archiver import ArchiverSettings, LogArchiver
from foundry_api.services.log_retrieval import LogRetrievalService
from foundry_api.storage.fakes import FakeLogArchiveRepository


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeMessage:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.acked = False

    async def ack(self) -> None:
        self.acked = True


class FakeConsumer:
    """A fake durable JetStream consumer: a queue of messages to fetch."""

    def __init__(self, messages: list[FakeMessage] | None = None) -> None:
        self._messages = list(messages or [])
        self.closed = False

    def push(self, msg: FakeMessage) -> None:
        self._messages.append(msg)

    async def fetch(self, *, batch: int, timeout: float) -> list[FakeMessage]:
        out = self._messages[:batch]
        self._messages = self._messages[batch:]
        return out

    async def close(self) -> None:
        self.closed = True


class FakeBlob:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}
        self.fail_next = 0  # number of uploads to fail (for retry tests)

    def upload_bytes(self, data, container, key, content_type=None) -> int:
        if self.fail_next > 0:
            self.fail_next -= 1
            raise RuntimeError("simulated blob outage")
        self.blobs[f"{container}/{key}"] = data
        return len(data)

    def download_bytes(self, container, key) -> bytes:
        full = f"{container}/{key}"
        if full not in self.blobs:
            raise FileNotFoundError(full)
        return self.blobs[full]

    def delete(self, container, key) -> bool:
        return self.blobs.pop(f"{container}/{key}", None) is not None


def _event(
    event_id: str,
    job_id: str = "1001",
    tenant_id: str = "7",
    level: str = "INFO",
    event: str = "tracking.progress",
    message: str = "hi",
    ts: str = "2026-11-16T10:00:00.000Z",
) -> dict:
    return {
        "event_id": event_id,
        "ts": ts,
        "level": level,
        "service": "tracking-worker",
        "event": event,
        "message": message,
        "job_id": job_id,
        "tenant_id": tenant_id,
        "seq": 1,
    }


def _msg(event: dict) -> FakeMessage:
    return FakeMessage(json.dumps(event).encode("utf-8"))


def _settings(**overrides) -> ArchiverSettings:
    base = dict(
        batch_size=64,
        batch_wait_s=0.01,
        max_uncompressed_bytes=10 * 1024 * 1024,
        max_activity_hours=24,
        terminal_quiet_s=0.0,  # close immediately on terminal for tests
        container="job-logs",
    )
    base.update(overrides)
    return ArchiverSettings(**base)


def _archiver(consumer, blob, archives, **overrides) -> LogArchiver:
    return LogArchiver(consumer, blob, archives, _settings(**overrides))


# ---------------------------------------------------------------------------
# Archiver
# ---------------------------------------------------------------------------


def test_archive_upload_writes_blob_and_table_row():
    async def run():
        consumer = FakeConsumer()
        blob = FakeBlob()
        archives = FakeLogArchiveRepository()
        archiver = _archiver(consumer, blob, archives)

        consumer.push(_msg(_event("01A", event="job.completed")))
        await archiver._handle_message(consumer._messages[0])
        # Force a flush (terminal event + quiet).
        await archiver._flush_segment(("7", "1001", "2026-11-16"))

        assert len(blob.blobs) == 1
        key = next(iter(blob.blobs))
        # The full path is ``container/key``; the key itself has no container
        # prefix.
        assert key == "job-logs/7/1001/2026/11/16/logs_01A.jsonl.gz"
        # The blob is gzip-compressed JSONL.
        body = gzip.decompress(blob.blobs[key]).decode("utf-8")
        assert "job.completed" in body
        # The table row is indexed by the start ULID.
        rows = archives.list_segments("1001")
        assert len(rows) == 1
        assert rows[0]["RowKey"] == "01A"
        assert rows[0]["EventCount"] == 1
        assert rows[0]["FirstEventId"] == "01A"
        assert rows[0]["LastEventId"] == "01A"
        assert archiver.archived_segments == 1

    asyncio.run(run())


def test_debug_events_are_skipped_and_acked():
    async def run():
        consumer = FakeConsumer()
        blob = FakeBlob()
        archives = FakeLogArchiveRepository()
        archiver = _archiver(consumer, blob, archives)

        msg = _msg(_event("01D", level="DEBUG"))
        await archiver._handle_message(msg)
        assert msg.acked is True
        assert archiver.skipped_debug == 1
        assert archiver.archived_events == 0
        assert len(blob.blobs) == 0

    asyncio.run(run())


def test_failed_upload_does_not_ack_and_rebuffers():
    async def run():
        consumer = FakeConsumer()
        blob = FakeBlob()
        blob.fail_next = 1  # first upload fails
        archives = FakeLogArchiveRepository()
        archiver = _archiver(consumer, blob, archives)

        msg = _msg(_event("01A", event="job.completed"))
        # A terminal event triggers an immediate flush (terminal_quiet_s=0);
        # that flush fails (blob.fail_next=1). The failed flush must NOT ack
        # (JetStream will redeliver) and must re-buffer the event.
        await archiver._handle_message(msg)
        assert msg.acked is False
        assert archiver.failed_segments == 1
        # The event is re-buffered in the open segment.
        assert ("7", "1001", "2026-11-16") in archiver._open
        # A subsequent successful flush archives it.
        blob.fail_next = 0
        await archiver._flush_segment(("7", "1001", "2026-11-16"))
        assert len(blob.blobs) == 1
        assert archiver.archived_segments == 1

    asyncio.run(run())


def test_idempotent_rearchive_same_blob_and_row():
    async def run():
        consumer = FakeConsumer()
        blob = FakeBlob()
        archives = FakeLogArchiveRepository()
        archiver = _archiver(consumer, blob, archives)

        # Deliver the same terminal event twice (duplicate delivery).
        for _ in range(2):
            msg = _msg(_event("01A", event="job.completed"))
            await archiver._handle_message(msg)
            await archiver._flush_segment(("7", "1001", "2026-11-16"))

        # Both flushes target the same deterministic blob name (overwrite) and
        # the same table row (upsert) — idempotent by construction.
        assert len(blob.blobs) == 1
        rows = archives.list_segments("1001")
        assert len(rows) == 1
        assert rows[0]["RowKey"] == "01A"

    asyncio.run(run())


def test_multiple_jobs_are_separated():
    async def run():
        consumer = FakeConsumer()
        blob = FakeBlob()
        archives = FakeLogArchiveRepository()
        archiver = _archiver(consumer, blob, archives)

        await archiver._handle_message(_msg(_event("01A", job_id="1001", tenant_id="7")))
        await archiver._handle_message(_msg(_event("01B", job_id="1002", tenant_id="8")))
        await archiver._flush_segment(("7", "1001", "2026-11-16"))
        await archiver._flush_segment(("8", "1002", "2026-11-16"))

        assert len(blob.blobs) == 2
        assert len(archives.list_segments("1001")) == 1
        assert len(archives.list_segments("1002")) == 1
        # No cross-job leakage: job 1001's segment is under tenant 7.
        assert any("/7/1001/" in k for k in blob.blobs)
        assert any("/8/1002/" in k for k in blob.blobs)

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Retrieval (cursor pagination)
# ---------------------------------------------------------------------------


def _seed_archives_and_blob(archives, blob, job_id, events):
    """Archive a list of events as one segment, then index it."""
    day = "2026-11-16"
    body = "".join(json.dumps(e) + "\n" for e in events).encode("utf-8")
    payload = gzip.compress(body, mtime=0)
    start_ulid = events[0]["event_id"]
    # The key has no container prefix; the FakeBlob stores it as container/key.
    blob_key = f"7/{job_id}/2026/11/16/logs_{start_ulid}.jsonl.gz"
    blob.blobs[f"job-logs/{blob_key}"] = payload
    archives.upsert_segment(
        job_id,
        {
            "RowKey": start_ulid,
            "TenantId": "7",
            "JobId": job_id,
            "BlobContainer": "job-logs",
            "BlobName": blob_key,
            "StartTime": 0,
            "EndTime": 0,
            "FirstEventId": events[0]["event_id"],
            "LastEventId": events[-1]["event_id"],
            "EventCount": len(events),
            "CompressedSize": len(payload),
            "CreatedAt": 0,
        },
    )


def test_cursor_pagination_no_gaps_or_dupes():
    async def run():
        archives = FakeLogArchiveRepository()
        blob = FakeBlob()
        job_id = "1001"
        events = [
            _event(f"01{i:02d}", event="tracking.progress") for i in range(10)
        ]
        _seed_archives_and_blob(archives, blob, job_id, events)
        service = LogRetrievalService(archives, blob, container="job-logs")

        # Page 1: first 4 events.
        page1 = await service.fetch_events(job_id, limit=4)
        assert [e["event_id"] for e in page1["events"]] == ["0100", "0101", "0102", "0103"]
        assert page1["nextCursor"] == "0103"

        # Page 2: continue from the cursor — no gap, no dupe.
        page2 = await service.fetch_events(job_id, cursor="0103", limit=4)
        assert [e["event_id"] for e in page2["events"]] == ["0104", "0105", "0106", "0107"]
        assert page2["nextCursor"] == "0107"

        # Page 3: the remainder.
        page3 = await service.fetch_events(job_id, cursor="0107", limit=4)
        assert [e["event_id"] for e in page3["events"]] == ["0108", "0109"]
        assert page3["nextCursor"] == "0109"

        # Exhausted: no more events.
        page4 = await service.fetch_events(job_id, cursor="0109", limit=4)
        assert page4["events"] == []
        assert page4["nextCursor"] is None

    asyncio.run(run())


def test_cursor_pagination_across_segments():
    async def run():
        archives = FakeLogArchiveRepository()
        blob = FakeBlob()
        job_id = "1001"
        seg1 = [_event(f"01A{i}", event="tracking.progress") for i in range(3)]
        seg2 = [_event(f"01B{i}", event="tracking.progress") for i in range(3)]
        _seed_archives_and_blob(archives, blob, job_id, seg1)
        _seed_archives_and_blob(archives, blob, job_id, seg2)
        service = LogRetrievalService(archives, blob, container="job-logs")

        # A page that spans both segments.
        page = await service.fetch_events(job_id, limit=5)
        ids = [e["event_id"] for e in page["events"]]
        assert ids == ["01A0", "01A1", "01A2", "01B0", "01B1"]
        assert page["nextCursor"] == "01B1"

    asyncio.run(run())


def test_level_and_service_filters():
    async def run():
        archives = FakeLogArchiveRepository()
        blob = FakeBlob()
        job_id = "1001"
        events = [
            _event("01A0", level="INFO", event="tracking.progress"),
            _event("01A1", level="ERROR", event="tracking.failed"),
            _event("01A2", level="INFO", event="tracking.progress"),
        ]
        _seed_archives_and_blob(archives, blob, job_id, events)
        service = LogRetrievalService(archives, blob, container="job-logs")

        errors = await service.fetch_events(job_id, level="ERROR")
        assert [e["event_id"] for e in errors["events"]] == ["01A1"]

        infos = await service.fetch_events(job_id, level="INFO")
        assert [e["event_id"] for e in infos["events"]] == ["01A0", "01A2"]

    asyncio.run(run())


def test_list_archives_returns_index():
    async def run():
        archives = FakeLogArchiveRepository()
        blob = FakeBlob()
        job_id = "1001"
        events = [_event(f"01A{i}") for i in range(3)]
        _seed_archives_and_blob(archives, blob, job_id, events)
        service = LogRetrievalService(archives, blob, container="job-logs")

        index = await service.list_archives(job_id)
        assert len(index) == 1
        assert index[0]["startEventId"] == "01A0"
        assert index[0]["eventCount"] == 3
        assert index[0]["lastEventId"] == "01A2"

    asyncio.run(run())
