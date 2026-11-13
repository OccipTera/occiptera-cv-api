"""Log Archiver — durable JetStream consumer that persists log segments.

Plan CENTRALIZED-LOGGING-PLAN.md §3.9. The archiver is the durability
boundary of the whole pipeline: it pulls from a durable consumer on the
``logs`` stream, groups events by ``(tenant_id, job_id, day)``, and writes
compressed JSONL segments to Blob Storage + an index row to the
``LogArchives`` table. A message is **acked only after both writes
succeed** — a failed upload never loses events (they stay in JetStream
until acked; ``max_deliver`` then routes them to the dead-letter subject).

Design notes:
- The JetStream consumer, blob client and table repository are injected so
  the entire archiving logic is unit-testable with fakes (no NATS, no
  Azurite). The real wiring lives in :func:`build_log_archiver`.
- DEBUG events are skipped (live diagnostics only; bounds retention of
  high-frequency data).
- Segment names are deterministic (``logs_{start_ulid}.jsonl.gz``) so a
  redelivered segment re-uploads the same blob (a no-op overwrite) and
  upserts the same table row — idempotent by construction.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

from foundry_api.storage.repositories.log_archive_repository import (
    LogArchiveRepository,
)

logger = logging.getLogger(__name__)

# Terminal events that mark a job's log stream as "done" (a segment may close
# 60 s after the last one of these, even if it is under the size/age limit).
_TERMINAL_EVENTS = frozenset(
    {
        "job.completed",
        "job.failed",
        "job.stopped",
        "tracking.completed",
        "tracking.failed",
        "training.completed",
        "training.failed",
    }
)


# ---------------------------------------------------------------------------
# Injected collaborators (protocols — the real objects satisfy them)
# ---------------------------------------------------------------------------


class JetStreamConsumer(Protocol):
    """A durable JetStream pull consumer (nats-py ``PullSubscription``)."""

    async def fetch(self, *, batch: int, timeout: float) -> list[Any]: ...
    async def close(self) -> None: ...


class BlobStore(Protocol):
    """The slice of ``BlobClient`` the archiver needs (upload + delete)."""

    def upload_bytes(
        self, data: bytes, container: str, key: str, content_type: str | None = None
    ) -> int: ...

    def delete(self, container: str, key: str) -> bool: ...


# ---------------------------------------------------------------------------
# A buffered segment
# ---------------------------------------------------------------------------


@dataclass
class _Segment:
    tenant_id: str
    job_id: str
    day: str  # yyyy-mm-dd (UTC)
    events: list[dict[str, Any]] = field(default_factory=list)
    uncompressed_bytes: int = 0
    first_event_id: str = ""
    last_event_id: str = ""
    start_ts: float = 0.0
    end_ts: float = 0.0
    saw_terminal: bool = False
    # Wall-clock time the terminal event was observed (for the quiet timer).
    # Distinct from ``end_ts`` (the event's own timestamp), which may be in
    # the past and would make the quiet-age check never fire.
    terminal_seen_at: float = 0.0

    @property
    def start_ulid(self) -> str:
        return self.first_event_id

    def add(self, event: dict[str, Any]) -> None:
        line = json.dumps(event, separators=(",", ":"), ensure_ascii=True)
        self.events.append(event)
        self.uncompressed_bytes += len(line.encode("utf-8")) + 1  # + newline
        event_id = str(event.get("event_id", ""))
        if not self.first_event_id:
            self.first_event_id = event_id
        self.last_event_id = event_id
        ts = _parse_ts(event.get("ts"))
        if ts:
            if not self.start_ts:
                self.start_ts = ts
            self.end_ts = max(self.end_ts, ts)
        if event.get("event") in _TERMINAL_EVENTS:
            self.saw_terminal = True
            self.terminal_seen_at = time.time()

    def to_bytes(self) -> bytes:
        """Compressed JSONL (one event per line)."""
        body = "".join(
            json.dumps(e, separators=(",", ":"), ensure_ascii=True) + "\n"
            for e in self.events
        ).encode("utf-8")
        return gzip.compress(body, mtime=0)


def _parse_ts(value: Any) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _utc_day(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


def _blob_key(tenant_id: str, job_id: str, day: str, start_ulid: str) -> str:
    """The blob *key* (within the logs container). The container name is
    passed separately to ``upload_bytes``/``download_bytes`` — it is NOT part
    of the key (the plan's ``job-logs/...`` path is ``container/key``)."""
    dt = datetime.strptime(day, "%Y-%m-%d")
    return (
        f"{tenant_id}/{job_id}/{dt.year:04d}/{dt.month:02d}/{dt.day:02d}/"
        f"logs_{start_ulid}.jsonl.gz"
    )


# ---------------------------------------------------------------------------
# The archiver
# ---------------------------------------------------------------------------


@dataclass
class ArchiverSettings:
    """Tunables for the archiver (all overridable for tests)."""

    batch_size: int = 64
    # Long enough that a lingering pull request comfortably outlasts the
    # default 5 s fetch timeout (a shorter window races it and can drop a
    # just-arrived message to the next cycle).
    batch_wait_s: float = 10.0
    max_uncompressed_bytes: int = 10 * 1024 * 1024  # 10 MB
    max_activity_hours: int = 24
    terminal_quiet_s: float = 60.0
    container: str = "job-logs"


class LogArchiver:
    """Pulls log events from JetStream and archives them to blob + table."""

    def __init__(
        self,
        consumer: JetStreamConsumer,
        blob: BlobStore,
        archives: LogArchiveRepository,
        settings: ArchiverSettings,
    ) -> None:
        self._consumer = consumer
        self._blob = blob
        self._archives = archives
        self._s = settings
        # (tenant_id, job_id, day) -> open segment
        self._open: dict[tuple[str, str, str], _Segment] = {}
        self._task: asyncio.Task | None = None
        self._stopping = False
        # Metrics (surfaced via the metrics endpoint / logs).
        self.archived_events = 0
        self.archived_segments = 0
        self.skipped_debug = 0
        self.failed_segments = 0

    # -- lifecycle ----------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def start(self) -> None:
        if self._task is not None:
            return
        self._stopping = False
        self._task = asyncio.create_task(self._run(), name="log-archiver")

    async def stop(self) -> None:
        self._stopping = True
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        # Flush any open segments so a shutdown does not drop buffered events.
        for key in list(self._open.keys()):
            await self._flush_segment(key)
        try:
            await self._consumer.close()
        except Exception:  # noqa: BLE001 - best effort
            pass

    async def _run(self) -> None:
        while not self._stopping:
            try:
                messages = await self._consumer.fetch(
                    batch=self._s.batch_size, timeout=self._s.batch_wait_s
                )
            except asyncio.CancelledError:
                raise
            except (TimeoutError, asyncio.TimeoutError):
                # A fetch timeout means "no messages in the batch window" —
                # a normal idle state when the log rate is low, NOT an error.
                # (nats-py raises FetchTimeoutError, a TimeoutError subclass.)
                continue
            except Exception as exc:  # noqa: BLE001 - consumer hiccup, keep going
                logger.warning("Log archiver fetch failed (%s); retrying", exc)
                await asyncio.sleep(1.0)
                continue
            for msg in messages:
                await self._handle_message(msg)

    # -- message handling ---------------------------------------------------

    async def _handle_message(self, msg: Any) -> None:
        data = getattr(msg, "data", None)
        if isinstance(data, bytes):
            data = data.decode("utf-8", "replace")
        try:
            event = json.loads(data)
        except (json.JSONDecodeError, TypeError):
            # Malformed — nothing to archive; ack so it does not redeliver.
            await self._ack(msg)
            return
        if not isinstance(event, dict):
            await self._ack(msg)
            return

        level = str(event.get("level", "")).upper()
        if level == "DEBUG":
            self.skipped_debug += 1
            await self._ack(msg)
            return

        job_id = str(event.get("job_id") or "")
        if not job_id:
            # Service-level events (no job) are not archived per-job.
            await self._ack(msg)
            return
        tenant_id = str(event.get("tenant_id") or "unknown")
        ts = _parse_ts(event.get("ts")) or time.time()
        day = _utc_day(ts)

        key = (tenant_id, job_id, day)
        segment = self._open.get(key)
        if segment is None:
            segment = _Segment(tenant_id=tenant_id, job_id=job_id, day=day)
            self._open[key] = segment
        segment.add(event)
        self.archived_events += 1

        if self._should_close(segment):
            await self._flush_segment(key)

    def _should_close(self, segment: _Segment) -> bool:
        if segment.uncompressed_bytes >= self._s.max_uncompressed_bytes:
            return True
        if (
            segment.start_ts
            and segment.end_ts
            and (segment.end_ts - segment.start_ts) >= self._s.max_activity_hours * 3600
        ):
            return True
        if segment.saw_terminal:
            age = time.time() - segment.terminal_seen_at
            if age >= self._s.terminal_quiet_s:
                return True
        return False

    async def _flush_segment(self, key: tuple[str, str, str]) -> None:
        segment = self._open.pop(key, None)
        if segment is None or not segment.events:
            return
        job_id = segment.job_id
        blob_key = _blob_key(
            segment.tenant_id, job_id, segment.day, segment.start_ulid
        )
        try:
            payload = segment.to_bytes()
            await asyncio.to_thread(
                self._blob.upload_bytes,
                payload,
                self._s.container,
                blob_key,
                "application/gzip",
            )
            row = {
                "RowKey": segment.start_ulid,
                "TenantId": segment.tenant_id,
                "JobId": job_id,
                "BlobContainer": self._s.container,
                "BlobName": blob_key,
                "StartTime": segment.start_ts,
                "EndTime": segment.end_ts,
                "FirstEventId": segment.first_event_id,
                "LastEventId": segment.last_event_id,
                "EventCount": len(segment.events),
                "CompressedSize": len(payload),
                "CreatedAt": time.time(),
            }
            await asyncio.to_thread(self._archives.upsert_segment, job_id, row)
            self.archived_segments += 1
        except Exception as exc:  # noqa: BLE001 - do NOT ack; let JetStream redeliver
            self.failed_segments += 1
            logger.error(
                "Log archiver: failed to archive segment %s for job %s (%s). "
                "Events remain in JetStream for redelivery.",
                segment.start_ulid,
                job_id,
                exc,
            )
            # Re-buffer the events so a later successful flush does not lose
            # them (the consumer will also redeliver; re-buffering is a
            # belt-and-suspenders guard for the in-process path).
            self._open.setdefault(key, _Segment(
                tenant_id=segment.tenant_id, job_id=job_id, day=segment.day
            ))
            for ev in segment.events:
                self._open[key].add(ev)

    async def _ack(self, msg: Any) -> None:
        try:
            await msg.ack()
        except Exception:  # noqa: BLE001 - ack is best-effort in tests
            pass


# ---------------------------------------------------------------------------
# Real wiring (NATS JetStream durable consumer)
# ---------------------------------------------------------------------------


def build_log_archiver(
    nats_client: Any,
    blob: Any,
    archives: LogArchiveRepository,
    *,
    stream: str,
    consumer_name: str = "log-archiver",
    settings: ArchiverSettings | None = None,
):
    """Build a :class:`LogArchiver` backed by a real JetStream durable consumer.

    ``nats_client`` is a connected ``nats`` client (with ``.jetstream()``).
    The durable consumer is created (or reused) on the ``logs`` stream with
    the plan's reliability settings: ``ack_wait=60s``, ``max_ack_pending=256``,
    exponential backoff, ``max_deliver=5`` (then dead-letter).
    """
    js = nats_client.jetstream()

    async def _ensure_consumer():
        # Check whether the durable consumer already exists; create it if not.
        # nats-py has no ``get_consumer`` — ``consumer_info`` raises when the
        # consumer is absent. ``add_consumer`` takes a ``ConsumerConfig``
        # object (not kwargs).
        try:
            await js.consumer_info(stream, consumer_name)
        except Exception:  # noqa: BLE001 - not found, create it
            import nats.js.api as js_api  # lazy: only needed when connected

            config = js_api.ConsumerConfig(
                durable_name=consumer_name,
                ack_policy=js_api.AckPolicy.EXPLICIT,
                ack_wait=60,
                max_ack_pending=256,
                max_deliver=5,
                backoff=[1, 5, 30, 120, 600],
                filter_subject="logs.*",
            )
            await js.add_consumer(stream, config)
        # ``pull_subscribe`` requires ``subject`` positionally (the consumer's
        # filter_subject already scopes it to logs.*).
        return await js.pull_subscribe("logs.*", durable=consumer_name, stream=stream)

    # The consumer must be created inside the running loop; do it lazily on
    # first start via a small wrapper so ``build_log_archiver`` stays sync.
    class _LazyConsumer:
        def __init__(self) -> None:
            self._inner: Any = None

        async def _ensure(self) -> Any:
            if self._inner is None:
                self._inner = await _ensure_consumer()
            return self._inner

        async def fetch(self, *, batch: int, timeout: float) -> list[Any]:
            inner = await self._ensure()
            return await inner.fetch(batch=batch, timeout=timeout)

        async def close(self) -> None:
            if self._inner is not None:
                try:
                    # PullSubscription exposes ``unsubscribe`` (no ``close``).
                    await self._inner.unsubscribe()
                except Exception:  # noqa: BLE001
                    pass

    return LogArchiver(
        _LazyConsumer(), blob, archives, settings or ArchiverSettings()
    )


__all__ = ["LogArchiver", "ArchiverSettings", "build_log_archiver"]
