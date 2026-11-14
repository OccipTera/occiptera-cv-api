"""Long-term copy of a job's event stream (plan 04 §4.6).

Redis holds a job's events while the job runs and for a retention window
afterwards. When a job reaches a terminal state the whole stream is written to
Blob Storage as one gzip JSONL file, so history stays available after Redis has
expired it. The blob name is fixed per job, so writing it again (for example
after a second terminal event) simply replaces it.

* blob:  ``{logs container}/{userId}/{jobId}/events.v2.jsonl.gz``
* index: one ``LogArchives`` row per job (``RowKey = "v2-events"``)

Every line is one event with its stream id under ``id``; lines are in id order,
so a cursor is exact.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
from datetime import datetime, timezone
from typing import Any

from foundry_api.realtime.publisher import job_events_key
from foundry_api.realtime.streams import StreamBackend, id_key

logger = logging.getLogger(__name__)

ARCHIVE_ROW_KEY = "v2-events"
ARCHIVE_NAME = "events.v2.jsonl.gz"
PAGE = 1000


def archive_blob_key(user_id: int | str, job_id: str) -> str:
    return f"{user_id}/{job_id}/{ARCHIVE_NAME}"


class LogArchive:
    def __init__(self, backend: StreamBackend, repo, blob, container: str, key_prefix: str) -> None:
        self._backend, self._repo, self._blob = backend, repo, blob
        self._container, self._prefix = container, key_prefix
        self._running: dict[str, asyncio.Task] = {}

    # -- writing -------------------------------------------------------------------

    def schedule(self, user_id: int | str | None, job_id: str) -> None:
        """Archive in the background; a request already in flight absorbs repeats."""
        if user_id is None or job_id in self._running:
            return
        from foundry_api.background import spawn

        task = spawn(self._guarded(user_id, job_id), name=f"log-archive-{job_id}")
        self._running[job_id] = task
        task.add_done_callback(lambda _t: self._running.pop(job_id, None))

    async def _guarded(self, user_id, job_id: str) -> None:
        try:
            await self.archive_job(user_id, job_id)
        except Exception:  # noqa: BLE001 - archiving must never disturb a job
            logger.warning("Archiving the events of job %s failed", job_id, exc_info=True)

    async def archive_job(self, user_id: int | str, job_id: str) -> int:
        """Write the job's whole stream to Blob Storage. Returns the event count."""
        key = job_events_key(self._prefix, job_id)
        lines: list[str] = []
        first_id = last_id = ""
        after = "0-0"
        while True:
            rows = await self._backend.range_after(key, after, PAGE)
            if not rows:
                break
            for stream_id, fields in rows:
                try:
                    event = json.loads(fields.get("d", "{}"))
                except json.JSONDecodeError:
                    continue
                event["id"] = stream_id
                lines.append(json.dumps(event, separators=(",", ":")))
                first_id = first_id or stream_id
                last_id = stream_id
            after = rows[-1][0]
            if len(rows) < PAGE:
                break
        if not lines:
            return 0
        payload = gzip.compress(("\n".join(lines) + "\n").encode("utf-8"))
        blob_key = archive_blob_key(user_id, job_id)
        await asyncio.to_thread(
            self._blob.upload_bytes, payload, self._container, blob_key, "application/gzip"
        )
        await asyncio.to_thread(self._repo.upsert_segment, job_id, {
            "RowKey": ARCHIVE_ROW_KEY, "BlobName": blob_key, "FirstId": first_id, "LastId": last_id,
            "Count": len(lines), "Bytes": len(payload),
            "ArchivedAt": datetime.now(timezone.utc).isoformat(),
        })
        return len(lines)

    # -- reading -------------------------------------------------------------------

    async def read(
        self, user_id: int | str, job_id: str, *, after: str | None = None,
        before: str | None = None, limit: int = 200,
    ) -> list[tuple[str, dict[str, Any]]]:
        """Up to ``limit`` events, oldest first: those after ``after``, those
        before ``before``, or the latest ones when neither is given."""
        try:
            data = await asyncio.to_thread(self._blob.download_bytes, self._container, archive_blob_key(user_id, job_id))
        except FileNotFoundError:
            return []
        events: list[tuple[str, dict[str, Any]]] = []
        for line in gzip.decompress(data).decode("utf-8", "replace").splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            events.append((str(event.get("id", "")), event))
        if after:
            window = [e for e in events if id_key(e[0]) > id_key(after)][:limit]
        elif before:
            window = [e for e in events if id_key(e[0]) < id_key(before)][-limit:]
        else:
            window = events[-limit:]
        return window

    async def first_id(self, user_id: int | str, job_id: str) -> str | None:
        row = await asyncio.to_thread(self._repo.get_segment, job_id, ARCHIVE_ROW_KEY)
        return str(row["FirstId"]) if row and row.get("FirstId") else None
