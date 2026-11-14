"""Historical log retrieval (plan CENTRALIZED-LOGGING-PLAN.md §3.10).

Reads archived log segments from Blob Storage (via the ``LogArchives`` index)
and returns them as a ULID-cursor-paginated stream. The cursor is an
``event_id`` (ULID) — strictly greater-than — so the historical/live handoff
is gap-free and duplicate-free: the client loads history up to cursor C, the
gateway's JetStream replay delivers ``event_id > C``, and live events
continue from there.

All I/O (table reads, blob downloads) runs in worker threads via
``asyncio.to_thread`` so the event loop is never blocked.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
from typing import Any

from foundry_api.blob.client import BlobStorageError
from foundry_api.storage.repositories.log_archive_repository import (
    LogArchiveRepository,
)

logger = logging.getLogger(__name__)


class LogRetrievalService:
    def __init__(
        self,
        archives: LogArchiveRepository,
        blob: Any,
        *,
        container: str = "job-logs",
    ) -> None:
        self._archives = archives
        self._blob = blob
        self._container = container

    # -- archive index ------------------------------------------------------

    async def list_archives(self, job_id: str) -> list[dict[str, Any]]:
        """The archive index for a job (oldest first) — for UI paging."""
        rows = await asyncio.to_thread(self._archives.list_segments, job_id)
        return [
            {
                "startEventId": str(r.get("RowKey", "")),
                "firstEventId": r.get("FirstEventId"),
                "lastEventId": r.get("LastEventId"),
                "startTime": r.get("StartTime"),
                "endTime": r.get("EndTime"),
                "eventCount": r.get("EventCount"),
                "compressedSize": r.get("CompressedSize"),
                "blobName": r.get("BlobName"),
            }
            for r in rows
        ]

    # -- event stream -------------------------------------------------------

    async def fetch_events(
        self,
        job_id: str,
        *,
        cursor: str | None = None,
        limit: int = 200,
        level: str | None = None,
        service: str | None = None,
    ) -> dict[str, Any]:
        """Return up to ``limit`` events with ``event_id > cursor``.

        Returns ``{"events": [...], "nextCursor": <event_id|None>}``.
        ``nextCursor`` is the last event's id (pass it back to continue) or
        ``None`` when the archive is exhausted.
        """
        rows = await asyncio.to_thread(self._archives.list_segments, job_id)
        level_filter = level.strip().upper() if level else None
        service_filter = service.strip() if service else None

        events: list[dict[str, Any]] = []
        for row in rows:
            # Segments are chronological; a segment whose LastEventId is at or
            # before the cursor cannot contain a matching event — skip it.
            if cursor and str(row.get("LastEventId", "")) <= cursor:
                continue
            blob_name = row.get("BlobName")
            if not blob_name:
                continue
            segment_events = await asyncio.to_thread(
                self._download_segment, blob_name
            )
            for ev in segment_events:
                event_id = str(ev.get("event_id", ""))
                if cursor and event_id <= cursor:
                    continue
                if level_filter and str(ev.get("level", "")).upper() != level_filter:
                    continue
                if service_filter and ev.get("service") != service_filter:
                    continue
                events.append(ev)
                if len(events) >= limit:
                    break
            if len(events) >= limit:
                break

        next_cursor = str(events[-1].get("event_id")) if events else None
        return {"events": events, "nextCursor": next_cursor}

    def _download_segment(self, blob_name: str) -> list[dict[str, Any]]:
        """Download + gunzip one segment into a list of event dicts.

        A missing blob (404) yields an empty list (the index row may outlive
        its blob during a partial delete); a store outage raises
        ``BlobStorageError`` (the route maps it to 503).
        """
        try:
            data = self._blob.download_bytes(self._container, blob_name)
        except FileNotFoundError:
            return []
        body = gzip.decompress(data)
        events: list[dict[str, Any]] = []
        for line in body.decode("utf-8", "replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return events


__all__ = ["LogRetrievalService"]
