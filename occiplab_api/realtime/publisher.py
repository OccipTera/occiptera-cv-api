"""Event publisher.

Every producer (the API itself, and workers via the ingest endpoint) writes
through this one class: it appends to the job's stream, refreshes the latest
progress snapshot, and tells the owner's card stream about status/stage changes
and meaningful progress moves. Producers never assign ids; Redis does.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC
from typing import Any

from occiplab_api.realtime.streams import StreamBackend
from occiplab_api.realtime.user_events import for_user

logger = logging.getLogger(__name__)

LEVELS = ("debug", "info", "warning", "error")
TYPES = ("log", "progress", "status")
SCOPES = ("job", "tracking", "reanchor", "quality", "training", "upload")
TERMINAL_STATUSES = frozenset({"COMPLETED", "FAILED", "CANCELLED"})

MAX_MESSAGE_CHARS = 2000
MAX_DATA_KEYS = 24
# A card update is sent when the percent moved at least this much.
CARD_PERCENT_STEP = 1.0


def job_events_key(prefix: str, job_id: str) -> str:
    return f"{prefix}job:{job_id}:events"


def job_progress_key(prefix: str, job_id: str) -> str:
    return f"{prefix}job:{job_id}:progress"


def user_updates_key(prefix: str, user_id: int | str) -> str:
    return f"{prefix}user:{user_id}:job-updates"


def clean_event(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalise and bound an event from any producer (workers are untrusted
    input: sizes and shapes are enforced here, not assumed)."""
    level = str(raw.get("level", "info")).lower()
    level = "warning" if level == "warn" else level
    event_type = str(raw.get("type", "log"))
    scope = str(raw.get("scope", "job"))
    raw_data = raw.get("data")
    data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else {}
    safe_data: dict[str, Any] = {}
    for key, value in list(data.items())[:MAX_DATA_KEYS]:
        if isinstance(value, (str, int, float, bool)) or value is None:
            safe_data[str(key)[:60]] = value[:500] if isinstance(value, str) else value
    return {
        "ts": str(raw.get("ts") or ""),
        "jobId": str(raw.get("jobId", "")),
        "attemptId": str(raw.get("attemptId", ""))[:64],
        "scope": scope if scope in SCOPES else "job",
        "type": event_type if event_type in TYPES else "log",
        "level": level if level in LEVELS else "info",
        "event": str(raw.get("event", ""))[:80],
        "message": str(raw.get("message", ""))[:MAX_MESSAGE_CHARS],
        "data": safe_data,
    }


class EventPublisher:
    def __init__(
        self,
        backend: StreamBackend,
        *,
        key_prefix: str = "cvf:",
        stream_maxlen: int = 20000,
        user_stream_maxlen: int = 1000,
        retention_seconds: int = 72 * 3600,
    ) -> None:
        self._backend = backend
        self._prefix = key_prefix
        self._maxlen = stream_maxlen
        self._user_maxlen = user_stream_maxlen
        self._retention = retention_seconds
        self._last_card_percent: dict[str, float] = {}
        self._last_card_stage: dict[str, str] = {}
        self._last_card_placement: dict[str, str] = {}
        # The highest percent shown per job, with the attempt it belongs to: whatever the producer (a worker's
        # own mapper or the API), the percent of one attempt never goes back.
        self._high_percent: dict[str, tuple[str, float]] = {}
        # Called with (user_id, job_id) when a job reaches a terminal status; the
        # archive uses it to copy the stream to Blob Storage.
        self.on_terminal = None

    @property
    def backend(self) -> StreamBackend:
        return self._backend

    @property
    def key_prefix(self) -> str:
        return self._prefix

    async def publish(self, user_id: int | str | None, event: dict[str, Any]) -> str | None:
        """Append one event. Returns its stream id, or ``None`` if Redis is down.

        Redis being unavailable must never fail a job: live updates pause and
        the job continues.
        """
        raw = clean_event(event)
        if not raw["jobId"]:
            return None
        # The one gate between any producer and what a user can see (see ``user_events``).
        cleaned = for_user(raw)
        if cleaned is None:
            return None
        if not self._keep_percent_rising(cleaned):
            return None
        if not cleaned["ts"]:
            cleaned["ts"] = _now_iso()
        try:
            events_key = job_events_key(self._prefix, cleaned["jobId"])
            stream_id = await self._backend.add(events_key, {"d": json.dumps(cleaned)}, self._maxlen)
            await self._update_snapshot(user_id, cleaned, stream_id)
            return stream_id
        except Exception as exc:  # noqa: BLE001 - degrade, never fail the producer
            logger.warning("Realtime publish failed (%s): %s", type(exc).__name__, exc)
            return None

    def _keep_percent_rising(self, event: dict[str, Any]) -> bool:
        """Never let the percent of one attempt go down. False when the event is a progress line that would.

        An event of another kind that carries a lower percent is kept without it. A terminal status forgets the job.
        """
        job_id, attempt = event["jobId"], event["attemptId"]
        data = event["data"]
        status = data.get("status")
        percent = data.get("percent")
        if isinstance(status, str) and status in TERMINAL_STATUSES:
            self._high_percent.pop(job_id, None)
            return True
        if not attempt or isinstance(percent, bool) or not isinstance(percent, (int, float)):  # no attempt (an API log line): not held back, mark untouched
            return True
        known = self._high_percent.get(job_id)
        if known is None or known[0] != attempt or percent >= known[1]:
            if len(self._high_percent) > 5000 and job_id not in self._high_percent:
                self._high_percent.pop(next(iter(self._high_percent)))
            self._high_percent[job_id] = (attempt, float(percent))
            return True
        if event["type"] == "progress" or str(event["event"]).endswith(".progress"):
            return False
        del data["percent"]
        return True

    async def _update_snapshot(self, user_id, event: dict[str, Any], stream_id: str) -> None:
        job_id = event["jobId"]
        data = event["data"]
        status = data.get("status")
        stage = data.get("stage")
        percent = data.get("percent")
        if event["type"] == "log" and not (status or stage or percent is not None):
            return

        snapshot: dict[str, str] = {"updatedAt": event["ts"], "lastEventId": stream_id}
        for name in ("status", "stage", "percent", "currentFrame", "totalFrames", "etaSeconds",
                     "framesPerSecond", "queuePosition"):
            if data.get(name) is not None:
                snapshot[name] = str(data[name])
        if event["attemptId"]:
            snapshot["attemptId"] = event["attemptId"]
        progress_key = job_progress_key(self._prefix, job_id)
        await self._backend.set_hash(progress_key, snapshot)

        terminal = isinstance(status, str) and status in TERMINAL_STATUSES
        if terminal:
            await self._backend.expire(job_events_key(self._prefix, job_id), self._retention)
            await self._backend.expire(progress_key, self._retention)

        training_status = data.get("trainingStatus")
        archive_now = terminal or (
            isinstance(training_status, str) and training_status.upper() in TERMINAL_STATUSES
        )
        if archive_now and self.on_terminal is not None:
            try:
                self.on_terminal(user_id, job_id)
            except Exception:  # noqa: BLE001 - never fail the producer
                logger.warning("Terminal hook failed for job %s", job_id, exc_info=True)

        if user_id is None:
            return
        pct = float(percent) if isinstance(percent, (int, float)) else None
        # The run's place, when the event says so (a retarget): event data carries
        # scalars only, so the producer sends the machine id flat ("" for the cloud).
        placement_machine = data.get("placementMachineId")
        placement = (
            {"type": "machine", "machineId": placement_machine} if placement_machine
            else {"type": "cloud"} if placement_machine == "" else None
        )
        changed = bool(status) or (stage is not None and stage != self._last_card_stage.get(job_id))
        if placement is not None and str(placement_machine) != self._last_card_placement.get(job_id):
            changed = True  # the run moved places (a retarget to the cloud, or onto a machine)
        if pct is not None and abs(pct - self._last_card_percent.get(job_id, -100.0)) >= CARD_PERCENT_STEP:
            changed = True
        if not changed:
            return
        if pct is not None:
            self._last_card_percent[job_id] = pct
        if stage is not None:
            self._last_card_stage[job_id] = str(stage)
        if placement is not None:
            self._last_card_placement[job_id] = str(placement_machine)
        if terminal:
            self._last_card_percent.pop(job_id, None)
            self._last_card_stage.pop(job_id, None)
            self._last_card_placement.pop(job_id, None)
        name = str(event.get("event") or "")
        ended = terminal or archive_now or name.rsplit(".", 1)[-1] in ("completed", "failed", "cancelled")
        card = {k: v for k, v in {
            "jobId": job_id, "status": status, "stage": stage, "percent": pct,
            "etaSeconds": data.get("etaSeconds"), "attemptId": event["attemptId"] or None,
            # Which kind of work this is (tracking, training, ...), and whether it just ended: the web app shows
            # background work per kind and drops it from the card when it ends.
            "scope": event.get("scope"), "ended": True if ended else None,
            # Where the run runs, when the event says so (a retarget): the card chip reads it.
            "placement": placement,
        }.items() if v is not None}
        await self._backend.add(
            user_updates_key(self._prefix, user_id), {"d": json.dumps(card)}, self._user_maxlen
        )

    async def push_user(self, user_id: int | str, payload: dict[str, Any]) -> str:
        """Append one event to the user's live stream (the one the job cards use). Raises when the stream is down; callers decide."""
        return await self._backend.add(user_updates_key(self._prefix, user_id), {"d": json.dumps(payload)}, self._user_maxlen)

    # -- reads used by endpoints ---------------------------------------------------

    async def progress_snapshots(self, job_ids: list[str]) -> dict[str, dict[str, str]]:
        try:
            rows = await self._backend.get_hashes([job_progress_key(self._prefix, j) for j in job_ids])
        except Exception:  # noqa: BLE001
            return {}
        return {job_id: row for job_id, row in zip(job_ids, rows) if row}


def _now_iso() -> str:
    from datetime import datetime

    return datetime.now(UTC).isoformat()


__all__ = [
    "EventPublisher", "clean_event", "job_events_key", "job_progress_key", "user_updates_key",
    "TERMINAL_STATUSES",
]

