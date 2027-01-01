"""NotificationService: what happened, told to the person who owns it.

One place to say "tell the user": any service calls :meth:`notify`. A notification is a small record kept per user, so it survives a
restart, can be read or cleared one by one, and is pushed to the browser on the user's live stream (the same one the job cards use),
so nothing polls. The record is stored first and pushed second: a missing push costs a refresh, never the notification.

``type`` is dotted, ``area.outcome`` (``publish.completed``, ``tracking.failed``). The server sends words and ids, never links:
the web app's registry turns a type and its ``source`` into an icon and a place to go.
"""

from __future__ import annotations

import asyncio
import logging
import re
import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, List

from occiplab_api.config.container import Container
from occiplab_api.storage import entities

logger = logging.getLogger(__name__)

LEVELS = ("success", "info", "warning", "error")
TYPE_PATTERN = re.compile(r"^[a-z][a-z0-9_-]*(\.[a-z][a-z0-9_]*)+$")
# A user keeps their newest MAX_KEPT notifications, none older than MAX_AGE.
MAX_KEPT = 100
MAX_AGE = timedelta(days=30)
# The same dedupe key within this many newest notifications is the same event.
DEDUPE_WINDOW = 50
SOURCE_KEYS = ("jobId", "datasetId", "versionId", "runId", "evaluationId", "predictionId")
# The preference kind each notification area follows. The kinds are the ``NotificationKind`` list in
# ``occiplab_api.api.v1.me`` (a test checks the two stay in step); a type whose area is not here has no
# choice of its own and is always stored. ``reanchor`` is one such area: re-annotation notifications are
# always stored, whatever the choices.
_AREA_TO_KIND: dict[str, str] = {
    "tracking": "tracking",
    "quality": "quality",
    "publish": "publish",
    "training": "training",
    "model-evaluation": "evaluation",
    "model-prediction": "prediction",
    "model-export": "export",
    "export": "export",
    "upload": "upload",
}


def _preference_kind(type: str) -> str | None:
    """The preference kind a notification type follows, or None when there is no choice for it."""
    return _AREA_TO_KIND.get(type.split(".", 1)[0])


def _now() -> datetime:
    return datetime.now(timezone.utc)


_id_lock = threading.Lock()
_last_millis = 0


def _new_id() -> str:
    """Sorts newest first as a table row key (a later time is a smaller number), and is unique.

    The time never repeats within this process: two notifications made in the same millisecond still sort in the order they
    were made, instead of by their random suffix.
    """
    global _last_millis
    with _id_lock:
        _last_millis = max(int(_now().timestamp() * 1000), _last_millis + 1)
        millis = _last_millis
    return f"{10**13 - millis:013d}_{uuid.uuid4().hex[:8]}"


class NotificationService:
    def __init__(self, container: Container) -> None:
        self._c = container

    @property
    def _repo(self):
        if self._c.notification_repo is None:
            raise RuntimeError("notification repository is not configured")
        return self._c.notification_repo

    # -- producing ----------------------------------------------------------

    async def notify(
        self, user_id: int, *, type: str, level: str = "info", title: str, body: str = "",
        source: dict[str, Any] | None = None, dedupe_key: str | None = None,
    ) -> dict[str, Any] | None:
        """Store a notification for a user and push it to their browser. Returns it, or None when it was already told (same ``dedupe_key``) or the person turned the bell off for its kind."""
        if not TYPE_PATTERN.match(type):
            raise ValueError(f"A notification type is dotted lower-case words, like publish.completed (got {type!r}).")
        if level not in LEVELS:
            raise ValueError(f"A notification level is one of {', '.join(LEVELS)} (got {level!r}).")
        rows = await asyncio.to_thread(self._repo.list, user_id)
        if dedupe_key and any(str(r.get("dedupeKey") or "") == dedupe_key for r in rows[:DEDUPE_WINDOW]):
            return None
        notification = {
            "id": _new_id(), "type": type, "level": level,
            "title": title.strip()[:200], "body": (body or "").strip()[:500],
            "createdAt": _now().isoformat(), "readAt": None,
            "source": {k: str(v) for k, v in (source or {}).items() if k in SOURCE_KEYS and v},
            "dedupeKey": dedupe_key,
        }
        if level != "error" and not await self._bell_wanted(user_id, _preference_kind(type)):
            # The person turned the bell off for this kind: nothing is stored and the bell count does not
            # change, but open pages still re-read the data the notification is about.
            await self.push(user_id, {"kind": "notification.muted", "type": type, "source": notification["source"]})
            return None
        await asyncio.to_thread(self._repo.upsert, entities.notification_to_entity(user_id, notification))
        await self._prune(user_id, [str(notification["id"])] + [str(r["RowKey"]) for r in rows], rows)
        await self.push(user_id, {"kind": "notification", "notification": notification})
        return notification

    async def _bell_wanted(self, user_id: int, kind: str | None) -> bool:
        """Whether the person wants the bell for this kind: True when there is no kind, no saved choice for it, or the read fails."""
        if kind is None:
            return True
        try:
            saved = await self._c.services["user"].get_preferences(user_id)
            choices = saved.get("notifications")
            if not isinstance(choices, dict):
                return True
            choice = choices.get(kind)
            if not isinstance(choice, dict):
                return True
            bell = choice.get("bell")
            return bell if isinstance(bell, bool) else True
        except Exception:  # noqa: BLE001 - a failure to read the choices must not lose a notification
            logger.warning("Could not read the notification choices of user %s", user_id, exc_info=True)
            return True

    async def _prune(self, user_id: int, ids: list[str], rows: list[dict[str, Any]]) -> None:
        """Keep the newest MAX_KEPT, and nothing older than MAX_AGE."""
        cutoff = (_now() - MAX_AGE).isoformat()
        for key in ids[MAX_KEPT:]:
            await asyncio.to_thread(self._repo.delete, user_id, key)
        for row in rows[: MAX_KEPT - 1]:
            if str(row.get("createdAt") or "") < cutoff:
                await asyncio.to_thread(self._repo.delete, user_id, str(row["RowKey"]))

    async def push(self, user_id: int, payload: dict[str, Any]) -> None:
        """Send one event on the user's live stream. Best effort: a stream that is down must not fail whoever notified."""
        events = self._c.events
        if events is None:
            return
        try:
            await events.push_user(user_id, payload)
        except Exception:  # noqa: BLE001
            logger.warning("Could not push a %s event to user %s", payload.get("kind"), user_id, exc_info=True)

    async def activity_changed(self, user_id: int) -> None:
        """Tell the browser that what is running changed, so it reads the running list again (no polling)."""
        await self.push(user_id, {"kind": "activity.changed"})

    # -- reading and changing -----------------------------------------------

    async def list(self, user_id: int, *, limit: int = 30, before: str | None = None) -> dict[str, Any]:
        """A page, newest first, the unread count, and the cursor for the next page (None at the end)."""
        rows = [entities.notification_from_entity(r) for r in await asyncio.to_thread(self._repo.list, user_id)]
        unread = sum(1 for n in rows if not n["readAt"])
        if before:
            rows = [n for n in rows if n["id"] > before]
        page = rows[:limit]
        return {"items": page, "unreadCount": unread, "nextCursor": page[-1]["id"] if len(rows) > limit else None}

    async def mark_read(self, user_id: int, ids: List[str] | None = None, *, all: bool = False) -> int:
        """Mark some (or all) read. Returns the unread count after."""
        rows = await asyncio.to_thread(self._repo.list, user_id)
        wanted = set(ids or [])
        now = _now().isoformat()
        for row in rows:
            if not row.get("readAt") and (all or str(row["RowKey"]) in wanted):
                await asyncio.to_thread(self._repo.upsert, {**row, "readAt": now})
                row["readAt"] = now
        return sum(1 for r in rows if not r.get("readAt"))

    async def delete(self, user_id: int, notification_id: str) -> bool:
        if await asyncio.to_thread(self._repo.get, user_id, notification_id) is None:
            return False
        await asyncio.to_thread(self._repo.delete, user_id, notification_id)
        return True

    async def clear(self, user_id: int) -> None:
        for row in await asyncio.to_thread(self._repo.list, user_id):
            await asyncio.to_thread(self._repo.delete, user_id, str(row["RowKey"]))

    # -- producers ----------------------------------------------------------

    async def on_run_ended(self, run: Any) -> None:
        """The one hook for runs from workers: tell the owner when tracking, re-anchoring, a quality check, training or an export ended.

        A cancelled run tells nobody (the person asked for it). Called by ``RunService`` for every run that ends, with the run record.
        """
        from cvf_core.domain.state_machine import RunState
        from cvf_core.queue.messages import JobKind

        if run.kind is JobKind.MODEL_EXPORT:
            await self._on_export_ended(run)
            return
        if run.kind is JobKind.MODEL_EVALUATE:
            from occiplab_api.services.evaluation_service import service_for

            await service_for(self._c).on_run_ended(run)
            return
        if run.kind is JobKind.MODEL_PREDICT:
            from occiplab_api.services.prediction_service import service_for as prediction_service_for

            await prediction_service_for(self._c).on_run_ended(run)
            return
        words = {
            JobKind.TRACKING_RUN: ("tracking", "Tracking"),
            JobKind.REANCHOR_RUN: ("reanchor", "Re-annotation"),
            JobKind.QUALITY_RUN: ("quality", "Quality check"),
            JobKind.TRAINING_RUN: ("training", "Training"),
            JobKind.DATASET_EXPORT: ("export", "Export"),
        }
        if run.kind not in words or run.state not in (RunState.COMPLETED, RunState.FAILED):
            return
        area, label = words[run.kind]
        done = run.state is RunState.COMPLETED
        jobs = self._c.services["job"]
        job = await jobs.get_job(run.job_id)
        name = run.job_id
        if job is not None:
            await jobs.ensure_names([job])
            name = jobs.display_name(job)
        source = {"jobId": run.job_id, "runId": run.attempt_id}
        if run.kind in (JobKind.TRAINING_RUN, JobKind.DATASET_EXPORT):
            source |= await self._version_of(run)
        await self.notify(
            int(run.user_id), type=f"{area}.{'completed' if done else 'failed'}", level="success" if done else "error",
            title=f"{label} {'finished' if done else 'failed'}: {name}",
            body="" if done else (run.error or "It stopped with an error."),
            source=source, dedupe_key=f"{area}:{run.attempt_id}",
        )

    async def _on_export_ended(self, run: Any) -> None:
        """A model export ended: one audit line, and a fixed-word notification for the owner (never a worker's text).

        The model page is the destination, so the training run's id comes from the request document the API itself wrote.
        A cancelled export tells nobody (the person asked for it).
        """
        from cvf_core.domain.model_package import EXPORT_ID
        from occiplab_api import model_exports
        from occiplab_api.audit import audit

        state, reason = model_exports.run_outcome(run)
        if state not in ("COMPLETED", "FAILED", "CANCELLED"):
            return
        training_run_id = ""
        placement = "machine" if getattr(run, "on_machine", False) else "cloud"
        try:
            request = await self._c.services["runs"].read_request(run)
            candidate = request.get("training_run_id") if isinstance(request, dict) else None
            training_run_id = candidate if isinstance(candidate, str) and "/" not in candidate and len(candidate) <= 100 else ""
        except Exception:  # noqa: BLE001 - the notification still goes out, just without its link
            logger.warning("Could not read the request of export %s", run.attempt_id, exc_info=True)
        if EXPORT_ID.fullmatch(str(run.attempt_id)) is None:
            return
        audit(
            f"model_export.{'completed' if state == 'COMPLETED' else 'failed'}", user=run.user_id, run=training_run_id or None,
            export=run.attempt_id, format="onnx", placement=placement, outcome=state.lower(),
        )
        if state == "CANCELLED":
            return
        done = state == "COMPLETED"
        await self.notify(
            int(run.user_id), type=f"model-export.{'completed' if done else 'failed'}",
            level="success" if done else "error", title="ONNX export ready" if done else "ONNX export failed",
            body="" if done else (reason or model_exports.GENERIC),
            source={"jobId": run.job_id, "runId": training_run_id},
            dedupe_key=f"model-export:{run.attempt_id}",
        )

    async def _version_of(self, run: Any) -> dict[str, str]:
        """The dataset and version a training or export run worked on, so its notification can open them."""
        from cvf_core.queue.messages import JobKind

        version_id: str | None = None
        try:
            if run.kind is JobKind.TRAINING_RUN:
                for row in await self._c.services["training"].list_runs(job_ids={run.job_id}):
                    if row["runId"] == run.attempt_id:
                        version_id = row.get("versionId")
            elif self._c.blob_client is not None:
                from occiplab_api import exports

                records = await asyncio.to_thread(
                    exports.read_records, self._c.blob_client, self._c.settings.blob.training_container, run.job_id,
                )
                version_id = next((r.get("versionId") for r in records if r.get("exportId") == run.attempt_id), None)
            if not version_id:
                return {}
            version = await self._c.services["versions"].get(run.job_id, version_id)
        except Exception:  # noqa: BLE001 - the notification still goes out, just without the link target
            logger.warning("Could not find the version of run %s", run.attempt_id, exc_info=True)
            return {}
        return {"versionId": version_id, **({"datasetId": version["datasetId"]} if version and version.get("datasetId") else {})}


__all__ = ["NotificationService", "LEVELS", "MAX_KEPT", "MAX_AGE"]
