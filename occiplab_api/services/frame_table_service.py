"""The frame table of a job's video: the probe's fields on the Videos row, and the refresh for older videos.

A video checked before frame tables existed has no ``frameTableKey``. Reading its job's workspace queues one
``media.probe`` with ``refresh: true``. The attempt id is derived from the video and its ETag, so it is the
idempotency key: one video version is probed once, however often (or concurrently) the workspace is read.
A refresh changes only the facts it measured. It never rejects, moves or removes the video.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from typing import Any, Final, Literal

from pydantic import ValidationError

from cvf_core.blob import keys
from cvf_core.domain.media_contracts import ProbeFrameFields
from cvf_core.domain.models import TrackingJob
from cvf_core.domain.state_machine import TERMINAL, RunState
from cvf_core.queue.messages import JobKind
from cvf_core.settings.tunables import get_tunables
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.dispatch.service import REFRESH_ATTEMPT_PREFIX, RunConflict, RunNotFound
from occiplab_api.services.playback_service import PlaybackService

logger = logging.getLogger(__name__)

FrameTableState = Literal["ready", "pending", "failed"]
STATE_READY: Final = "ready"
STATE_PENDING: Final = "pending"
STATE_FAILED: Final = "failed"

# The facts of the video itself that a refresh measures again (the timeline sprite is not one of them).
_REFRESHED_FACTS = ("width", "height", "fps", "frameCount", "durationSeconds", "codec", "container", "sizeBytes")


def refresh_attempt_id(video_id: str, etag: str) -> str:
    return REFRESH_ATTEMPT_PREFIX + hashlib.sha256(f"{video_id}|{etag}".encode()).hexdigest()[:32]


def probe_columns(meta: dict[str, Any], job_id: str, video_id: str) -> dict[str, Any]:
    """The Videos columns for the fields a probe result adds; empty for a result without them.

    ``frameTableState`` is ``ready`` with a table and ``failed`` when the worker measured the video but could not build one.
    Only the key this video's table has by layout is accepted.
    """
    try:
        fields = ProbeFrameFields.model_validate(meta).model_dump(by_alias=True, exclude_none=True)
    except ValidationError:
        logger.warning("The probe result of %s/%s has invalid frame fields", job_id, video_id)
        return {"frameTableState": STATE_FAILED}
    if fields.get("frameTableKey") not in (None, keys.frame_table_key(job_id, video_id)):
        logger.warning("The probe result of %s/%s names another video's frame table", job_id, video_id)
        del fields["frameTableKey"]
    if fields.get("frameTableKey"):
        return {**fields, "frameTableState": STATE_READY}
    if fields.get("displayWidth"):
        return {**fields, "frameTableState": STATE_FAILED}
    return fields


class FrameTableService:
    def __init__(self, container: Any) -> None:
        self._c = container

    @property
    def _bucket(self) -> str:
        return self._c.settings.blob.video_container

    async def _row(self, video_id: str) -> dict[str, Any] | None:
        return await asyncio.to_thread(self._c.video_repo.get, video_id)

    async def _save(self, row: dict[str, Any], changes: dict[str, Any]) -> None:
        # "etag" on a row that was read is the table's own concurrency tag, not a column to write back.
        entity = {**row, **changes}
        entity.pop("etag", None)
        await asyncio.to_thread(self._c.video_repo.upsert, entity)

    async def state_for(self, job: TrackingJob, row: dict[str, Any] | None) -> FrameTableState:
        """``ready``, ``pending`` or ``failed`` for the job's video, queueing the refresh it needs (once)."""
        if row is None:
            return STATE_FAILED
        if row.get("frameTableKey"):
            return STATE_READY
        if row.get("frameTableState") == STATE_FAILED:
            return STATE_FAILED
        runs = self._c.services.get("runs")
        if runs is None or self._c.blob_client is None or str(row.get("jobId") or job.job_id) != job.job_id:
            return STATE_FAILED
        video_id = str(row["RowKey"])
        video_key = keys.video_key(job.job_id, video_id)
        etag = str(row.get("blobEtag") or "")
        size = int(row.get("sizeBytes") or 0)
        if not etag:  # a video checked before the blob's version was recorded
            props = await asyncio.to_thread(self._c.blob_client.get_properties, self._bucket, video_key)
            if props is None:
                return STATE_FAILED
            etag, size = str(props["etag"]), int(props["size"])
        attempt_id = refresh_attempt_id(video_id, etag)
        try:
            run = await runs.get(job.job_id, attempt_id)
        except RunNotFound:
            run = None
        if run is not None:
            return await self._existing_state(run, row)
        request = {
            "job_id": job.job_id, "video_id": video_id, "video_container": self._bucket, "video_key": video_key,
            "etag": etag, "size_bytes": size, "refresh": True,
            "limits": {"timeout_seconds": get_tunables().media_probe_timeout_seconds},
        }
        try:
            await runs.start_run(job.job_id, JobKind.MEDIA_PROBE, job.user_id, request, attempt_id=attempt_id)
        except RunConflict:
            pass  # another read queued it first, or the check of a new upload is running: a later read looks again
        return STATE_PENDING

    async def _existing_state(self, run: RunRecord, row: dict[str, Any]) -> FrameTableState:
        """The state when this video version's refresh already exists. A finished one whose outcome has not
        reached the row (the listener failed, or has not run yet) is applied now."""
        if run.state not in TERMINAL:
            return STATE_PENDING
        if run.state is not RunState.COMPLETED:
            await self._save(row, {"frameTableState": STATE_FAILED})
            return STATE_FAILED
        await self.apply_refresh(run)
        current = await self._row(str(row["RowKey"]))
        return STATE_READY if current and current.get("frameTableKey") else STATE_FAILED

    async def _current_row(self, job_id: str, video_id: str) -> dict[str, Any] | None:
        """The row of ``video_id`` while it is still the job's video."""
        job = await self._c.services["job"].get_job(job_id)
        if job is None or keys.normalize_video_id(job.video_file) != video_id:
            return None
        row = await self._row(video_id)
        if row is None or str(row.get("jobId") or job_id) != job_id:
            return None
        return row

    async def apply_refresh(self, run: RunRecord) -> None:
        meta = run.result
        video_id = str(meta.get("video_id") or "")
        if not video_id or video_id != keys.normalize_video_id(video_id):
            return
        row = await self._current_row(run.job_id, video_id)
        if row is None:
            # The video was replaced or removed while it was probed: drop the table the worker just wrote.
            try:
                await asyncio.to_thread(
                    self._c.blob_client.delete, self._bucket, keys.frame_table_key(run.job_id, video_id)
                )
            except Exception:  # noqa: BLE001 - cleanup only; deleting the job removes it too
                logger.warning("Could not delete the frame table of %s/%s", run.job_id, video_id, exc_info=True)
            return
        etag = str(meta.get("etag") or "")
        if row.get("blobEtag") and etag != row["blobEtag"]:
            return  # measured other bytes than the row describes
        changes = {name: meta[name] for name in _REFRESHED_FACTS if meta.get(name) is not None}
        changes.update(probe_columns(meta, run.job_id, video_id))
        changes.setdefault("frameTableState", STATE_FAILED)  # finished without a table: do not ask again
        if etag:
            changes["blobEtag"] = etag
        await self._save(row, changes)
        await self._c.cache.delete("video:list")
        # Older videos only get their facts at a refresh: decide the playback copy now.
        await PlaybackService(self._c).decide(run.job_id, video_id)

    async def refresh_failed(self, run: RunRecord) -> None:
        """Record that this video has no table, so it is not probed again. Nothing else about it changes."""
        try:
            request = await self._c.services["runs"].read_request(run)
        except Exception:  # noqa: BLE001 - the next workspace read finds the failed run and records it
            logger.warning("Could not read the request of %s/%s", run.job_id, run.attempt_id, exc_info=True)
            return
        row = await self._current_row(run.job_id, str(request.get("video_id") or ""))
        if row is not None and not row.get("frameTableKey"):
            await self._save(row, {"frameTableState": STATE_FAILED})


__all__ = ["FrameTableService", "FrameTableState", "STATE_FAILED", "STATE_PENDING", "STATE_READY", "probe_columns", "refresh_attempt_id"]
