"""The playback copy of a job's video: the decision, the queued run and the recorded state.

A video that browsers struggle to play (a heavy codec, a 10-bit pixel format, a tall or high-bit-rate
frame, sparse keyframes) gets one smaller ``media.playback`` run per video version, queued by the API
when the video's facts are known: at the end of the upload's probe, after the refresh that gives an
older video its facts, or at the first workspace read that finds a qualifying video. The attempt id is
derived from the video and its ETag, so one video version is copied once, however often the workspace
is read. The decision is recorded on the Videos row (``playbackState``); the workspace shows it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from typing import Any, Final, Literal, cast

from pydantic import ValidationError

from cvf_core.blob import keys
from cvf_core.domain.media_contracts import PlaybackRequest, PlaybackResult, PlaybackState
from cvf_core.domain.models import TrackingJob
from cvf_core.domain.state_machine import TERMINAL
from cvf_core.queue.messages import JobKind
from cvf_core.settings.tunables import get_tunables
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.dispatch.service import RunConflict

logger = logging.getLogger(__name__)

PlaybackCopyState = Literal["none", "pending", "ready", "failed", "skipped"]
STATE_NONE: Final = "none"
STATE_PENDING: Final = "pending"
STATE_READY: Final = "ready"
STATE_FAILED: Final = "failed"
STATE_SKIPPED: Final = "skipped"
_ALL_STATES = frozenset({STATE_NONE, STATE_PENDING, STATE_READY, STATE_FAILED, STATE_SKIPPED})

# The stable code recorded when a run failed, was cancelled or answered with an unusable result.
RUN_FAILED_REASON: Final = "playback.run_failed"

# The facts of the video the decision reads (columns of the Videos row). A fact that is missing does
# not trigger a copy by itself; a video whose facts are not measured yet is left undecided.
_FACTS = ("codec", "pixFmt", "container", "displayHeight", "bitRate", "maxKeyframeGapSeconds")
_OK_CODEC = "h264"
_OK_PIX_FMT = "yuv420p"
_OK_CONTAINERS = ("mp4", "mov")


def playback_attempt_id(video_id: str, etag: str) -> str:
    return "playback-" + hashlib.sha256(f"{video_id}|{etag}".encode()).hexdigest()[:32]


def needs_copy(facts: dict[str, Any], t: Any) -> bool:
    """Whether the video's known facts break a playback-copy rule. A missing fact never triggers one."""
    codec = facts.get("codec")
    if codec and codec != _OK_CODEC:
        return True
    pix_fmt = facts.get("pixFmt")
    if pix_fmt and pix_fmt != _OK_PIX_FMT:  # 10-bit formats such as yuv420p10le count as not
        return True
    container = facts.get("container")
    if container and container not in _OK_CONTAINERS:
        return True
    height = facts.get("displayHeight")
    if height is not None and int(height) > t.playback_copy_max_height:
        return True
    bit_rate = facts.get("bitRate")
    if bit_rate is not None and int(bit_rate) > t.playback_copy_max_bitrate:
        return True
    gap = facts.get("maxKeyframeGapSeconds")
    if gap is not None and float(gap) > t.playback_copy_max_keyframe_seconds:
        return True
    return False


def _has_facts(row: dict[str, Any]) -> bool:
    return any(row.get(name) not in (None, "") for name in _FACTS)


class PlaybackService:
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

    def register_run_listener(self) -> None:
        runs = self._c.services.get("runs")
        if runs is not None:
            runs.add_listener(JobKind.MEDIA_PLAYBACK, _PlaybackListener(self))

    async def cancel_active(self, job_id: str, keep_video_id: str | None = None, *, force: bool = False) -> None:
        """Cancel the job's queued or running playback copies so they do not keep working for a video
        that is gone or replaced. Never raises: a copy that cannot be cancelled is left to its worker,
        and the next delete or replace tries again.

        ``keep_video_id`` names the video the job keeps (a replace): the copy of that video is not cancelled.
        ``force=True`` (a job delete) makes a running copy terminal CANCELLED now, as for the tracking runs;
        ``force=False`` (a replace) is cooperative: the worker confirms at its next checkpoint, and a queued
        copy never starts.
        """
        runs = self._c.services.get("runs")
        if runs is None:
            return
        try:
            for run in await runs.list_for_job(job_id):
                if run.kind is not JobKind.MEDIA_PLAYBACK or run.state in TERMINAL:
                    continue
                try:
                    request = await runs.read_request(run)
                    if keep_video_id is not None and str(request.get("video_id") or "") == keep_video_id:
                        continue  # the copy of the video the job keeps
                    await runs.request_cancel(job_id, run.attempt_id, force=force)
                except RunConflict:
                    pass  # another caller moved it first (as in tracking_service._cancel_active_run)
        except Exception:  # noqa: BLE001 - cancellation is best-effort upkeep; the next delete or replace tries again
            logger.warning("Could not cancel the playback copies of job %s", job_id, exc_info=True)

    async def state_for(self, job: TrackingJob, row: dict[str, Any] | None) -> PlaybackCopyState:
        """``none``, ``pending``, ``ready``, ``failed`` or ``skipped`` for the job's video.

        A video whose facts are known and whose ``playbackState`` is ``none`` gets its decision here:
        a qualifying video is queued once (the attempt id is its idempotency key), the rest are skipped.
        """
        if row is None:
            return STATE_NONE
        state = str(row.get("playbackState") or STATE_NONE)
        if state in _ALL_STATES and state != STATE_NONE:
            return cast(PlaybackCopyState, state)
        if not get_tunables().playback_copy_enabled:
            # Not recorded: when copies are turned on later, the videos already opened are decided then.
            return STATE_SKIPPED
        if not _has_facts(row):
            return STATE_NONE  # the facts are not measured yet: an older video waits for its refresh
        if needs_copy(row, get_tunables()):
            await self._queue(job, row)
            return STATE_PENDING
        await self._save(row, {"playbackState": STATE_SKIPPED})
        return STATE_SKIPPED

    async def decide(self, job_id: str, video_id: str) -> None:
        """Decide the playback copy of a video whose facts just landed (after a probe or a refresh).

        Never raises: a failed decision leaves the state undecided, and the next workspace read tries again.
        """
        try:
            job = await self._c.services["job"].get_job(job_id)
            if job is None:
                return
            row = await self._row(video_id)
            if row is None or str(row.get("jobId") or job_id) != job_id:
                return
            await self.state_for(job, row)
        except Exception:  # noqa: BLE001 - background upkeep; the next workspace read tries again
            logger.warning("Could not decide the playback copy of %s/%s", job_id, video_id, exc_info=True)

    async def _queue(self, job: TrackingJob, row: dict[str, Any]) -> None:
        runs = self._c.services.get("runs")
        if runs is None:
            return
        video_id = str(row["RowKey"])
        etag = str(row.get("blobEtag") or "")
        if not etag:  # a video checked before the blob's version was recorded
            props = await asyncio.to_thread(
                self._c.blob_client.get_properties, self._bucket, keys.video_key(job.job_id, video_id)
            )
            if props is None:
                return  # the video's bytes are gone: there is nothing to copy
            etag = str(props["etag"])
        t = get_tunables()
        request = PlaybackRequest(
            job_id=job.job_id, video_id=video_id, video_container=self._bucket,
            video_key=keys.video_key(job.job_id, video_id), etag=etag,
            target_height=min(t.playback_copy_max_height, int(row.get("displayHeight") or t.playback_copy_max_height)),
            maxrate=t.playback_copy_maxrate, crf=t.playback_copy_crf,
        ).model_dump(by_alias=True)
        try:
            await runs.start_run(
                job.job_id, JobKind.MEDIA_PLAYBACK, job.user_id, request,
                attempt_id=playback_attempt_id(video_id, etag),
            )
        except RunConflict:
            return  # another read queued it first, or another copy of this job is running: a later read looks again
        await self._save(row, {"playbackState": STATE_PENDING})

    async def apply_result(self, run: RunRecord) -> None:
        """Record what a finished playback run made: the copy, or the failure that stopped it."""
        try:
            result = PlaybackResult.model_validate(run.result)
        except ValidationError:
            logger.warning("The playback result of %s/%s is invalid", run.job_id, run.attempt_id)
            await self._record_failed(run)
            return
        video_id = result.video_id
        if not video_id or video_id != keys.normalize_video_id(video_id):
            logger.warning("The playback result of %s/%s names an unusable video", run.job_id, run.attempt_id)
            return
        row = await self._row(video_id)
        if row is None:
            return  # the video is gone; the job's removal takes the rest with it
        # The copy is made from exactly the bytes the request named. If the video is no longer the
        # job's, or its bytes changed while the copy was made, the copy is stale: drop it, record nothing.
        if not await self._is_current(run.job_id, video_id) or str(row.get("blobEtag") or "") != await self._request_etag(run):
            await self._delete_copy(run.job_id, video_id)
            return
        if result.state is PlaybackState.READY:
            if result.playback_key != keys.playback_copy_key(run.job_id, video_id):
                logger.warning("The playback result of %s/%s names another video's copy", run.job_id, run.attempt_id)
                await self._record_failed(run)
                return
            changes: dict[str, Any] = {
                "playbackState": STATE_READY, "playbackKey": result.playback_key,
                "playbackEtag": result.playback_etag,
            }
            scrub = self._scrub_change(row, result)
            if scrub is not None:
                changes["scrub"] = scrub
        else:  # failed or skipped: the worker's stable reason code, when it gave one
            changes = {"playbackState": result.state.value, "playbackReason": result.reason or ""}
        await self._save(row, changes)

    async def result_failed(self, run: RunRecord) -> None:
        """Record that this video's copy failed or was cancelled, so it is not made again."""
        await self._record_failed(run)

    async def _record_failed(self, run: RunRecord) -> None:
        try:
            request = await self._c.services["runs"].read_request(run)
        except Exception:  # noqa: BLE001 - the next workspace read finds the run and records it
            logger.warning("Could not read the request of %s/%s", run.job_id, run.attempt_id, exc_info=True)
            return
        video_id = str(request.get("video_id") or "")
        row = await self._row(video_id)
        if row is not None and await self._is_current(run.job_id, video_id):
            await self._save(row, {"playbackState": STATE_FAILED, "playbackReason": RUN_FAILED_REASON})

    async def _request_etag(self, run: RunRecord) -> str:
        try:
            request = await self._c.services["runs"].read_request(run)
        except Exception:  # noqa: BLE001 - treat an unreadable request as a mismatched version
            logger.warning("Could not read the request of %s/%s", run.job_id, run.attempt_id, exc_info=True)
            return ""
        return str(request.get("etag") or "")

    async def _is_current(self, job_id: str, video_id: str) -> bool:
        job = await self._c.services["job"].get_job(job_id)
        return job is not None and keys.normalize_video_id(job.video_file) == video_id

    async def _delete_copy(self, job_id: str, video_id: str) -> None:
        try:
            await asyncio.to_thread(
                self._c.blob_client.delete, self._bucket, keys.playback_copy_key(job_id, video_id)
            )
        except Exception:  # noqa: BLE001 - cleanup only; deleting the job removes it too
            logger.warning("Could not delete the playback copy of %s/%s", job_id, video_id, exc_info=True)

    @staticmethod
    def _scrub_change(row: dict[str, Any], result: PlaybackResult) -> str | None:
        """The row's ``scrub`` column for the copy's layout: a missing sprite is replaced, a smaller one never is."""
        if result.scrub is None:
            return None
        new = result.scrub.model_dump(by_alias=True)
        try:
            existing = json.loads((row.get("scrub") or "") or "null")
        except (TypeError, ValueError):
            existing = None
        if isinstance(existing, dict) and int(new.get("count", 0)) <= int(existing.get("count", 0)):
            return None  # never replace an existing sprite with a smaller one
        return json.dumps(new, separators=(",", ":"))


class _PlaybackListener:
    def __init__(self, service: PlaybackService) -> None:
        self._service = service

    async def on_completed(self, run) -> None:
        await self._service.apply_result(run)

    async def on_failed(self, run) -> None:
        await self._service.result_failed(run)

    async def on_cancelled(self, run) -> None:
        await self._service.result_failed(run)


__all__ = [
    "PlaybackCopyState",
    "PlaybackService",
    "RUN_FAILED_REASON",
    "STATE_FAILED",
    "STATE_NONE",
    "STATE_PENDING",
    "STATE_READY",
    "STATE_SKIPPED",
    "needs_copy",
    "playback_attempt_id",
]