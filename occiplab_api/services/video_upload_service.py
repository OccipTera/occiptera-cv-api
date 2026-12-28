"""Block-upload lifecycle.

Browsers upload blocks through the API (``PUT .../blocks/{index}``), which
stages them into a *staging* container. On ``complete`` the API commits the
block list, checks the committed size, copies the blob server-side into the
canonical video container (a place no upload can write, so the bytes cannot
change afterwards) and queues a ``media.probe`` run. The media worker validates
the file with ffprobe and writes the thumbnail; its result flips the video to
``ready`` and swaps it into the job. The API never parses the media itself.

The Videos row is the one the legacy flow uses (RowKey = ``<guid><ext>``), so
everything downstream keeps working unchanged.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, BinaryIO

from cvf_core.blob import keys
from cvf_core.blob.client import BlobStorageError
from cvf_core.queue.messages import JobKind
from cvf_core.settings.tunables import get_tunables
from occiplab_api.audit import audit
from occiplab_api.dispatch.service import REFRESH_ATTEMPT_PREFIX
from occiplab_api.services.frame_table_service import FrameTableService, probe_columns
from occiplab_api.services.playback_service import PlaybackService
from occiplab_api.storage import entities

logger = logging.getLogger(__name__)

_JOB_ID = re.compile(r"[A-Za-z0-9._-]{1,128}")
MAX_BLOCKS = 50_000  # Azure limit per blob
STATUS_UPLOADING = "uploading"
STATUS_PROBING = "probing"
STATUS_READY = "ready"
STATUS_REJECTED = "rejected"

# Stable, user-safe reasons. The probe maps its failures onto these.
REASONS = {
    "upload.too_large": "The video is larger than the allowed size.",
    "upload.unsupported_type": "That file type is not supported.",
    "upload.size_mismatch": "The upload was incomplete. Please try again.",
    "upload.invalid_container": "The file is not a readable video.",
    "upload.invalid_codec": "The video uses a codec that is not supported.",
    "upload.too_long": "The video is longer than the allowed duration.",
    "upload.too_large_dimensions": "The video resolution is larger than allowed.",
    "upload.too_many_frames": "The video has more frames than allowed.",
    "upload.probe_failed": "The video could not be checked. Please try again.",
    "upload.processing_unavailable": "Video processing is not available right now.",
    "upload.quota_exceeded": "Too many uploads are in progress. Finish or cancel one and try again.",
    "media.bad_index": "The video's index is damaged or not supported.",
    "upload.not_found": "Upload not found.",
    "upload.expired": "This upload has expired. Please start it again.",
    "upload.already_complete": "This upload is already complete.",
    "upload.bad_block": "A block of the upload was invalid. Please try again.",
}


class UploadError(Exception):
    def __init__(self, code: str, status: int = 400) -> None:
        super().__init__(code)
        self.code = code
        self.status = status
        self.message = REASONS.get(code, code)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    return value.isoformat()


class VideoUploadService:
    def __init__(self, container) -> None:
        self._c = container

    # -- helpers ----------------------------------------------------------------

    @property
    def _blob(self):
        return self._c.blob_client

    @property
    def _staging_container(self) -> str:
        return get_tunables().uploads_staging_container

    @property
    def _video_container(self) -> str:
        return self._c.settings.blob.video_container

    @staticmethod
    def staging_key(job_id: str, video_id: str) -> str:
        return f"{job_id}/{video_id}"

    async def _row(self, video_id: str) -> dict[str, Any] | None:
        return await asyncio.to_thread(self._c.video_repo.get, video_id)

    async def _owned_row(self, job_id: str, video_id: str) -> dict[str, Any]:
        row = await self._row(video_id)
        if row is None or str(row.get("jobId") or "") != job_id or not row.get("stagingBlob"):
            raise UploadError("upload.not_found", 404)
        return row

    def _expiry(self) -> datetime:
        ttl = timedelta(minutes=get_tunables().upload_sas_ttl_minutes)
        return _now() + ttl

    def _view(self, row: dict[str, Any]) -> dict[str, Any]:
        return {
            "uploadId": row["RowKey"],
            "jobId": row.get("jobId"),
            "status": row.get("status"),
            "reasonCode": row.get("reasonCode") or None,
            "reason": REASONS.get(row.get("reasonCode") or "", None),
            "fileName": row.get("displayName"),
            "sizeBytes": row.get("sizeBytes"),
        }

    # -- commands -----------------------------------------------------------------

    async def create(
        self, job_id: str, file_name: str, size_bytes: int, owned_job_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        t = get_tunables()
        if not _JOB_ID.fullmatch(job_id):
            raise UploadError("upload.not_found", 404)
        # Fail before any bytes are sent: without the queue there is nobody to
        # check the video, and the client falls back to the single-request upload.
        if self._c.services.get("runs") is None:
            raise UploadError("upload.processing_unavailable", 503)
        extension = os.path.splitext(file_name)[1].lower()
        if extension not in t.allowed_video_extensions:
            raise UploadError("upload.unsupported_type", 415)
        if size_bytes <= 0 or size_bytes > t.upload_max_bytes:
            raise UploadError("upload.too_large", 413)
        if -(-size_bytes // t.upload_block_size_bytes) > MAX_BLOCKS:
            raise UploadError("upload.too_large", 413)

        # Resume: the same file for the same job while an upload is in progress
        # returns the existing upload (works from another tab or after a reload).
        rows = await asyncio.to_thread(self._c.video_repo.list_for_job, job_id)
        for row in rows:
            if (
                str(row.get("jobId") or "") == job_id
                and row.get("stagingBlob")
                and row.get("status") == STATUS_UPLOADING
                and row.get("displayName") == file_name
                and int(row.get("sizeBytes") or 0) == size_bytes
                and not self._expired(row)
            ):
                return await self._started(row, resumed=True)

        # Quota: bytes this user already has in unfinished uploads.
        if owned_job_ids is not None:
            in_progress = await asyncio.to_thread(self._c.video_repo.list_in_progress)
            pending = sum(
                int(r.get("sizeBytes") or 0) for r in in_progress
                if r.get("stagingBlob") and r.get("status") == STATUS_UPLOADING
                and str(r.get("jobId") or "") in owned_job_ids and not self._expired(r)
            )
            if pending + size_bytes > t.upload_max_pending_bytes:
                raise UploadError("upload.quota_exceeded", 429)

        video_id = f"{uuid.uuid4().hex}{extension}"
        entity = entities.video_to_entity(
            video_id, size_bytes=size_bytes, width=None, height=None, fps=None, frame_count=None,
            uploaded_at=_iso(_now()), job_ids=[job_id], job_id=job_id, status=STATUS_UPLOADING,
        )
        # The display name is metadata only; the blob name never contains user input.
        entity.update({
            "stagingBlob": self.staging_key(job_id, video_id),
            "displayName": os.path.basename(file_name)[:200],
            "expiresAt": _iso(_now() + timedelta(hours=t.upload_max_hours)),
        })
        await asyncio.to_thread(self._c.video_repo.upsert, entity)
        await self._c.cache.delete("video:list")
        return await self._started(entity, resumed=False)

    @staticmethod
    def _expired(row: dict[str, Any]) -> bool:
        raw = row.get("expiresAt")
        if not raw:
            return False
        try:
            return datetime.fromisoformat(str(raw)) < _now()
        except ValueError:
            return False

    async def _started(self, row: dict[str, Any], *, resumed: bool) -> dict[str, Any]:
        t = get_tunables()
        video_id = str(row["RowKey"])
        return {
            "uploadId": video_id,
            "expiresAt": _iso(self._expiry()),
            "blockSizeBytes": t.upload_block_size_bytes,
            "maxConcurrency": t.upload_max_concurrency,
            "sizeBytes": int(row.get("sizeBytes") or 0),
            "resumed": resumed,
        }

    async def renew(self, job_id: str, video_id: str) -> dict[str, Any]:
        row = await self._owned_row(job_id, video_id)
        if row.get("status") != STATUS_UPLOADING or self._expired(row):
            raise UploadError("upload.expired", 409)
        return await self._started(row, resumed=True)

    async def stored_blocks(self, job_id: str, video_id: str) -> list[int]:
        """Indexes of the blocks already staged (uncommitted), for resume."""
        row = await self._owned_row(job_id, video_id)
        if row.get("status") != STATUS_UPLOADING:
            return []
        blocks = await asyncio.to_thread(
            self._blob.get_stored_blocks, self._staging_container, self.staging_key(job_id, video_id)
        )
        indexes = []
        for name, _size in blocks:
            try:
                value = int(base64.b64decode(name).decode("ascii"))
            except (ValueError, UnicodeDecodeError):
                continue
            if value >= 0:
                indexes.append(value)
        return sorted(indexes)

    async def stage_block(self, job_id: str, video_id: str, index: int, data: BinaryIO, size: int) -> None:
        """Store one block of the upload (the browser's bytes, streamed)."""
        row = await self._owned_row(job_id, video_id)
        if row.get("status") != STATUS_UPLOADING or self._expired(row):
            raise UploadError("upload.expired", 409)
        t = get_tunables()
        if index < 0 or index >= -(-int(row.get("sizeBytes") or 0) // t.upload_block_size_bytes):
            raise UploadError("upload.bad_block", 400)
        if size > t.upload_block_size_bytes:
            raise UploadError("upload.bad_block", 413)
        await asyncio.to_thread(
            self._blob.stage_block,
            self._staging_container,
            self.staging_key(job_id, video_id),
            base64.b64encode(f"{index:06d}".encode("ascii")).decode("ascii"),
            data,
            size,
        )

    async def commit_blocks(self, job_id: str, video_id: str, content_type: str | None) -> None:
        """Commit the staged blocks so the staging blob exists (the complete step verifies it).

        A block the browser never sent makes the commit fail; the caller maps
        that onto ``upload.size_mismatch`` (the upload is incomplete).
        """
        row = await self._owned_row(job_id, video_id)
        if row.get("status") != STATUS_UPLOADING:
            return
        t = get_tunables()
        declared = int(row.get("sizeBytes") or 0)
        block_ids = [
            base64.b64encode(f"{i:06d}".encode("ascii")).decode("ascii")
            for i in range(-(-declared // t.upload_block_size_bytes))
        ]
        try:
            await asyncio.to_thread(
                self._blob.commit_block_list, self._staging_container, self.staging_key(job_id, video_id),
                block_ids, content_type,
            )
        except (FileNotFoundError, BlobStorageError) as exc:
            # A block the browser never sent (or a store failure): the upload
            # is incomplete, the staged blocks are cleaned up by the caller.
            logger.warning("Committing the blocks of %s/%s failed", job_id, video_id, exc_info=True)
            raise UploadError("upload.size_mismatch", 409) from exc

    async def status(self, job_id: str, video_id: str) -> dict[str, Any]:
        return self._view(await self._owned_row(job_id, video_id))

    async def cancel(self, job_id: str, video_id: str) -> None:
        row = await self._owned_row(job_id, video_id)
        if row.get("status") == STATUS_READY:
            raise UploadError("upload.already_complete", 409)
        await self._discard(job_id, video_id)

    async def _discard(self, job_id: str, video_id: str, *, keep_row: bool = False) -> None:
        for container, key in (
            (self._staging_container, self.staging_key(job_id, video_id)),
            (self._video_container, keys.video_key(job_id, video_id)),
            (self._video_container, keys.frame_table_key(job_id, video_id)),
            (self._video_container, keys.playback_copy_key(job_id, video_id)),
        ):
            try:
                await asyncio.to_thread(self._blob.delete, container, key)
            except Exception:  # noqa: BLE001 - lifecycle rules clean up the rest
                logger.warning("Could not delete %s/%s", container, key, exc_info=True)
        if not keep_row:
            await asyncio.to_thread(self._c.video_repo.delete, video_id)
        await self._c.cache.delete("video:list")

    async def complete(self, job_id: str, video_id: str, content_type: str | None = None) -> dict[str, Any]:
        runs = self._c.services.get("runs")
        if runs is None:
            raise UploadError("upload.processing_unavailable", 503)
        row = await self._owned_row(job_id, video_id)
        if row.get("status") != STATUS_UPLOADING:
            return self._view(row)  # idempotent: already probing / ready
        declared = int(row.get("sizeBytes") or 0)
        staging_key = self.staging_key(job_id, video_id)

        # The block list is committed server-side: the browser staged the
        # blocks, the API makes the blob exist, then verifies the size.
        try:
            await self.commit_blocks(job_id, video_id, content_type)
        except UploadError as exc:
            await self._reject(row, exc.code)
            raise

        props = await asyncio.to_thread(self._blob.get_properties, self._staging_container, staging_key)
        if props is None or props["size"] != declared:
            await self._reject(row, "upload.size_mismatch")
            raise UploadError("upload.size_mismatch", 409)

        # Copy-on-complete: the canonical blob is never writable through any
        # upload link, so what the probe validates is what every consumer reads.
        canonical = keys.video_key(job_id, video_id)
        await asyncio.to_thread(
            self._blob.copy, self._staging_container, staging_key, self._video_container, canonical
        )
        pinned = await asyncio.to_thread(self._blob.get_properties, self._video_container, canonical)
        await asyncio.to_thread(self._blob.delete, self._staging_container, staging_key)

        row = {**row, "status": STATUS_PROBING, "etag": (pinned or {}).get("etag", ""),
               "blobEtag": (pinned or {}).get("etag", "")}
        await asyncio.to_thread(self._c.video_repo.upsert, row)

        job = await self._c.services["job"].get_job(job_id)
        t = get_tunables()
        await runs.start_run(
            job_id, JobKind.MEDIA_PROBE, job.user_id if job else 0,
            {
                "job_id": job_id, "video_id": video_id, "video_container": self._video_container,
                "video_key": canonical, "etag": row["etag"], "size_bytes": declared,
                "limits": {
                    "codecs": list(t.media_allowed_codecs), "containers": list(t.media_allowed_containers),
                    "max_duration_seconds": t.media_max_duration_seconds,
                    "max_dimension": t.media_max_dimension, "max_frames": t.media_max_frames,
                    "timeout_seconds": t.media_probe_timeout_seconds,
                },
            },
            attempt_id=f"probe-{video_id.split('.')[0]}",
        )
        return self._view(row)

    async def _reject(self, row: dict[str, Any], code: str) -> None:
        job_id, video_id = str(row["jobId"]), str(row["RowKey"])
        audit("upload.rejected", job=job_id, video=video_id, reason=code)
        await self._discard(job_id, video_id, keep_row=True)
        await asyncio.to_thread(
            self._c.video_repo.upsert, {**row, "status": STATUS_REJECTED, "reasonCode": code}
        )

    # -- probe results (called by the run listener) ------------------------------

    def register_run_listener(self) -> None:
        runs = self._c.services.get("runs")
        if runs is not None:
            runs.add_listener(JobKind.MEDIA_PROBE, _ProbeListener(self))
            PlaybackService(self._c).register_run_listener()

    async def on_probe_completed(self, run) -> None:
        if run.attempt_id.startswith(REFRESH_ATTEMPT_PREFIX):
            # Not an upload: only the frame table and the probe's facts of the job's current video change.
            await FrameTableService(self._c).apply_refresh(run)
            return
        video_id = str(run.result.get("video_id") or "")
        job_id = run.job_id
        row = await self._row(video_id)
        if row is None:
            return
        meta = run.result
        job_service = self._c.services["job"]
        job = await job_service.get_job(job_id)
        if job is None:
            await self._discard(job_id, video_id)
            return

        old_video = keys.normalize_video_id(job.video_file)
        if old_video and old_video != video_id:
            # Results of trying a model on the video being replaced go first, as the delete does: when they cannot be removed the
            # replacement is refused and the job keeps its video.
            try:
                from occiplab_api.services.prediction_service import service_for as prediction_service_for

                leftover = await prediction_service_for(self._c).remove_for_source(job_id)
            except Exception:  # noqa: BLE001
                leftover = [job_id]
            if leftover:
                logger.warning("Predictions on the video of job %s could not be removed; the replacement is refused", job_id)
                await self._reject(row, "upload.predictions_not_removed")
                return
        job.video_file = video_id
        await job_service.persist(job)
        if old_video and old_video != video_id and re.fullmatch(r"[A-Za-z0-9._-]{1,255}", old_video):
            # The old video's playback copy is stale (Q22): cancel it so it does not keep a worker busy
            # for a video that is no longer the job's. Cooperative (force=False): the worker confirms at
            # its next checkpoint, and a queued copy never starts. The new video's copy is decided below.
            await PlaybackService(self._c).cancel_active(job_id, keep_video_id=video_id)
            # Results of trying a model on the replaced video are no longer of this job's video: stop and remove them.
            try:
                from occiplab_api.services.prediction_service import service_for as prediction_service_for

                await prediction_service_for(self._c).remove_for_source(job_id)
            except Exception:  # noqa: BLE001 - cleanup only; a read of such a result finds another video and answers 404
                logger.warning("Could not remove the predictions on the replaced video of job %s", job_id, exc_info=True)
            try:
                await asyncio.to_thread(
                    self._blob.move, self._video_container,
                    keys.video_key(job_id, old_video), keys.removed_video_key(job_id, old_video),
                )
                await asyncio.to_thread(
                    self._blob.delete, self._video_container, keys.thumbnail_key(job_id, old_video)
                )
                await asyncio.to_thread(
                    self._blob.delete, self._video_container, keys.scrub_key(job_id, old_video)
                )
                await asyncio.to_thread(
                    self._blob.delete, self._video_container, keys.frame_table_key(job_id, old_video)
                )
                await asyncio.to_thread(
                    self._blob.delete, self._video_container, keys.playback_copy_key(job_id, old_video)
                )
            except Exception:  # noqa: BLE001 - cleanup only
                logger.warning("Could not retire previous video %s for job %s", old_video, job_id, exc_info=True)
            # The replaced video's row keeps its facts but no playback state: the new video is a new
            # row, and nothing may carry the old copy's "ready" over to it.
            old_row = await self._row(old_video)
            if old_row is not None:
                entity = {**old_row, "playbackState": "none", "playbackKey": "", "playbackEtag": "", "playbackReason": ""}
                entity.pop("etag", None)
                await asyncio.to_thread(self._c.video_repo.upsert, entity)

        ready = entities.video_to_entity(
            video_id, size_bytes=int(meta.get("sizeBytes") or row.get("sizeBytes") or 0),
            width=meta.get("width"), height=meta.get("height"), fps=meta.get("fps"),
            frame_count=meta.get("frameCount"), uploaded_at=row.get("uploadedAt") or _iso(_now()),
            job_ids=[job_id], job_id=job_id, status=STATUS_READY,
        )
        ready.update({
            "displayName": row.get("displayName"), "etag": meta.get("etag") or row.get("etag", ""),
            # The blob's version the probe checked. Kept apart from "etag": reading a row replaces
            # "etag" with the table row's own concurrency tag, which is a different thing.
            "blobEtag": meta.get("etag") or row.get("blobEtag", ""),
            "durationSeconds": meta.get("durationSeconds"), "codec": meta.get("codec"),
            "container": meta.get("container"), "stagingBlob": row.get("stagingBlob"),
            # How the timeline preview sprite is laid out ("" when the video has none).
            "scrub": json.dumps(meta["scrub"], separators=(",", ":")) if isinstance(meta.get("scrub"), dict) else "",
        })
        ready.update(probe_columns(meta, job_id, video_id))
        await asyncio.to_thread(self._c.video_repo.upsert, ready)
        await self._c.cache.delete("video:list")
        await self._publish(job, video_id, "upload.ready", "Video ready.", "info", STATUS_READY)
        await self._notify_outcome(job, video_id, completed=True)
        # The probe's facts are on the row now: decide the playback copy (refresh runs decide in apply_refresh).
        await PlaybackService(self._c).decide(job_id, video_id)

    async def on_probe_failed(self, run, *, cancelled: bool = False) -> None:
        if run.attempt_id.startswith(REFRESH_ATTEMPT_PREFIX):
            # The video passed its check long ago: a failed refresh never rejects or removes it.
            await FrameTableService(self._c).refresh_failed(run)
            return
        video_id = run.attempt_id.removeprefix("probe-")
        row = await self._find_by_prefix(run.job_id, video_id)
        if row is None:
            return
        code = (run.error or "").split(":")[0]
        code = code if code in REASONS else "upload.probe_failed"
        await self._reject(row, code)
        job = await self._c.services["job"].get_job(run.job_id)
        if job is not None:
            await self._publish(job, str(row["RowKey"]), "upload.rejected", REASONS[code], "warning", STATUS_REJECTED)
            if not cancelled:
                # A cancelled probe tells nobody: the person asked for it.
                await self._notify_outcome(job, str(row["RowKey"]), completed=False, body=REASONS[code])

    async def _find_by_prefix(self, job_id: str, stem: str) -> dict[str, Any] | None:
        for row in await asyncio.to_thread(self._c.video_repo.list_for_job, job_id):
            if str(row["RowKey"]).startswith(stem):
                return row
        return None

    async def _publish(self, job, video_id: str, event: str, message: str, level: str, status: str) -> None:
        events = self._c.events
        if events is None:
            return
        await events.publish(job.user_id or None, {
            "jobId": job.job_id, "scope": "upload", "type": "log", "level": level, "event": event,
            "message": message, "data": {"uploadId": video_id, "uploadStatus": status},
        })

    async def _notify_outcome(self, job, video_id: str, *, completed: bool, body: str = "") -> None:
        """One notification for the job's owner when the video check ends. Best effort: a notification
        failure never fails the probe handling, so everything is wrapped and nothing is raised."""
        try:
            notifications = self._c.services.get("notifications")
            if notifications is None:
                return
            jobs = self._c.services["job"]
            await jobs.ensure_names([job])
            name = jobs.display_name(job) or job.job_id
            if completed:
                await notifications.notify(
                    job.user_id, type="upload.completed", level="success",
                    title=f"Video ready: {name}", body="",
                    source={"jobId": job.job_id}, dedupe_key=f"upload:{video_id}",
                )
            else:
                await notifications.notify(
                    job.user_id, type="upload.failed", level="error",
                    title=f"Video refused: {name}", body=body,
                    source={"jobId": job.job_id}, dedupe_key=f"upload:{video_id}",
                )
        except Exception:  # noqa: BLE001 - a notification failure must never fail the probe handling
            logger.warning("Could not notify the owner of job %s about the video check", job.job_id, exc_info=True)


class _ProbeListener:
    def __init__(self, service: VideoUploadService) -> None:
        self._service = service

    async def on_completed(self, run) -> None:
        await self._service.on_probe_completed(run)

    async def on_failed(self, run) -> None:
        await self._service.on_probe_failed(run)

    async def on_cancelled(self, run) -> None:
        await self._service.on_probe_failed(run, cancelled=True)
