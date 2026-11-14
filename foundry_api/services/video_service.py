"""VideoService: uploaded media metadata (the ``videos`` table) + blob lifecycle.

Uploaded video *bytes* live in the ``videos`` blob container (presigned
direct-to-blob upload, plan §4.1). The ``videos`` table holds metadata and the
upload lifecycle status. The browser PUTs the file straight to blob (CORS);
the API never proxies the bytes. ``GET /uploads/{video_id}`` (in ``main.py``)
streams the blob back with HTTP Range support.

The legacy in-memory ``frames_storage`` list is long gone; the video files
were never the source of truth — the table + blob are.
"""

from __future__ import annotations

import asyncio
import logging
import math
import mimetypes
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2

from foundry_api.config.tunables import get_tunables
from foundry_api.blob import keys
from foundry_api.blob.client import BlobStorageError
from foundry_api.config.container import Container
from foundry_api.storage import entities

_JOB_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_video_metadata(file_path: str) -> dict[str, Any] | None:
    capture = cv2.VideoCapture(file_path)
    try:
        if not capture.isOpened():
            return None
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not math.isfinite(fps) or fps <= 0 or frame_count <= 0 or width <= 0 or height <= 0:
            return None
        return {"fps": fps, "frame_count": frame_count, "width": width, "height": height}
    finally:
        capture.release()


# Max pixel width for a job-card thumbnail; wider first frames are downscaled.
_THUMBNAIL_MAX_WIDTH = get_tunables().thumbnail_max_width
_THUMBNAIL_JPEG_QUALITY = get_tunables().thumbnail_jpeg_quality


def _extract_first_frame_jpeg(file_path: str) -> bytes | None:
    """Encode the video's first frame as JPEG bytes (card thumbnail).

    Returns ``None`` when no frame can be decoded — the thumbnail is a
    cosmetic artifact and callers treat failure as non-fatal.
    """
    capture = cv2.VideoCapture(file_path)
    try:
        if not capture.isOpened():
            return None
        ok, frame = capture.read()
        if not ok or frame is None:
            return None
        height, width = frame.shape[:2]
        if width > _THUMBNAIL_MAX_WIDTH:
            scale = _THUMBNAIL_MAX_WIDTH / width
            frame = cv2.resize(frame, (_THUMBNAIL_MAX_WIDTH, max(1, int(height * scale))))
        encoded, buffer = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), _THUMBNAIL_JPEG_QUALITY]
        )
        if not encoded:
            return None
        return buffer.tobytes()
    finally:
        capture.release()


class VideoService:
    def __init__(self, container: Container) -> None:
        self._c = container

    # -- blob accessors -----------------------------------------------------

    @property
    def _blob(self):
        if self._c.blob_client is None:
            raise BlobStorageError("blob client is not configured")
        return self._c.blob_client

    @property
    def _staging(self):
        if self._c.staging is None:
            raise BlobStorageError("staging area is not configured")
        return self._c.staging

    @property
    def _video_container(self) -> str:
        return self._c.settings.blob.video_container

    # -- queries ------------------------------------------------------------

    @staticmethod
    def video_list_cache_key() -> str:
        return "video:list"

    async def list_videos(self) -> list[dict[str, Any]]:
        """List uploaded videos (read-through the Stage 2 cache, plan §5.1)."""
        key = self.video_list_cache_key()
        cached = await self._c.cache.get_json(key)
        if cached is not None:
            return cached
        entities_list = await asyncio.to_thread(self._c.video_repo.list)
        value = [entities.video_from_entity(e) for e in entities_list]
        await self._c.cache.set_json(key, value, self._c.settings.cache.default_ttl_seconds)
        return value

    def backfill_thumbnail(self, key: str) -> bool:
        """Generate a missing first-frame thumbnail for a legacy job (one-time).

        Jobs uploaded before thumbnails existed have no ``{job_id}/{video_file}.jpg``
        blob. When a thumbnail request misses but the sibling video exists, stage
        the video, encode frame 0, and upload the JPEG so the next request hits.
        Returns True when a thumbnail was generated and is now servable.
        """
        if not key.endswith(".jpg") or key.count("/") != 1:
            return False
        try:
            video_key = key[: -len(".jpg")]
            if self._blob.get_size(self._video_container, video_key) is None:
                return False
            job_id, thumb_file = key.rsplit("/", 1)
            video_file = thumb_file[: -len(".jpg")]
            local_path = self._staging.stage_video(job_id, video_file)
            try:
                jpeg = _extract_first_frame_jpeg(str(local_path))
            finally:
                self._staging.unstage_video(job_id, video_file)
            if jpeg is None:
                return False
            self._blob.upload_bytes(
                jpeg, self._video_container, key, content_type="image/jpeg"
            )
            return True
        except Exception:
            # Backfill is best-effort — any failure falls through to the 404.
            logger.exception("Thumbnail backfill failed for %s", key)
            return False

    def get_metadata(self, job_id: str, video_file: str) -> dict[str, Any] | None:
        """Read a job's video metadata by staging it locally and decoding with cv2.

        The video blob lives at ``videos/{job_id}/{video_file}``. The staged
        copy is kept (tracking dispatch needs it immediately). Returns ``None``
        when the blob is missing or unreadable.
        """
        safe_file = Path(video_file).name
        if safe_file != video_file or video_file in ("", ".", ".."):
            raise ValueError("Invalid video file")
        if not _JOB_ID_PATTERN.fullmatch(job_id):
            raise ValueError("Invalid job id")
        try:
            local_path = self._staging.stage_video(job_id, video_file)
        except FileNotFoundError:
            return None
        return _read_video_metadata(str(local_path))

    # -- presigned upload lifecycle -----------------------------------------

    def _unique_video_id(self, filename: str) -> str:
        """Mint a collision-safe GUID filename for a job's video.

        The GUID is the ``videos`` RowKey and the blob key suffix
        (``videos/{job_id}/{guid}``). The original upload filename is display
        metadata only — it never appears in the key. A fresh GUID is unique by
        construction, so no collision suffixing is needed.
        """
        extension = os.path.splitext(filename)[1] or ".mp4"
        return f"{uuid.uuid4().hex}{extension}"

    def _purge_stale_upload_rows(self, job_id: str) -> None:
        """Delete this job's abandoned upload rows (no backing blob).

        An interrupted presigned upload (browser closed, network drop, or a
        failed ``complete``) leaves a ``status=uploading`` row with no blob.
        Purging the job's blob-less rows keeps the ``videos`` table clean. A
        row is only deleted when its blob is actually missing, so a real,
        completed upload (blob present) is never touched — even if its status
        is ``uploading`` because a ``complete`` is still in flight.
        """
        try:
            rows = self._c.video_repo.list()
        except Exception:
            logger.exception("Could not inspect abandoned upload rows for job %s", job_id)
            return
        for row in rows:
            if row.get("jobId") != job_id:
                continue
            row_key = row.get("RowKey")
            if not isinstance(row_key, str) or not row_key:
                logger.warning("Skipping malformed upload row for job %s", job_id)
                continue
            if row.get("stagingBlob"):
                continue  # a block upload in progress (its blob is in the staging container)
            try:
                if self._blob.get_size(self._video_container, keys.video_key(job_id, row_key)) is not None:
                    continue  # a real upload — keep it
                self._blob.delete(self._video_container, keys.video_key(job_id, row_key))
                self._c.video_repo.delete(row_key)
            except Exception:
                logger.exception("Could not clean abandoned upload %s for job %s", row_key, job_id)
                continue

    async def create_upload_session(
        self,
        filename: str,
        size_bytes: int,
        job_id: str,
        content_type: str | None = None,
    ) -> dict[str, Any]:
        """Mint a GUID video file, record an ``uploading`` row, return a PUT URL.

        The browser uploads the file body straight to the returned URL (CORS);
        the API is out of the file-transfer path. The blob lands at
        ``videos/{job_id}/{guid}``. An existing active video remains available
        until ``complete_upload`` verifies the replacement, then it is moved
        under ``videos/{job_id}/removed/``. The row is created up front
        (status=uploading) so completion can verify against it.
        """
        if not filename:
            raise ValueError("Invalid filename")
        if not job_id:
            raise ValueError("job_id is required")
        if not _JOB_ID_PATTERN.fullmatch(job_id):
            raise ValueError("Invalid job id")
        if size_bytes <= 0:
            raise ValueError("Video file must not be empty")
        job = await self._c.services["job"].get_job(job_id)
        if job is None:
            raise ValueError("Job must be persisted before video upload")
        # Reclaim this job's abandoned uploads (see the helper).
        await asyncio.to_thread(self._purge_stale_upload_rows, job_id)
        video_file = self._unique_video_id(filename)

        entity = entities.video_to_entity(
            video_file,
            size_bytes=size_bytes,
            width=None,
            height=None,
            fps=None,
            frame_count=None,
            uploaded_at=_now_iso(),
            job_ids=[job_id],
            job_id=job_id,
            status="uploading",
        )
        await asyncio.to_thread(self._c.video_repo.upsert, entity)
        # Write-through invalidation (plan §5.3) — TTL is the backstop.
        await self._c.cache.delete(self.video_list_cache_key())
        try:
            # The browser writes into the staging container, never the canonical
            # one: the file is copied over only after its size is checked, so
            # the upload link cannot be used to change a video after validation.
            upload_url = await asyncio.to_thread(
                self._blob.generate_upload_sas,
                get_tunables().uploads_staging_container,
                f"{job_id}/{video_file}",
            )
        except BlobStorageError:
            await asyncio.to_thread(self._c.video_repo.delete, video_file)
            raise
        extension = os.path.splitext(filename)[1].lower()
        content_type = mimetypes.types_map.get(extension, "application/octet-stream")
        return {
            "videoId": video_file,
            "jobId": job_id,
            "uploadUrl": upload_url,
            "contentType": content_type,
            "sizeBytes": size_bytes,
        }

    async def complete_upload(self, video_id: str, size_bytes: int | None = None) -> dict[str, Any]:
        """Verify the presigned upload landed, read metadata, mark the row ready.

        Verifies the blob exists at ``videos/{job_id}/{video_id}`` (and its size
        when the client reports one), stages the video locally, reads metadata
        with cv2, and updates the ``videos`` row to ``ready``. On a missing blob
        the row is deleted and a ``FileNotFoundError`` is raised (route -> 404).
        """
        vid = keys.normalize_video_id(video_id)
        entity = self._c.video_repo.get(vid)
        if entity is None:
            raise KeyError("video")
        job_id = str(entity.get("jobId", "") or "")
        if not job_id:
            raise KeyError("video")

        blob_key = keys.video_key(job_id, vid)
        # Copy out of the staging container first (the link only reaches staging),
        # then everything below checks bytes nobody can write to any more.
        staging_container = get_tunables().uploads_staging_container
        staging_key = f"{job_id}/{vid}"
        staged_size = await asyncio.to_thread(self._blob.get_size, staging_container, staging_key)
        if staged_size is not None:
            expected = int(entity.get("sizeBytes") or 0)
            if staged_size != expected or (size_bytes is not None and staged_size != size_bytes):
                await asyncio.to_thread(self._blob.delete, staging_container, staging_key)
                await asyncio.to_thread(self._c.video_repo.delete, vid)
                raise ValueError(
                    f"uploaded size {staged_size} does not match expected size {expected}"
                )
            await asyncio.to_thread(
                self._blob.copy, staging_container, staging_key, self._video_container, blob_key
            )
            await asyncio.to_thread(self._blob.delete, staging_container, staging_key)
        blob_size = await asyncio.to_thread(self._blob.get_size, self._video_container, blob_key)
        if blob_size is None:
            # The browser PUT never landed — drop the uploading row.
            await asyncio.to_thread(self._c.video_repo.delete, vid)
            raise FileNotFoundError("video not uploaded")
        expected_size = int(entity.get("sizeBytes") or 0)
        if blob_size != expected_size or (
            size_bytes is not None and blob_size != size_bytes
        ):
            await asyncio.to_thread(
                self._blob.delete, self._video_container, blob_key
            )
            self._staging.unstage_video(job_id, vid)
            await asyncio.to_thread(self._c.video_repo.delete, vid)
            raise ValueError(
                f"uploaded size {blob_size} does not match expected size {expected_size}"
            )

        # Stage locally for cv2/GPU consumers; Blob remains the durable source.
        local_path = await asyncio.to_thread(self._staging.stage_video, job_id, vid)
        metadata = await asyncio.to_thread(_read_video_metadata, str(local_path))
        if metadata is None:
            await asyncio.to_thread(
                self._blob.delete, self._video_container, blob_key
            )
            self._staging.unstage_video(job_id, vid)
            await asyncio.to_thread(self._c.video_repo.delete, vid)
            raise ValueError("Uploaded file is not a readable video")

        video = entities.video_from_entity(entity)
        job_service = self._c.services["job"]
        job = await job_service.get_job(job_id)
        if job is None:
            await asyncio.to_thread(
                self._blob.delete, self._video_container, blob_key
            )
            self._staging.unstage_video(job_id, vid)
            await asyncio.to_thread(self._c.video_repo.delete, vid)
            raise KeyError("job")

        # First-frame thumbnail for job cards (best-effort — a cosmetic
        # artifact must never fail the upload).
        try:
            jpeg = await asyncio.to_thread(_extract_first_frame_jpeg, str(local_path))
            if jpeg is not None:
                await asyncio.to_thread(
                    self._blob.upload_bytes,
                    jpeg,
                    self._video_container,
                    keys.thumbnail_key(job_id, vid),
                    "image/jpeg",
                )
        except Exception:
            logger.exception("Could not generate thumbnail for job %s video %s", job_id, vid)

        old_video_file = keys.normalize_video_id(job.video_file)
        job.video_file = vid
        await job_service.persist(job)
        if (
            old_video_file
            and old_video_file != vid
            and re.fullmatch(r"[A-Za-z0-9._-]{1,255}", old_video_file)
        ):
            await asyncio.to_thread(
                self._blob.move,
                self._video_container,
                keys.video_key(job_id, old_video_file),
                keys.removed_video_key(job_id, old_video_file),
            )
            try:
                await asyncio.to_thread(
                    self._blob.delete,
                    self._video_container,
                    keys.thumbnail_key(job_id, old_video_file),
                )
            except Exception:
                logger.warning(
                    "Could not delete stale thumbnail for job %s video %s",
                    job_id,
                    old_video_file,
                )

        new_entity = entities.video_to_entity(
            vid,
            size_bytes=blob_size,
            width=metadata["width"],
            height=metadata["height"],
            fps=metadata["fps"],
            frame_count=metadata["frame_count"],
            uploaded_at=video.get("uploadedAt") or _now_iso(),
            job_ids=video.get("jobIds") or [job_id],
            job_id=job_id,
            status="ready",
        )
        try:
            await asyncio.to_thread(self._c.video_repo.upsert, new_entity)
        except Exception:
            logger.exception("Could not persist completed upload metadata for job %s", job_id)
            await asyncio.to_thread(self._blob.delete, self._video_container, blob_key)
            self._staging.unstage_video(job_id, vid)
            await asyncio.to_thread(self._c.video_repo.delete, vid)
            raise
        await self._c.cache.delete(self.video_list_cache_key())

        return {
            "id": vid,
            "jobId": job_id,
            "fileName": vid,
            "width": metadata["width"],
            "height": metadata["height"],
            "fps": metadata["fps"],
            "frame_count": metadata["frame_count"],
        }

    async def delete_video(self, filename: str) -> list[str]:
        """Delete a video blob + its ``videos`` row + staged copy.

        The blob's location is derived from the row's ``jobId``: a job-anchored
        video lives at ``videos/{job_id}/{vid}``, a legacy (job-less) one at the
        top level ``videos/{vid}``. Returns a list of orphaned artifacts (blob
        keys that failed to delete) so the caller reports partial cleanup
        honestly (finding 1.5).
        """
        vid = keys.normalize_video_id(filename)
        entity = self._c.video_repo.get(vid)
        job_id = str(entity.get("jobId", "") or "") if entity else ""
        if job_id:
            blob_key = keys.video_key(job_id, vid)
        else:
            blob_key = keys.legacy_video_key(vid)
        orphaned: list[str] = []
        try:
            await asyncio.to_thread(self._blob.delete, self._video_container, blob_key)
        except BlobStorageError as exc:
            orphaned.append(blob_key)
            import logging

            logging.getLogger(__name__).warning(
                "Failed to delete video blob %s: %s", blob_key, exc
            )
        await asyncio.to_thread(self._c.video_repo.delete, vid)
        if job_id:
            self._staging.unstage_video(job_id, vid)
        else:
            self._staging.unstage_video_legacy(vid)
        await self._c.cache.delete(self.video_list_cache_key())
        return orphaned


__all__ = ["VideoService"]
