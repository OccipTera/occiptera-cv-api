"""VideoService: uploaded media metadata (the ``videos`` table) + blob lifecycle.

Uploaded video *bytes* live in the ``videos`` blob container. Browsers upload
straight to blob storage in blocks and a media worker checks the result
(``VideoUploadService``); the API never proxies or decodes media. This
service lists videos, answers metadata questions from the row the media check
wrote, and deletes a video with everything that belongs to it.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

from cvf_core.blob import keys
from cvf_core.blob.client import BlobStorageError
from occiplab_api.config.container import Container
from occiplab_api.storage import entities

_JOB_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
logger = logging.getLogger(__name__)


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
    def _video_repo(self):
        if self._c.video_repo is None:
            raise BlobStorageError("video repository is not configured")
        return self._c.video_repo

    @property
    def _video_container(self) -> str:
        return self._c.settings.blob.video_container

    # -- queries ------------------------------------------------------------

    @staticmethod
    def video_list_cache_key() -> str:
        return "video:list"

    async def list_videos(self) -> list[dict[str, Any]]:
        """List uploaded videos (read-through the Stage 2 cache)."""
        key = self.video_list_cache_key()
        cached = await self._c.cache.get_json(key)
        if cached is not None:
            return cached
        entities_list = await asyncio.to_thread(self._video_repo.list)
        value = [entities.video_from_entity(e) for e in entities_list]
        await self._c.cache.set_json(key, value, self._c.settings.cache.default_ttl_seconds)
        return value

    def get_metadata(self, job_id: str, video_file: str) -> dict[str, Any] | None:
        """The stored facts about a job's video (from the media check), or None.

        Nothing is downloaded or decoded here: ``fps``, ``frame_count``, ``width``
        and ``height`` were measured by the media worker when the upload finished.
        """
        if video_file in ("", ".", "..") or "/" in video_file or "\\" in video_file:
            raise ValueError("Invalid video file")
        if not _JOB_ID_PATTERN.fullmatch(job_id):
            raise ValueError("Invalid job id")
        row = self._video_repo.get(keys.normalize_video_id(video_file))
        if row is None or str(row.get("jobId") or "") != job_id:
            return None
        fps, frames = row.get("fps"), row.get("frameCount")
        width, height = row.get("width"), row.get("height")
        if not (fps and frames and width and height):
            return None
        return {
            "fps": float(fps), "frame_count": int(frames), "width": int(width), "height": int(height),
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
        entity = self._video_repo.get(vid)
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
        if job_id:
            for key in (keys.frame_table_key(job_id, vid), keys.playback_copy_key(job_id, vid)):
                try:
                    await asyncio.to_thread(self._blob.delete, self._video_container, key)
                except BlobStorageError as exc:
                    orphaned.append(key)
                    import logging

                    logging.getLogger(__name__).warning("Failed to delete video artifact %s: %s", key, exc)
        await asyncio.to_thread(self._video_repo.delete, vid)
        if job_id:
            self._staging.unstage_video(job_id, vid)
        else:
            self._staging.unstage_video_legacy(vid)
        await self._c.cache.delete(self.video_list_cache_key())
        return orphaned


__all__ = ["VideoService"]
