"""Short-lived read links for a job's media (plan 07 §4.4).

Browsers cannot send a bearer token with an ``<img>`` or ``<video>`` request, so
media is handed out as signed links to storage instead of being proxied through
the API. A link covers one blob, is read-only and expires (15 minutes by default).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Iterable

from foundry_api.blob import keys as blob_keys
from foundry_api.blob.client import BlobStorageError

logger = logging.getLogger(__name__)


async def media_links(container, items: Iterable[tuple[str, str]], kind: str) -> dict[str, str | None]:
    """``{job_id: link}`` for the given ``(job_id, video_file)`` pairs.

    ``kind`` is ``"video"`` or ``"thumbnail"``. Items without a video map to
    ``None``; when storage is unavailable every link is ``None`` (callers fall
    back to asking for a link on demand).
    """
    pairs = [(job_id, video_file) for job_id, video_file in items if video_file]
    result: dict[str, str | None] = {job_id: None for job_id, _ in items}
    blob = container.blob_client
    if blob is None or not pairs:
        return result
    bucket = container.settings.blob.video_container

    def sign() -> dict[str, str]:
        links: dict[str, str] = {}
        for job_id, video_file in pairs:
            key = (
                blob_keys.video_key(job_id, video_file)
                if kind == "video"
                else blob_keys.thumbnail_key(job_id, video_file)
            )
            links[job_id] = blob.generate_download_sas(bucket, key)
        return links

    try:
        result.update(await asyncio.to_thread(sign))
    except BlobStorageError:
        logger.warning("Could not sign %s links; clients will ask for them on demand", kind)
    return result
