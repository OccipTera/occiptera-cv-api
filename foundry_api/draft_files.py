"""Files of the draft dataset that belong to one object."""

from __future__ import annotations

import logging
import re

from foundry_api.blob import keys

logger = logging.getLogger(__name__)


def remove_object_masks(blob_client, container: str, job_id: str, object_id: int) -> int:
    """Delete ``masks/{frame}_obj{object_id}.png`` of one object. Best effort: returns how many blobs went.

    Blocking (storage calls); run it in a worker thread. A store hiccup is logged and leaves the rest for the next try,
    because the publish step builds a version only from objects that still exist, so a leftover mask cannot reach a version.
    """
    if blob_client is None:
        return 0
    pattern = re.compile(rf"^masks/\d{{6}}_obj{int(object_id)}\.png$")
    prefix = keys.dataset_key(job_id, "masks/")
    removed = 0
    try:
        for blob in blob_client.list_blobs(container, prefix):
            name = blob["name"]
            if pattern.match(name[len(keys.dataset_prefix(job_id)):]):
                blob_client.delete(container, name)
                removed += 1
    except Exception:  # noqa: BLE001 - cleanup must not fail the save that asked for it
        logger.warning("Could not remove the masks of object %s in job %s", object_id, job_id, exc_info=True)
    return removed
