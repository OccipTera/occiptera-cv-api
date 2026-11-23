"""The user's corrections to a job's draft dataset, stored next to it, and dropping them by object.

Corrections are the box overrides (``review/box_overrides.json``) and the exclusions (``review/exclusions.json``: ignored
frames and "object not visible" marks). A tracking run or a re-anchor drops the corrections of the objects it tracks again
and nothing else (design contract section 2); the rule itself is ``draft_state.drop_object_corrections``.

Blocking storage calls: run them in a worker thread.
"""

from __future__ import annotations

import json
from typing import Any, Iterable

from cvf_core.blob import keys
from cvf_core.domain.exclusions import Exclusions, parse_exclusions
from foundry_api.draft_state import drop_object_corrections

OVERRIDES_KEY = "review/box_overrides.json"
EXCLUSIONS_KEY = "review/exclusions.json"


def _read_json(blob, container: str, key: str) -> Any:
    try:
        return json.loads(blob.download_bytes(container, key))
    except (FileNotFoundError, ValueError):
        return None


def exclusions_to_json(exclusions: Exclusions) -> dict[str, Any]:
    """The stored shape of exclusions (the inverse of ``parse_exclusions``)."""
    return {
        "ignoredFrames": sorted(exclusions.ignored_frames),
        "notVisible": {str(frame): sorted(ids) for frame, ids in sorted(exclusions.not_visible.items())},
    }


def read_corrections(blob, container: str, job_id: str) -> tuple[dict[str, dict[str, Any]], Exclusions]:
    overrides = _read_json(blob, container, keys.dataset_key(job_id, OVERRIDES_KEY))
    exclusions = _read_json(blob, container, keys.dataset_key(job_id, EXCLUSIONS_KEY))
    return (overrides if isinstance(overrides, dict) else {}), parse_exclusions(exclusions)


def plan_drop(
    overrides: dict[str, dict[str, Any]],
    exclusions: Exclusions,
    object_ids: Iterable[int],
    from_frame: int | None = None,
) -> tuple[dict[str, dict[str, Any]], Exclusions, int]:
    """Apply the drop rule for several objects. Returns the new corrections and how many went."""
    total = 0
    for object_id in object_ids:
        overrides, exclusions, dropped = drop_object_corrections(overrides, exclusions, object_id, from_frame)
        total += dropped
    return overrides, exclusions, total


def count_drop(blob, container: str, job_id: str, object_ids: Iterable[int], from_frame: int | None = None) -> int:
    """How many corrections dropping these objects' corrections would remove. Changes nothing."""
    overrides, exclusions = read_corrections(blob, container, job_id)
    return plan_drop(overrides, exclusions, object_ids, from_frame)[2]


def apply_drop(
    blob, container: str, job_id: str, object_ids: Iterable[int], from_frame: int | None = None,
    *, lock_container: str | None = None,
) -> int:
    """Drop these objects' corrections (at ``from_frame`` and later) from storage. Returns how many were dropped."""
    from foundry_api.services.review_service import (
        _writer_lock,  # the same one-writer lock the review edits use
    )

    ids = list(object_ids)
    if not ids:
        return 0
    lock = _writer_lock(blob, lock_container or container, job_id)
    with lock:
        overrides, exclusions = read_corrections(blob, container, job_id)
        new_overrides, new_exclusions, dropped = plan_drop(overrides, exclusions, ids, from_frame)
        if dropped == 0:
            return 0
        blob.upload_bytes(
            json.dumps(new_overrides, indent=2).encode("utf-8"), container,
            keys.dataset_key(job_id, OVERRIDES_KEY), "application/json",
        )
        blob.upload_bytes(
            json.dumps(exclusions_to_json(new_exclusions), indent=2).encode("utf-8"), container,
            keys.dataset_key(job_id, EXCLUSIONS_KEY), "application/json",
        )
    return dropped
