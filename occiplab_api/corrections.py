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
from cvf_core.domain.corrections import (  # noqa: F401  (re-exported)
    EXCLUSIONS_KEY,
    OVERRIDES_KEY,
    _read_json,
    exclusions_to_json,
    read_corrections,
)
from cvf_core.domain.exclusions import Exclusions
from occiplab_api.draft_state import drop_object_corrections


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
    from occiplab_api.services.review_service import (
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
