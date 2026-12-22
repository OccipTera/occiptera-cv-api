"""Command: start tracking for a job.

Application layer: checks the job is ready, records it as started and hands the work
to the run service. No HTTP here; the router maps :class:`StartRefused` to a response.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from cvf_core.queue.messages import JobKind
from occiplab_api import corrections
from occiplab_api.compute.placement import Placement
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.dispatch.service import RunLimitReached
from occiplab_api.draft_state import Scope, TrackState, objects_to_track, parse_state
from occiplab_api.services.tracking_service import ACTIVE_JOB_STATUSES


class StartRefused(Exception):
    """Tracking cannot start. ``reason`` is one of the constants below; ``str()`` is for the user."""

    NOT_FOUND = "not-found"
    RUNNING = "running"
    NO_VIDEO = "no-video"
    NO_OBJECTS = "no-objects"
    LIMIT = "limit"
    NOT_QUEUED = "not-queued"
    NOTHING_TO_TRACK = "nothing-to-track"

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


async def start_tracking_run(
    job_id: str,
    user_id: int,
    model_id: str,
    *,
    runs,
    job_service,
    objects_service,
    classes_service,
    tracking_service,
    dataset_container: str,
    upload_dir: str,
    scope: Scope = "changed",
    blob_client=None,
    lock_container: str | None = None,
    clear_quality: Callable[[str], Awaitable[None]] | None = None,
    placement: Placement | None = None,
) -> RunRecord:
    job = await job_service.get_job(job_id)
    if job is None:
        raise StartRefused(StartRefused.NOT_FOUND, "Job not found.")
    if not job.draft and job.status in ACTIVE_JOB_STATUSES:
        raise StartRefused(StartRefused.RUNNING, "This job is already running.")
    if not job.video_file:
        raise StartRefused(StartRefused.NO_VIDEO, "Upload a video before tracking.")
    objects = await objects_service.list(job_id)
    if not objects:
        raise StartRefused(StartRefused.NO_OBJECTS, "Add at least one object to track.")
    if any(parse_state(o.track_state) is TrackState.TRACKING for o in objects):
        raise StartRefused(StartRefused.RUNNING, "Objects of this job are already being tracked.")
    object_ids = objects_to_track(objects, scope)
    if not object_ids:
        raise StartRefused(StartRefused.NOTHING_TO_TRACK, "Nothing to track: every object already has its results.")
    try:
        await runs.ensure_capacity(user_id)
    except RunLimitReached as exc:
        raise StartRefused(StartRefused.LIMIT, str(exc)) from exc

    # The corrections of the objects tracked again go; nobody else's. A stale object's old corrections described a box
    # that is no longer there, and tracking everything again starts over.
    drop_ids = [o.object_id for o in objects if o.object_id in object_ids and (scope == "all" or parse_state(o.track_state) is TrackState.STALE)]
    if blob_client is not None and drop_ids:
        await asyncio.to_thread(
            corrections.apply_drop, blob_client, dataset_container, job_id, drop_ids, None, lock_container=lock_container,
        )
    if scope == "all" and clear_quality is not None:
        await clear_quality(job_id)

    classes: list[dict[str, Any]] = await classes_service.list(job_id)
    await job_service.create_job(
        job_id, video_file=job.video_file, output_dir=f"blob://{dataset_container}/{job_id}/",
        objects=objects, model_id=model_id, classes=classes, draft=False, user_id=user_id,
    )
    # Dispatch happens inline: it only records the run and enqueues a pointer.
    await tracking_service.start_tracking(
        job_id, job.video_file, str(Path(upload_dir) / "tracking" / job_id), objects, model_id,
        object_ids=object_ids, **({"placement": placement} if placement is not None else {}),
    )
    started = [r for r in await runs.list_for_job(job_id) if r.kind is JobKind.TRACKING_RUN]
    if not started:
        raise StartRefused(StartRefused.NOT_QUEUED, "The run could not be queued.")
    return started[-1]
