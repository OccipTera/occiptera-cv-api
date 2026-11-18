"""Command: start tracking for a job.

Application layer: checks the job is ready, records it as started and hands the work
to the run service. No HTTP here; the router maps :class:`StartRefused` to a response.
"""

from __future__ import annotations

from pathlib import Path
from collections.abc import Awaitable, Callable
from typing import Any

from foundry_api.dispatch.messages import JobKind
from foundry_api.dispatch.runs import RunRecord
from foundry_api.dispatch.service import RunLimitReached
from foundry_api.services.tracking_service import ACTIVE_JOB_STATUSES


class StartRefused(Exception):
    """Tracking cannot start. ``reason`` is one of the constants below; ``str()`` is for the user."""

    NOT_FOUND = "not-found"
    RUNNING = "running"
    NO_VIDEO = "no-video"
    NO_OBJECTS = "no-objects"
    LIMIT = "limit"
    NOT_QUEUED = "not-queued"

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
    reset: Callable[[str], Awaitable[None]] | None = None,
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
    try:
        await runs.ensure_capacity(user_id)
    except RunLimitReached as exc:
        raise StartRefused(StartRefused.LIMIT, str(exc)) from exc

    classes: list[dict[str, Any]] = await classes_service.list(job_id)
    await job_service.create_job(
        job_id, video_file=job.video_file, output_dir=f"blob://{dataset_container}/{job_id}/",
        objects=objects, model_id=model_id, classes=classes, draft=False, user_id=user_id,
    )
    # Dispatch happens inline: it only records the run and enqueues a pointer.
    await tracking_service.start_tracking(
        job_id, job.video_file, str(Path(upload_dir) / "tracking" / job_id), objects, model_id,
    )
    started = [r for r in await runs.list_for_job(job_id) if r.kind is JobKind.TRACKING_RUN]
    if not started:
        raise StartRefused(StartRefused.NOT_QUEUED, "The run could not be queued.")
    # Tracking again replaces the dataset, so the quality check and the review that were built on the old one no longer
    # describe it: clear them (the steps after Track lock again until they are redone).
    if reset is not None:
        await reset(job_id)
    return started[-1]
