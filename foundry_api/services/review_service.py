"""ReviewService: in-app dataset review (box overrides + complete).

Box overrides are dataset-dir artifacts (``review/box_overrides.json``) applied
at training time — they stay on disk (plan §2.8), accessed through the
``foundry_api.overrides`` helpers. The review *state* (completed / framesReviewed)
lives in the ``jobreview`` table (one row per job), replacing the
``job.review`` field on the job row.
"""

from __future__ import annotations

import asyncio
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from foundry_api.config.container import Container
from foundry_api.overrides import (
    frame_boxes,
    load_box_overrides,
    save_box_override,
    save_box_overrides_bulk,
)
from foundry_api.blob import keys
from foundry_api.storage import entities


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ReviewService:
    def __init__(self, container: Container) -> None:
        self._c = container
        self._jobs = container.services["job"]
        self._dataset = container.services["dataset"]
        self._steps = container.services["steps"]

    # -- box overrides (dataset-dir files) ---------------------------------

    def set_box_override(
        self,
        job_id: str,
        frame: int,
        object_id: int,
        bbox: list[float] | None,
    ) -> dict[str, Any]:
        dataset_dir = self._dataset.dataset_dir_for(job_id)
        if dataset_dir is None:
            raise KeyError("dataset")

        frame_count = self._dataset.frame_count(dataset_dir)
        if frame < 0 or frame >= frame_count:
            raise ValueError(f"Frame {frame} is out of range (0-{frame_count - 1}).")
        if object_id not in self._dataset.known_object_ids(dataset_dir):
            raise ValueError(f"Object {object_id} is not part of this dataset.")

        if bbox is not None:
            if len(bbox) != 4 or any(
                not isinstance(v, (int, float)) or not math.isfinite(v) for v in bbox
            ):
                raise ValueError("bbox must be [x, y, w, h] with finite numbers.")
            x, y, w, h = (float(v) for v in bbox)
            if x < 0 or y < 0 or w <= 0 or h <= 0:
                raise ValueError("bbox must have non-negative x/y and positive width/height.")
            size = self._dataset.preview_size(dataset_dir)
            if size is not None:
                width, height = size
                if x + w > width or y + h > height:
                    raise ValueError("bbox extends beyond the video bounds.")

        save_box_override(dataset_dir, frame, object_id, bbox)
        if self._c.staging is None:
            raise RuntimeError("Blob staging is not configured")
        self._c.staging.publish_file(
            self._c.settings.blob.dataset_container,
            keys.dataset_key(job_id, "review/box_overrides.json"),
            dataset_dir / "review" / "box_overrides.json",
        )
        return {"status": "ok", "frame": f"{frame:06d}", "objectId": object_id}

    def sync_box_overrides(
        self,
        job_id: str,
        frames: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        """Bulk-apply per-frame box overrides in ONE write + ONE publish.

        Issue 10D: replaces N× ``PUT /box-override`` (one round-trip per
        edit) with a single request carrying every changed frame. The
        payload is the on-disk shape restricted to the caller's changes:
        ``{"000007": {"1": [x, y, w, h], "2": null}}``.

        Every entry is validated (frame range, known object, bbox shape and
        video bounds) BEFORE anything is written — a single invalid entry
        rejects the whole sync and leaves the file untouched.
        """
        dataset_dir = self._dataset.dataset_dir_for(job_id)
        if dataset_dir is None:
            raise KeyError("dataset")
        if not isinstance(frames, dict) or not frames:
            raise ValueError("No overrides to save.")

        frame_count = self._dataset.frame_count(dataset_dir)
        known = self._dataset.known_object_ids(dataset_dir)
        size = self._dataset.preview_size(dataset_dir)

        for frame_key, frame_map in frames.items():
            if not isinstance(frame_map, dict):
                raise ValueError(f"Frame {frame_key} must be an object map.")
            try:
                frame = int(frame_key)
            except (TypeError, ValueError):
                raise ValueError(f"Invalid frame key {frame_key!r}.")
            if frame < 0 or frame >= frame_count:
                raise ValueError(f"Frame {frame} is out of range (0-{frame_count - 1}).")
            for object_key, bbox in frame_map.items():
                try:
                    object_id = int(object_key)
                except (TypeError, ValueError):
                    raise ValueError(f"Invalid object id {object_key!r} on frame {frame_key}.")
                if object_id not in known:
                    raise ValueError(f"Object {object_id} is not part of this dataset.")
                if bbox is None:
                    continue
                if (
                    not isinstance(bbox, (list, tuple))
                    or len(bbox) != 4
                    or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in bbox)
                ):
                    raise ValueError(
                        f"Object {object_id} on frame {frame_key} must have a [x, y, w, h] bbox."
                    )
                x, y, w, h = (float(v) for v in bbox)
                if x < 0 or y < 0 or w <= 0 or h <= 0:
                    raise ValueError(
                        f"Object {object_id} on frame {frame_key} must have non-negative x/y and positive width/height."
                    )
                if size is not None:
                    width, height = size
                    if x + w > width or y + h > height:
                        raise ValueError(
                            f"Object {object_id} on frame {frame_key} extends beyond the video bounds."
                        )

        save_box_overrides_bulk(dataset_dir, frames)
        if self._c.staging is None:
            raise RuntimeError("Blob staging is not configured")
        self._c.staging.publish_file(
            self._c.settings.blob.dataset_container,
            keys.dataset_key(job_id, "review/box_overrides.json"),
            dataset_dir / "review" / "box_overrides.json",
        )
        updated = sum(
            1
            for frame_map in frames.values()
            if isinstance(frame_map, dict)
            for bbox in frame_map.values()
            if bbox is not None
        )
        deleted = sum(
            1
            for frame_map in frames.values()
            if isinstance(frame_map, dict)
            for bbox in frame_map.values()
            if bbox is None
        )
        return {"status": "ok", "updated": updated, "deleted": deleted}

    def get_box_overrides(self, job_id: str) -> dict[str, dict[str, Any]]:
        dataset_dir = self._dataset.dataset_dir_for(job_id)
        if dataset_dir is None:
            raise KeyError("dataset")
        return load_box_overrides(dataset_dir)

    def get_frame_boxes(self, job_id: str, frame: int) -> list[dict[str, Any]]:
        dataset_dir = self._dataset.dataset_dir_for(job_id)
        if dataset_dir is None:
            raise KeyError("dataset")
        frame_count = self._dataset.frame_count(dataset_dir)
        if frame < 0 or frame >= frame_count:
            raise ValueError(f"Frame {frame} is out of range (0-{frame_count - 1}).")
        return frame_boxes(dataset_dir, frame)

    def get_frame(self, job_id: str, frame: int) -> dict[str, Any]:
        """Combined base boxes + that frame's overrides (Issue 10C).

        Replaces the two-call pattern (``GET /boxes`` + ``GET /box-overrides``)
        with one round-trip. The full override map is loaded once and indexed
        for the requested frame — the client no longer fetches every frame's
        overrides to read one.
        """
        dataset_dir = self._dataset.dataset_dir_for(job_id)
        if dataset_dir is None:
            raise KeyError("dataset")
        frame_count = self._dataset.frame_count(dataset_dir)
        if frame < 0 or frame >= frame_count:
            raise ValueError(f"Frame {frame} is out of range (0-{frame_count - 1}).")
        boxes = frame_boxes(dataset_dir, frame)
        all_overrides = load_box_overrides(dataset_dir)
        frame_key = f"{frame:06d}"
        overrides = all_overrides.get(frame_key, {})
        return {"boxes": boxes, "overrides": overrides}

    # -- review state (jobreview table) ------------------------------------

    async def complete_review(
        self, job_id: str, frames_reviewed: int, total_frames: int
    ) -> dict[str, Any]:
        job = await self._jobs.get_job(job_id)
        if job is None:
            raise KeyError("job")

        review = {
            "completed": True,
            "framesReviewed": frames_reviewed,
            "totalFrames": total_frames,
            "updatedAt": _now_iso(),
        }
        entity = entities.review_to_entity(job_id, review)
        await asyncio.to_thread(self._c.review_repo.upsert, entity)
        # Write-through invalidation (plan §5.3) — TTL is the backstop.
        await self._c.cache.delete(self.review_cache_key(job_id))
        await self._steps.record_step(job_id, "review")
        # Minimal ack (Issue 10E): the client only reads `review.completed` to
        # flip its in-memory gate — the full job payload was dead weight.
        return {"review": review}

    @staticmethod
    def review_cache_key(job_id: str) -> str:
        return f"job:review:{job_id}"


__all__ = ["ReviewService"]
