"""ReviewService: in-app dataset review (box overrides + complete).

Box overrides are dataset-dir artifacts (``review/box_overrides.json``) applied
at training time — they stay on disk, accessed through the
``cvf_core.domain.overrides`` helpers. The review *state* (completed / framesReviewed)
lives in the ``jobreview`` table (one row per job), replacing the
``job.review`` field on the job row.
"""

from __future__ import annotations

import contextlib
import json
import math
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cvf_core.blob import keys
from cvf_core.domain.overrides import (
    OVERRIDES_FILENAME,
    frame_boxes,
    load_box_overrides,
    merge_box_overrides,
    save_box_override,
    save_box_overrides_bulk,
)
from cvf_core.domain.review_index import INDEX_KEY
from cvf_core.domain.review_index import VERSION as INDEX_VERSION
from cvf_core.settings.tunables import get_tunables
from occiplab_api.config.container import Container

OVERRIDES_KEY = f"review/{OVERRIDES_FILENAME}"


class _JobDocs:
    """One job's two review documents, each valid while its blob's ETag is unchanged.

    Callers must never mutate a cached document in place: replace a part (assign
    a newly parsed value) rather than edit the cached one, so a cached answer
    stays correct for every later request.
    """

    __slots__ = ("index_etag", "index", "overrides_etag", "overrides")

    def __init__(self) -> None:
        self.index_etag: str | None = None
        self.index: dict[str, Any] | None = None
        self.overrides_etag: str | None = None
        self.overrides: dict[str, dict[str, Any]] = {}


# Parsed review documents by job (the index and the overrides document), an LRU of
# at most 256 jobs. Each part is valid while its blob's ETag is unchanged: one
# get_properties per read, a download only when the ETag changed. Requests run in
# threads, so the cache is guarded by a lock — never held during a storage call.
# An index is a few hundred KB for a long video, so only a limited number of jobs
# are kept.
_DOCS_CACHE: "OrderedDict[str, _JobDocs]" = OrderedDict()
_DOCS_CACHE_MAX = 256
_DOCS_CACHE_LOCK = threading.Lock()

_write_locks: dict[str, threading.Lock] = {}
_write_locks_guard = threading.Lock()


@contextlib.contextmanager
def _writer_lock(blob, container: str, job_id: str):
    """One writer of a job's overrides at a time: a lock in this process plus a
    blob lease, so API replicas exclude each other as well."""
    with _write_locks_guard:
        local = _write_locks.setdefault(job_id, threading.Lock())
    with local:
        lease = None
        key = f"locks/review-{job_id}"
        try:
            if hasattr(blob, "acquire_lock"):
                deadline = time.monotonic() + 5.0
                while lease is None:
                    lease = blob.acquire_lock(container, key, 30)
                    if lease is None:
                        if time.monotonic() >= deadline:
                            raise RuntimeError("Another change to the review is in progress; try again.")
                        time.sleep(0.1)
            yield
        finally:
            if lease is not None:
                blob.release_lock(container, key, lease)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ReviewService:
    def __init__(self, container: Container) -> None:
        self._c = container
        self._jobs = container.services["job"]
        self._dataset = container.services["dataset"]

    # -- accessors ----------------------------------------------------------

    @property
    def _blob(self):
        if self._c.blob_client is None:
            raise RuntimeError("blob client is not configured")
        return self._c.blob_client

    @property
    def _review_repo(self):
        if self._c.review_repo is None:
            raise RuntimeError("review repository is not configured")
        return self._c.review_repo

    # -- where the review data comes from ------------------------------------
    #
    # Datasets tracked since the review index exists carry ``review/index.json``;
    # review then reads that and the small overrides document straight from Blob
    # Storage (no staging). Older datasets have no index: they fall back to staging
    # the dataset and reading the masks, as before.

    def _docs(self, job_id: str) -> _JobDocs:
        """The job's cache entry (created on first use); most recently used last."""
        with _DOCS_CACHE_LOCK:
            docs = _DOCS_CACHE.get(job_id)
            if docs is None:
                docs = _JobDocs()
                _DOCS_CACHE[job_id] = docs
            else:
                _DOCS_CACHE.move_to_end(job_id)
            while len(_DOCS_CACHE) > _DOCS_CACHE_MAX:
                _DOCS_CACHE.popitem(last=False)
            return docs

    def _read_index(self, job_id: str) -> dict[str, Any] | None:
        blob = self._c.blob_client
        if blob is None:
            return None
        container = self._c.settings.blob.dataset_container
        key = keys.dataset_key(job_id, INDEX_KEY)
        props = blob.get_properties(container, key)
        etag = props["etag"] if props is not None else None
        docs = self._docs(job_id)
        with _DOCS_CACHE_LOCK:
            if docs.index_etag == etag:
                return docs.index
        index = None
        if etag is not None:
            try:
                parsed = json.loads(blob.download_bytes(container, key))
            except (FileNotFoundError, ValueError):
                parsed = None
            if isinstance(parsed, dict) and parsed.get("version") == INDEX_VERSION:
                index = parsed
        with _DOCS_CACHE_LOCK:
            docs.index_etag = etag
            docs.index = index
        return index

    def _read_overrides_doc(self, job_id: str) -> dict[str, dict[str, Any]]:
        """The overrides document, cached while its blob's ETag is unchanged."""
        blob = self._blob
        container = self._c.settings.blob.dataset_container
        key = keys.dataset_key(job_id, OVERRIDES_KEY)
        props = blob.get_properties(container, key)
        etag = props["etag"] if props is not None else None
        docs = self._docs(job_id)
        with _DOCS_CACHE_LOCK:
            if docs.overrides_etag == etag:
                return docs.overrides
        data: dict[str, dict[str, Any]] = {}
        if etag is not None:
            try:
                parsed = json.loads(blob.download_bytes(container, key))
            except (FileNotFoundError, ValueError):
                parsed = None
            if isinstance(parsed, dict):
                data = parsed
        with _DOCS_CACHE_LOCK:
            docs.overrides_etag = etag
            docs.overrides = data
        return data

    def _read_overrides_doc_direct(self, job_id: str) -> dict[str, dict[str, Any]]:
        """The stored document straight from storage, never the cache: a write merges the latest."""
        try:
            data = json.loads(self._blob.download_bytes(
                self._c.settings.blob.dataset_container, keys.dataset_key(job_id, OVERRIDES_KEY)
            ))
        except (FileNotFoundError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _write_overrides_doc(self, job_id: str, frames: dict[str, dict[str, Any]]) -> None:
        """Merge ``frames`` into the job's overrides document (one read, one write, one writer at a time)."""
        blob = self._blob
        container = self._c.settings.blob.dataset_container
        with _writer_lock(blob, get_tunables().job_requests_container, job_id):
            merged = merge_box_overrides(self._read_overrides_doc_direct(job_id), frames)
            blob.upload_bytes(
                json.dumps(merged, indent=2).encode("utf-8"), container,
                keys.dataset_key(job_id, OVERRIDES_KEY), "application/json",
            )

    def _facts(self, job_id: str):
        """``(frame_count, known object ids, (width, height) | None, dataset_dir | None)``.

        ``dataset_dir`` is set only on the legacy path (no index), where the dataset
        was staged and writes must go through the staged copy.
        """
        index = self._read_index(job_id)
        if index is not None:
            size = (index["width"], index["height"]) if index.get("width") and index.get("height") else None
            known = {int(k) for k in (index.get("objects") or {})}
            return int(index.get("frameCount") or 0), known, size, None
        dataset_dir = self._dataset.dataset_dir_for(job_id)
        if dataset_dir is None:
            raise KeyError("dataset")
        return (
            self._dataset.frame_count(dataset_dir),
            self._dataset.known_object_ids(dataset_dir),
            self._dataset.preview_size(dataset_dir),
            dataset_dir,
        )

    @staticmethod
    def _check_bbox(bbox: Any, size: tuple[int, int] | None, label: str = "bbox") -> None:
        if (
            not isinstance(bbox, (list, tuple))
            or len(bbox) != 4
            or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in bbox)
        ):
            raise ValueError(f"{label} must be [x, y, w, h] with finite numbers.")
        x, y, w, h = (float(v) for v in bbox)
        if x < 0 or y < 0 or w <= 0 or h <= 0:
            raise ValueError(f"{label} must have non-negative x/y and positive width/height.")
        if size is not None and (x + w > size[0] or y + h > size[1]):
            raise ValueError(f"{label} extends beyond the video bounds.")

    def _publish_staged_overrides(self, job_id: str, dataset_dir: Path) -> None:
        if self._c.staging is None:
            raise RuntimeError("Blob staging is not configured")
        self._c.staging.publish_file(
            self._c.settings.blob.dataset_container,
            keys.dataset_key(job_id, OVERRIDES_KEY),
            dataset_dir / "review" / "box_overrides.json",
        )

    # -- box overrides ------------------------------------------------------

    def set_box_override(
        self,
        job_id: str,
        frame: int,
        object_id: int,
        bbox: list[float] | None,
    ) -> dict[str, Any]:
        frame_count, known, size, dataset_dir = self._facts(job_id)
        if frame < 0 or frame >= frame_count:
            raise ValueError(f"Frame {frame} is out of range (0-{frame_count - 1}).")
        if object_id not in known:
            raise ValueError(f"Object {object_id} is not part of this dataset.")
        if bbox is not None:
            self._check_bbox(bbox, size)

        if dataset_dir is None:
            self._write_overrides_doc(job_id, {f"{frame:06d}": {str(object_id): bbox}})
        else:
            save_box_override(dataset_dir, frame, object_id, bbox)
            self._publish_staged_overrides(job_id, dataset_dir)
        return {"status": "ok", "frame": f"{frame:06d}", "objectId": object_id}

    def sync_box_overrides(
        self,
        job_id: str,
        frames: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        """Bulk-apply per-frame box overrides in ONE write.

        Issue 10D: replaces N x ``PUT /box-override`` (one round-trip per
        edit) with a single request carrying every changed frame. The
        payload is the stored shape restricted to the caller's changes:
        ``{"000007": {"1": [x, y, w, h], "2": null}}``.

        Every entry is validated (frame range, known object, bbox shape and
        video bounds) BEFORE anything is written - a single invalid entry
        rejects the whole sync and leaves the stored overrides untouched.
        """
        if not isinstance(frames, dict) or not frames:
            raise ValueError("No overrides to save.")
        frame_count, known, size, dataset_dir = self._facts(job_id)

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
                self._check_bbox(bbox, size, f"Object {object_id} on frame {frame_key} bbox")

        if dataset_dir is None:
            self._write_overrides_doc(job_id, frames)
        else:
            save_box_overrides_bulk(dataset_dir, frames)
            self._publish_staged_overrides(job_id, dataset_dir)
        updated = sum(
            1 for frame_map in frames.values() if isinstance(frame_map, dict)
            for bbox in frame_map.values() if bbox is not None
        )
        deleted = sum(
            1 for frame_map in frames.values() if isinstance(frame_map, dict)
            for bbox in frame_map.values() if bbox is None
        )
        return {"status": "ok", "updated": updated, "deleted": deleted}

    def get_box_overrides(self, job_id: str) -> dict[str, dict[str, Any]]:
        if self._read_index(job_id) is not None:
            return self._read_overrides_doc(job_id)
        dataset_dir = self._dataset.dataset_dir_for(job_id)
        if dataset_dir is None:
            raise KeyError("dataset")
        return load_box_overrides(dataset_dir)

    def _boxes(self, job_id: str, frame: int) -> list[dict[str, Any]]:
        index = self._read_index(job_id)
        if index is not None:
            frame_count = int(index.get("frameCount") or 0)
            if frame < 0 or frame >= frame_count:
                raise ValueError(f"Frame {frame} is out of range (0-{frame_count - 1}).")
            return list((index.get("frames") or {}).get(f"{frame:06d}", []))
        dataset_dir = self._dataset.dataset_dir_for(job_id)
        if dataset_dir is None:
            raise KeyError("dataset")
        frame_count = self._dataset.frame_count(dataset_dir)
        if frame < 0 or frame >= frame_count:
            raise ValueError(f"Frame {frame} is out of range (0-{frame_count - 1}).")
        return frame_boxes(dataset_dir, frame)

    def get_frame_boxes(self, job_id: str, frame: int) -> list[dict[str, Any]]:
        return self._boxes(job_id, frame)

    def _frames(self, job_id: str, first: int, count: int) -> tuple[int, list[dict[str, Any]]]:
        """``(frame_count, the frames that exist in [first, first + count), in order)``.

        One batch reads the review index once and the overrides document once (the
        legacy path stages the dataset once), not once per frame.
        """
        index = self._read_index(job_id)
        if index is not None:
            frame_count = int(index.get("frameCount") or 0)
            overrides_doc = self._read_overrides_doc(job_id)
            frames_map = index.get("frames") or {}
            return frame_count, [
                {"frame": frame, "boxes": list(frames_map.get(f"{frame:06d}", [])),
                 "overrides": overrides_doc.get(f"{frame:06d}", {})}
                for frame in range(max(first, 0), min(first + count, frame_count))
            ]
        dataset_dir = self._dataset.dataset_dir_for(job_id)
        if dataset_dir is None:
            raise KeyError("dataset")
        frame_count = self._dataset.frame_count(dataset_dir)
        overrides_doc = load_box_overrides(dataset_dir)
        return frame_count, [
            {"frame": frame, "boxes": frame_boxes(dataset_dir, frame),
             "overrides": overrides_doc.get(f"{frame:06d}", {})}
            for frame in range(max(first, 0), min(first + count, frame_count))
        ]

    def get_frames(self, job_id: str, first: int, count: int) -> list[dict[str, Any]]:
        """The frames that exist in ``[first, first + count)``, in order.

        Each entry is what ``get_frame`` returns for that frame, plus its ``frame``
        number. A range over the end yields only the frames that exist; ``first``
        at or past the frame count yields none.
        """
        return self._frames(job_id, first, count)[1]

    def get_frame(self, job_id: str, frame: int) -> dict[str, Any]:
        """Combined base boxes + that frame's overrides (Issue 10C).

        Replaces the two-call pattern (``GET /boxes`` + ``GET /box-overrides``)
        with one round-trip. Datasets with a review index answer from two small
        documents; older ones stage the dataset and read the masks.
        """
        frame_count, frames = self._frames(job_id, frame, 1)
        if not frames:
            raise ValueError(f"Frame {frame} is out of range (0-{frame_count - 1}).")
        return {"boxes": frames[0]["boxes"], "overrides": frames[0]["overrides"]}

    @staticmethod
    def review_cache_key(job_id: str) -> str:
        return f"job:review:{job_id}"


__all__ = ["ReviewService"]
