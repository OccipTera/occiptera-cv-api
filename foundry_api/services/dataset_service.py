"""Blob-backed dataset browsing and bounded local staging for CV operations."""

from __future__ import annotations

import asyncio
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image

from cvf_core.blob import keys
from cvf_core.blob.client import BlobRangeError, BlobStorageError
from cvf_core.domain.models import TrackingJobStatus
from cvf_core.settings.tunables import get_tunables
from foundry_api.config.container import Container

logger = logging.getLogger(__name__)

# Dataset sub-paths we expose, in display order.
DATASET_ENTRIES = ("masks", "labels", "previews", "review", "objects.json", "annotations.xml")

# File extensions we will preview, mapped to a response media type.
PREVIEW_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".txt": "text/plain; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".xml": "application/xml; charset=utf-8",
}


class DatasetService:
    def __init__(self, container: Container) -> None:
        self._c = container
        self._jobs = container.services["job"]

    # -- resolution ---------------------------------------------------------

    def _is_dataset_dir(self, path: Path) -> bool:
        masks = path / "masks"
        return path.is_dir() and masks.is_dir() and any(masks.glob("*.png"))

    def dataset_dir_for(self, job_id: str) -> Path | None:
        """Stage a job's authoritative Blob dataset for local CV/QC consumers."""
        if not job_id or any(part in job_id for part in ("/", "\\", "..")):
            return None
        if self._c.staging is None:
            raise RuntimeError("Blob staging is not configured")
        staged = self._c.staging.stage_dataset(job_id)
        return staged if self._is_dataset_dir(staged) else None

    def find_dataset_dir(self, job_id: str) -> Path | None:
        """Resolve the staged Blob dataset; local-only legacy data are not sources."""
        return self.dataset_dir_for(job_id)

    def load_objects(self, dataset_dir: Path) -> list[dict[str, Any]]:
        """Return the annotated objects for a dataset (objects.json or masks)."""
        objects_file = dataset_dir / "objects.json"
        if objects_file.is_file():
            try:
                data = json.loads(objects_file.read_text(encoding="utf-8"))
                if isinstance(data, list) and data:
                    return data
            except (json.JSONDecodeError, OSError):
                pass

        per_obj: dict[int, list[int]] = {}
        masks_dir = dataset_dir / "masks"
        if masks_dir.is_dir():
            for f in masks_dir.glob("*.png"):
                parts = f.name.split("_", 1)
                if len(parts) != 2 or not parts[0].isdigit():
                    continue
                stem = parts[1]
                if not stem.startswith("obj"):
                    continue
                digits = stem[3:].split(".", 1)[0]
                if not digits.isdigit():
                    continue
                per_obj.setdefault(int(digits), []).append(int(parts[0]))
        return [
            {"object_id": obj_id, "start_frame": min(frames), "end_frame": max(frames)}
            for obj_id, frames in per_obj.items()
        ]

    # -- metadata helpers ---------------------------------------------------

    def frame_count(self, dataset_dir: Path) -> int:
        labels = dataset_dir / "labels"
        if not labels.is_dir():
            return 0
        return sum(1 for _ in labels.glob("*.txt"))

    def publish_dataset(
        self, job_id: str, dataset_dir: Path, *, delete_paths: tuple[str, ...] = ()
    ) -> int:
        """Publish staged review/QC changes (additive).

        Never prunes remote blobs that are merely absent from the local
        staged copy — the staged copy is a cache, not the source of truth.
        Only ``delete_paths`` (relative to the job's dataset prefix) are
        removed, e.g. ``review/exclusions.json`` on a review reset.
        """
        if self._c.staging is None:
            raise RuntimeError("Blob staging is not configured")
        return self._c.staging.publish_directory(
            self._c.settings.blob.dataset_container,
            keys.dataset_prefix(job_id),
            dataset_dir,
            delete_missing=False,
            delete_paths=delete_paths,
        )

    def known_object_ids(self, dataset_dir: Path) -> set[int]:
        objects_file = dataset_dir / "objects.json"
        if not objects_file.is_file():
            return set()
        try:
            manifest = json.loads(objects_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return set()
        if not isinstance(manifest, list):
            return set()
        object_ids: set[int] = set()
        for item in manifest:
            if isinstance(item, dict) and "object_id" in item:
                try:
                    object_ids.add(int(item["object_id"]))
                except (TypeError, ValueError):
                    continue
        return object_ids

    def preview_size(self, dataset_dir: Path) -> tuple[int, int] | None:
        previews = dataset_dir / "previews"
        if not previews.is_dir():
            return None
        first = next((p for p in sorted(previews.iterdir()) if p.is_file()), None)
        if first is None:
            return None
        try:
            with Image.open(first) as image:
                return image.size
        except (OSError, ValueError):
            return None

    # -- browsing -----------------------------------------------------------

    @staticmethod
    def dataset_list_cache_key() -> str:
        return "dataset:list"

    async def list_datasets(self, job_id: str | None = None) -> list[dict[str, Any]]:
        """List datasets: completed jobs plus any on-disk job folders.

        The single-job form resolves directly (no cache). The full-list form
        is read-through the Stage 2 cache: it is read on the
        "Use dataset" hub and changes only when a job completes or a dataset
        dir appears/disappears, so a short TTL collapses repeated directory
        scans. The job list is sourced from the table-backed
        ``JobService.list_jobs()`` — NOT the in-process working set — so the
        result is correct immediately after an API restart (the working set
        is cold until a request warms it).
        """
        if job_id is not None:
            dataset_dir = await asyncio.to_thread(self.dataset_dir_for, job_id)
            if dataset_dir is None:
                return []
            return [
                {
                    "id": job_id,
                    "name": job_id,
                    "path": f"blob://{self._c.settings.blob.dataset_container}/{job_id}",
                    "frameCount": self.frame_count(dataset_dir),
                }
            ]

        key = self.dataset_list_cache_key()
        cached = await self._c.cache.get_json(key)
        if cached is not None:
            return cached
        value = await asyncio.to_thread(self._list_datasets_sync)
        await self._c.cache.set_json(key, value, self._c.settings.cache.default_ttl_seconds)
        return value

    def _list_datasets_sync(self) -> list[dict[str, Any]]:
        """Build the full dataset list from completed jobs and Blob prefixes."""
        if self._c.blob_client is None:
            raise BlobStorageError("Blob storage is not configured")
        datasets: list[dict[str, Any]] = []
        jobs = [job for job in self._jobs.list_jobs_sync() if job.status == TrackingJobStatus.COMPLETED]
        jobs.sort(key=lambda j: j.created_at or "", reverse=True)
        for job in jobs:
            prefix = keys.dataset_prefix(job.job_id)
            blobs = self._c.blob_client.list_blobs(
                self._c.settings.blob.dataset_container, prefix
            )
            if not blobs:
                continue
            datasets.append(
                {
                    "id": job.job_id,
                    "name": job.job_id,
                    "path": f"blob://{self._c.settings.blob.dataset_container}/{job.job_id}",
                    "frameCount": sum(
                        1
                        for item in blobs
                        if item["name"].startswith(f"{prefix}labels/")
                        and item["name"].lower().endswith(".txt")
                    ),
                }
            )
        return datasets

    def build_tree(self, job_id: str) -> list[dict[str, Any]]:
        """Build the dataset browser tree from Blob metadata only."""
        if not job_id or any(part in job_id for part in ("/", "\\", "..")):
            raise ValueError("Invalid job id")
        if self._c.blob_client is None:
            raise BlobStorageError("Blob storage is not configured")
        prefix = keys.dataset_prefix(job_id)
        blobs = self._c.blob_client.list_blobs(
            self._c.settings.blob.dataset_container, prefix
        )
        files: dict[str, int] = {}
        for item in blobs:
            name = str(item["name"])
            if not name.startswith(prefix):
                continue
            relative = PurePosixPath(name[len(prefix):])
            if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                continue
            files[relative.as_posix()] = int(item["size"])

        nodes: list[dict[str, Any]] = []
        for name in DATASET_ENTRIES:
            direct = files.get(name)
            nested = {
                path[len(name) + 1:]: size
                for path, size in files.items()
                if path.startswith(f"{name}/")
            }
            if nested:
                children = [
                    {
                        "name": PurePosixPath(path).name,
                        "path": f"{name}/{path}",
                        "type": "file",
                        "size": size,
                    }
                    for path, size in sorted(nested.items())
                ]
                nodes.append(
                    {
                        "name": name,
                        "path": name,
                        "type": "dir",
                        "size": sum(c["size"] for c in children),
                        "children": children,
                    }
                )
            elif direct is not None:
                nodes.append({"name": name, "path": name, "type": "file", "size": direct})
        return nodes

    def image_path_for(self, job_id: str, path: str) -> str | None:
        """The API path that serves one previewable dataset file, or None when it does not exist.

        Pictures are not handed out as storage links: they are read through the content route, which needs the user's sign-in.
        The ``v`` parameter carries the file's ETag, so the browser can cache the picture (the content route
        answers ``immutable`` when the browser presents that ETag back).
        """
        try:
            etag = self.file_etag(job_id, path)
        except ValueError:
            return None
        if etag is None:
            return None
        from urllib.parse import quote

        return f"/api/v1/jobs/{job_id}/dataset/files/content?path={quote(path, safe='/')}&v={quote(etag)}"

    def image_paths_for(self, job_id: str, paths: list[str]) -> list[str | None]:
        """The API paths for many dataset files, in the same order; None where a file does not exist.

        Reads the files' properties concurrently (at most 8 at a time): one storage call per file.
        """
        if not paths:
            return []
        with ThreadPoolExecutor(max_workers=min(8, len(paths))) as pool:
            return list(pool.map(lambda path: self.image_path_for(job_id, path), paths))

    def file_etag(self, job_id: str, path: str) -> str | None:
        """The ETag of a previewable dataset file (unquoted), or None when it is missing or not an allowed path."""
        if not job_id or any(part in job_id for part in ("/", "\\", "..")):
            return None
        relative = PurePosixPath(path.replace("\\", "/"))
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            return None
        if relative.parts[0] not in DATASET_ENTRIES:
            return None
        if PREVIEW_MEDIA_TYPES.get(Path(relative.name).suffix.lower()) is None:
            raise ValueError("File type not previewable")
        if self._c.blob_client is None:
            raise BlobStorageError("Blob storage is not configured")
        props = self._c.blob_client.get_properties(
            self._c.settings.blob.dataset_container, keys.dataset_key(job_id, relative.as_posix())
        )
        return props["etag"] if props is not None else None

    def read_file_meta(self, job_id: str, path: str) -> int | None:
        """Size of a previewable dataset file, or None when it is missing or not an allowed path."""
        if not job_id or any(part in job_id for part in ("/", "\\", "..")):
            return None
        relative = PurePosixPath(path.replace("\\", "/"))
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            return None
        if relative.parts[0] not in DATASET_ENTRIES:
            return None
        if PREVIEW_MEDIA_TYPES.get(Path(relative.name).suffix.lower()) is None:
            raise ValueError("File type not previewable")
        if self._c.blob_client is None:
            raise BlobStorageError("Blob storage is not configured")
        return self._c.blob_client.get_size(self._c.settings.blob.dataset_container, keys.dataset_key(job_id, relative.as_posix()))

    def read_file(self, job_id: str, path: str) -> tuple[bytes, str, str, str | None] | None:
        """Read one bounded, previewable dataset Blob without staging siblings.

        One storage call (``open_range_stream``). Raises ``ValueError`` when the file
        is too large to preview (the route answers 413) and returns ``None`` for a
        path that is not part of the job's dataset. The ETag is unquoted; it is None
        for an empty file, which the route serves without an ETag header.
        """
        if not job_id or any(part in job_id for part in ("/", "\\", "..")):
            return None
        relative = PurePosixPath(path.replace("\\", "/"))
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            return None
        if relative.parts[0] not in DATASET_ENTRIES:
            return None
        media_type = PREVIEW_MEDIA_TYPES.get(Path(relative.name).suffix.lower())
        if media_type is None:
            raise ValueError("File type not previewable")
        key = keys.dataset_key(job_id, relative.as_posix())
        container = self._c.settings.blob.dataset_container
        if self._c.blob_client is None:
            raise BlobStorageError("Blob storage is not configured")
        try:
            stream = self._c.blob_client.open_range_stream(
                container, key, 0, get_tunables().dataset_preview_max_bytes + 1
            )
        except FileNotFoundError:
            return None
        except BlobRangeError as exc:
            if exc.size == 0:
                return b"", media_type, relative.name, None
            raise
        if stream.size > get_tunables().dataset_preview_max_bytes:
            raise ValueError("File exceeds the preview size limit")
        return b"".join(stream.chunks), media_type, relative.name, stream.etag


__all__ = ["DatasetService"]
