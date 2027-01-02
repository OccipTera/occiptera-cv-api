"""The pictures and labels of a published version: an index built once from the version's own files, then read in pages (#830).

A version keeps ``labels/{frame:06d}.txt``, ``split.json`` and ``manifest.json`` and no pictures. The index, ``images.json`` in the
version's analysis folder (outside the frozen folder, next to the health report), holds every kept frame with its split and its boxes
in source-video pixels. It is built from the version's own files, so it equals them whatever happened to the job's draft afterwards.

The label files are written by machines (and a user's connector), so they are untrusted input: the number of frames, the bytes of a
file, the boxes of a frame and the size of the index are capped; a line that cannot be read is skipped and counted. Only one build
runs per version in this process (the others wait for it and read its result), at most ``MAX_CONCURRENT_BUILDS`` builds run at once
across versions, and a request that cannot get a slot within ``BUILD_WAIT_SECONDS`` is answered 503 with ``Retry-After``. Each build
holds at most ``MAX_FRAMES`` rows and one ``MAX_INDEX_BYTES`` document in memory plus ``_READ_THREADS`` label files of
``MAX_LABEL_BYTES``, so the process pays for a few builds, not for one per request. A build that ends after the version was deleted
drops its blob.

A picture is only ever a link to the signed-in content route of the source job, never a storage address, and only while that job
exists, belongs to the caller and its video is the one the version was made from. Otherwise the labels come without a picture and
the answer says why. No copy of pictures is kept.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Final

from cvf_core.auth.ownership import user_owns_job
from cvf_core.blob import keys
from cvf_core.domain.models import User

logger = logging.getLogger(__name__)

SCHEMA: Final = "dataset-images"
DOCUMENT_VERSION: Final = 1
MAX_FRAMES: Final = 20_000  # kept frames that are indexed
MAX_LABEL_BYTES: Final = 64 * 1024  # of one label file
MAX_BOXES_PER_FRAME: Final = 200
MAX_POLYGON_POINTS: Final = 500
MAX_CLASS_ID: Final = 100_000
MAX_INDEX_BYTES: Final = 16 * 1024 * 1024
MAX_SMALL_FILE_BYTES: Final = 2 * 1024 * 1024  # split.json and manifest.json
MAX_FINDING_TEXT: Final = 300
MAX_CONCURRENT_BUILDS: Final = 2  # index builds running at once in this process, across versions
BUILD_WAIT_SECONDS: Final = 10.0  # how long a request waits for a build slot before it is told to retry
BUILD_RETRY_AFTER_SECONDS: Final = 5
HEAD_ROWS: Final = 4  # rows kept in the small head document that a listing reads instead of the whole index
MAX_HEAD_BYTES: Final = 256 * 1024
MAX_PENDING_BACKGROUND: Final = 8  # background builds started by listings at once, across versions
BACKGROUND_COOLDOWN_SECONDS: Final = 300.0  # a version whose background build failed or was busy is left alone this long
_READ_THREADS = 16
_LABEL = re.compile(r"^labels/(\d{6})\.txt$")
_MASK = re.compile(r"^masks/\d{6}_obj\d+\.png$")
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

NO_PICTURE_REASONS: Final = {
    "job_deleted": "The job this version was made from was deleted, so its pictures are gone. The labels are kept.",
    "video_replaced": "The video of the job was replaced after this version was made, so its pictures no longer match. The labels are kept.",
    "unavailable": "The pictures of this version cannot be shown. The labels are kept.",
}


class ImagesUnavailable(Exception):
    """The index cannot be built or read: ``detail`` is a sentence that is safe to show (409)."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class BuildBusy(ImagesUnavailable):
    """Too many indexes are being built right now: the request may be repeated after a few seconds (503)."""

    def __init__(self) -> None:
        super().__init__("The images of this version are being prepared. Try again in a few seconds.")


class VersionGone(Exception):
    """The version was deleted while its index was being built."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _finite(*values: float) -> bool:
    return all(math.isfinite(v) for v in values)


def parse_label_line(line: str, width: int, height: int) -> tuple[int, list[float], list[list[float]] | None] | None:
    """``(class id, [x, y, w, h], outline)`` in pixels for one label line, or None when the line cannot be read.

    Five columns are a normalised box (``class cx cy w h``); an odd count above five is a class and a normalised polygon, whose
    box is the polygon's extent. Every number must be finite and in a sane range.
    """
    parts = line.split()
    if len(parts) < 5 or len(parts) > 2 * MAX_POLYGON_POINTS + 1:
        return None
    try:
        class_id = int(parts[0])
        numbers = [float(p) for p in parts[1:]]
    except ValueError:
        return None
    if not 0 <= class_id <= MAX_CLASS_ID or not _finite(*numbers) or any(abs(n) > 1.5 for n in numbers):
        return None
    if len(parts) == 5:
        cx, cy, w, h = numbers
        if w <= 0 or h <= 0:
            return None
        return class_id, [round((cx - w / 2) * width, 1), round((cy - h / 2) * height, 1), round(w * width, 1), round(h * height, 1)], None
    if len(numbers) % 2 or len(numbers) < 6:
        return None
    points = [[round(numbers[i] * width, 1), round(numbers[i + 1] * height, 1)] for i in range(0, len(numbers), 2)]
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    box = [min(xs), min(ys), round(max(xs) - min(xs), 1), round(max(ys) - min(ys), 1)]
    if box[2] <= 0 or box[3] <= 0:
        return None
    return class_id, box, points


def _png_size(head: bytes) -> tuple[int, int] | None:
    if len(head) < 24 or not head.startswith(_PNG_SIGNATURE) or head[12:16] != b"IHDR":
        return None
    width, height = int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")
    return (width, height) if 0 < width <= 100_000 and 0 < height <= 100_000 else None


class VersionImagesService:
    def __init__(self, container: Any) -> None:
        self._c = container
        self._locks: dict[str, list[Any]] = {}  # version id -> [lock, requests holding or waiting for it]
        self._slots: asyncio.Semaphore | None = None
        self._background: dict[str, asyncio.Task] = {}  # version id -> the one pending background index build
        self._cooldown: dict[str, float] = {}  # version id -> monotonic time before which no background build is started

    @property
    def _blob(self):
        return self._c.blob_client

    @property
    def _container_name(self) -> str:
        return self._c.settings.blob.dataset_version_container

    @staticmethod
    def index_key(job_id: str, version_id: str) -> str:
        return f"{keys.version_analysis_prefix(job_id, version_id)}images.json"

    @staticmethod
    def head_key(job_id: str, version_id: str) -> str:
        return f"{keys.version_analysis_prefix(job_id, version_id)}images-head.json"

    def _head_bytes(self, doc: dict[str, Any]) -> bytes:
        head = {
            "schema": SCHEMA, "version": DOCUMENT_VERSION, "jobId": doc.get("jobId"), "versionId": doc.get("versionId"),
            "classes": dict(list((doc.get("classes") or {}).items())[:256]), "frames": doc["frames"][:HEAD_ROWS],
        }
        return json.dumps(head, separators=(",", ":"), allow_nan=False).encode("utf-8")

    def _write_head_sync(self, doc: dict[str, Any]) -> None:
        self._blob.upload_bytes(self._head_bytes(doc), self._container_name, self.head_key(doc["jobId"], doc["versionId"]), "application/json")

    def _load_head_sync(self, job_id: str, version_id: str) -> dict[str, Any] | None:
        """The small head document (the first rows and the class names) that a listing reads; never the whole index."""
        key = self.head_key(job_id, version_id)
        try:
            data = self._blob.download_range(self._container_name, key, 0, MAX_HEAD_BYTES + 1)
        except FileNotFoundError:
            return None
        if len(data) > MAX_HEAD_BYTES:
            return None
        return self._parse_index(data, job_id, version_id)

    # -- the index -------------------------------------------------------------

    def _read_small(self, key: str, cap: int) -> Any:
        size = self._blob.get_size(self._container_name, key)
        if size is None or size > cap:
            return None
        try:
            return json.loads(self._blob.download_range(self._container_name, key, 0, cap + 1))
        except (ValueError, FileNotFoundError):
            return None

    def _build_sync(self, job_id: str, version_id: str) -> dict[str, Any]:
        """Read the version's own files and return the index document. Blocking: run it in a thread."""
        blob, bucket = self._blob, self._container_name
        prefix = keys.version_prefix(job_id, version_id)
        entries = blob.list_blobs(bucket, prefix)
        labels: list[tuple[int, int]] = []
        first_mask: str | None = None
        for entry in entries:
            name = str(entry["name"])[len(prefix):]
            found = _LABEL.match(name)
            if found:
                labels.append((int(found.group(1)), int(entry.get("size") or 0)))
            elif first_mask is None and _MASK.match(name):
                first_mask = str(entry["name"])
        labels.sort()
        truncated = len(labels) > MAX_FRAMES
        labels = labels[:MAX_FRAMES]

        split = self._read_small(keys.version_key(job_id, version_id, "split.json"), MAX_SMALL_FILE_BYTES)
        manifest = self._read_small(keys.version_key(job_id, version_id, "manifest.json"), MAX_SMALL_FILE_BYTES)
        if not isinstance(split, dict) or not isinstance(manifest, dict):
            raise ImagesUnavailable("The files of this version could not be read.")
        train = {int(f) for f in split.get("train", []) if isinstance(f, int) and not isinstance(f, bool)}
        val = {int(f) for f in split.get("val", []) if isinstance(f, int) and not isinstance(f, bool)}

        size: dict[str, Any] = manifest["frame"] if isinstance(manifest.get("frame"), dict) else {}
        width, height = int(size.get("width") or 0), int(size.get("height") or 0)
        if not (width > 0 and height > 0) and first_mask is not None:
            try:
                width, height = _png_size(blob.download_range(bucket, first_mask, 0, 32)) or (0, 0)
            except Exception:  # noqa: BLE001
                width = height = 0
        if not (0 < width <= 100_000 and 0 < height <= 100_000):
            raise ImagesUnavailable("The frame size of this version is not known.")

        def read(item: tuple[int, int]) -> tuple[list[Any], int, int] | None:
            """``(row, skipped lines, skipped files)``; counted per frame, so no thread shares a counter."""
            frame, size_bytes = item
            side = "both" if frame in train and frame in val else "val" if frame in val else "train" if frame in train else None
            if side is None:
                return None
            if size_bytes > MAX_LABEL_BYTES:
                return [frame, side, []], 0, 1
            try:
                text = blob.download_bytes(bucket, keys.version_key(job_id, version_id, f"labels/{frame:06d}.txt")).decode("utf-8")
            except (FileNotFoundError, UnicodeDecodeError):
                return [frame, side, []], 0, 1
            bad = 0
            boxes: list[list[Any]] = []
            for line in text.splitlines():
                if not line.strip():
                    continue
                parsed = parse_label_line(line, width, height)
                if parsed is None or len(boxes) >= MAX_BOXES_PER_FRAME:
                    bad += 1
                    continue
                boxes.append([parsed[0], *parsed[1]] + ([parsed[2]] if parsed[2] else []))
            return [frame, side, boxes], bad, 0

        with ThreadPoolExecutor(max_workers=_READ_THREADS) as pool:
            results = [r for r in pool.map(read, labels) if r is not None]
        frames = [r[0] for r in results]
        skipped = {"lines": sum(r[1] for r in results), "files": sum(r[2] for r in results)}

        classes: dict[str, Any] = manifest["classes"] if isinstance(manifest.get("classes"), dict) else {}
        names = {str(k): str(v)[:100] for k, v in classes.items() if str(k).isdigit()}
        document = {
            "schema": SCHEMA, "version": DOCUMENT_VERSION, "jobId": job_id, "versionId": version_id, "builtAt": _now(),
            "frame": {"width": width, "height": height}, "classes": names, "skippedLines": skipped["lines"],
            "skippedFiles": skipped["files"], "truncated": truncated, "frames": frames,
        }
        data = json.dumps(document, separators=(",", ":"), allow_nan=False).encode("utf-8")
        while len(data) > MAX_INDEX_BYTES and frames:
            frames = frames[: int(len(frames) * 0.8)]
            document.update(frames=frames, truncated=True)
            data = json.dumps(document, separators=(",", ":"), allow_nan=False).encode("utf-8")
        document["_bytes"] = data
        return document

    def _parse_index(self, data: bytes, job_id: str, version_id: str) -> dict[str, Any] | None:
        try:
            doc = json.loads(data)
        except ValueError:
            return None
        if not isinstance(doc, dict) or doc.get("schema") != SCHEMA or doc.get("version") != DOCUMENT_VERSION:
            return None
        if doc.get("jobId") != job_id or doc.get("versionId") != version_id or not isinstance(doc.get("frames"), list):
            return None
        return doc

    def _load_sync(self, job_id: str, version_id: str) -> dict[str, Any] | None:
        key = self.index_key(job_id, version_id)
        size = self._blob.get_size(self._container_name, key)
        if size is None:
            return None
        if size > MAX_INDEX_BYTES:
            logger.warning("The image index of version %s is %d bytes, over the cap", version_id, size)
            return None
        try:
            data = self._blob.download_range(self._container_name, key, 0, MAX_INDEX_BYTES + 1)
        except FileNotFoundError:
            return None
        return self._parse_index(data, job_id, version_id)

    async def index(self, job_id: str, version_id: str) -> dict[str, Any]:
        """The version's index: read when it exists and is valid, built (one build at a time per version) when not."""
        if self._blob is None:
            raise ImagesUnavailable("Storage is not available.")
        keys.version_analysis_prefix(job_id, version_id)  # ValueError for ids that are not a job's and a version's
        try:
            doc = await asyncio.to_thread(self._load_sync, job_id, version_id)
        except Exception:  # noqa: BLE001 - a storage hiccup is not a reason to rebuild
            logger.warning("Could not read the image index of version %s", version_id, exc_info=True)
            raise ImagesUnavailable("The images of this version could not be read just now. Try again shortly.") from None
        if doc is not None:
            return doc
        entry = self._locks.setdefault(version_id, [asyncio.Lock(), 0])
        entry[1] += 1  # counted before the first await, so the entry outlives every request that is waiting on it
        try:
            async with entry[0]:
                doc = await asyncio.to_thread(self._load_sync, job_id, version_id)  # another request may have built it
                if doc is not None:
                    return doc
                return await self._build_and_store(job_id, version_id)
        finally:
            entry[1] -= 1
            if entry[1] == 0 and self._locks.get(version_id) is entry:
                del self._locks[version_id]

    async def _build_and_store(self, job_id: str, version_id: str) -> dict[str, Any]:
        if self._slots is None:
            self._slots = asyncio.Semaphore(MAX_CONCURRENT_BUILDS)
        try:
            await asyncio.wait_for(self._slots.acquire(), BUILD_WAIT_SECONDS)
        except asyncio.TimeoutError:
            raise BuildBusy() from None
        try:
            try:
                built = await asyncio.to_thread(self._build_sync, job_id, version_id)
            except ImagesUnavailable:
                raise
            except Exception:  # noqa: BLE001
                logger.warning("Could not build the image index of version %s", version_id, exc_info=True)
                raise ImagesUnavailable("The images of this version could not be read just now. Try again shortly.") from None
            data = built.pop("_bytes")
            key = self.index_key(job_id, version_id)
            await asyncio.to_thread(self._blob.upload_bytes, data, self._container_name, key, "application/json")
            try:
                await asyncio.to_thread(self._write_head_sync, built)
            except Exception:  # noqa: BLE001 - the head is a convenience; the listing makes it later
                logger.warning("Could not write the image head of version %s", version_id, exc_info=True)
            if await self._c.services["versions"].get(job_id, version_id) is None:
                await asyncio.to_thread(self._blob.delete_prefix, self._container_name, keys.version_analysis_prefix(job_id, version_id))
                raise VersionGone()
            return built
        finally:
            self._slots.release()

    # -- pictures --------------------------------------------------------------

    async def picture_links(self, user: User, version: dict[str, Any], frames: list[int]) -> tuple[dict[int, str | None], str | None]:
        """``(links by frame, reason)``: a link per frame whose picture exists, or the reason there are none.

        The job is the one the version row names, never one taken from the index or the client. Its pictures are the version's
        only while it exists, is the caller's and its video has the ETag the version was made from.
        """
        job_id = version["jobId"]
        try:
            job = await self._c.services["job"].get_job(job_id)
            if job is None:
                return {}, "job_deleted"
            disabled = self._c.settings.auth.mode == "disabled"
            if not user_owns_job(user, job, disabled):
                return {}, "unavailable"
            pinned = str(version.get("videoEtag") or "")
            current = ""
            video_repo = self._c.video_repo
            if video_repo is not None and job.video_file:
                row = await asyncio.to_thread(video_repo.get, keys.normalize_video_id(job.video_file))
                current = str((row or {}).get("blobEtag") or "")
            if not pinned or not current:
                return {}, "unavailable"
            if pinned != current:
                return {}, "video_replaced"
            if not frames:
                return {}, None
            paths = [f"previews/{frame:06d}.jpg" for frame in frames]
            links = await asyncio.to_thread(self._c.services["dataset"].image_paths_for, job_id, paths)
            return dict(zip(frames, links, strict=True)), None
        except Exception:  # noqa: BLE001 - never a 500 for the pictures: the labels still come
            logger.warning("Could not link the pictures of version %s", version.get("versionId"), exc_info=True)
            return {}, "unavailable"

    # -- the samples of a listing ---------------------------------------------------

    def _build_background(self, job_id: str, version_id: str) -> None:
        """Start one background index build for a version, at most one pending per version, at most
        ``MAX_PENDING_BACKGROUND`` across versions, and none for a version whose last try failed or found the slots busy
        less than ``BACKGROUND_COOLDOWN_SECONDS`` ago. Never raises: the listing has already answered; the build goes
        through the same lock, semaphore and limits as a request's build."""
        if version_id in self._background or len(self._background) >= MAX_PENDING_BACKGROUND:
            return
        now = time.monotonic()
        if self._cooldown.get(version_id, 0.0) > now:
            return
        if len(self._cooldown) > 1024:  # forget the expired ones
            self._cooldown = {v: t for v, t in self._cooldown.items() if t > now}
        task = asyncio.create_task(self._background_build(job_id, version_id))
        self._background[version_id] = task
        task.add_done_callback(lambda t: self._background_done(t, version_id))

    def _background_done(self, task: asyncio.Task, version_id: str) -> None:
        if self._background.get(version_id) is task:
            del self._background[version_id]

    async def _background_build(self, job_id: str, version_id: str) -> None:
        """The fire-and-forget build: every failure is swallowed (the listing answered null already) and puts the version
        on cooldown, and the log says why. It also makes the head document for an index that was built without one."""
        try:
            doc = await self.index(job_id, version_id)
            if await asyncio.to_thread(self._load_head_sync, job_id, version_id) is None:
                await asyncio.to_thread(self._write_head_sync, doc)
            self._cooldown[version_id] = time.monotonic() + BACKGROUND_COOLDOWN_SECONDS  # a head that still cannot be read is not rebuilt at once
        except Exception as exc:
            self._cooldown[version_id] = time.monotonic() + BACKGROUND_COOLDOWN_SECONDS
            logger.debug("The background index build of version %s did not finish: %s", version_id, exc)

    async def samples(self, user: User, version: dict[str, Any], limit: int = 4) -> list[dict[str, Any]] | None:
        """Up to ``limit`` images of a version for a listing: the first rows of the saved head of the index, in the images route's
        shape and without findings. None when there is no saved index yet — which starts one background build — or when
        the index cannot be read. Never builds in the request itself."""
        job_id, version_id = version["jobId"], version["versionId"]
        if self._blob is None:
            return None
        try:
            keys.version_analysis_prefix(job_id, version_id)  # ValueError for ids that are not a job's and a version's
        except ValueError:
            return None
        try:
            doc = await asyncio.to_thread(self._load_head_sync, job_id, version_id)
        except Exception as exc:
            if self._cooldown.get(version_id, 0.0) <= time.monotonic():  # once per cooldown, and without the trace
                self._cooldown[version_id] = time.monotonic() + BACKGROUND_COOLDOWN_SECONDS
                logger.warning("Could not read the image head of version %s: %s", version_id, exc)
            return None
        if doc is None:
            self._build_background(job_id, version_id)
            return None
        rows = doc["frames"][: min(limit, HEAD_ROWS)]
        links, _reason = await self.picture_links(user, version, [row[0] for row in rows])
        names: dict[str, Any] = doc.get("classes") or {}
        return [
            {
                "frame": row[0], "split": row[1],
                "boxes": [
                    {"classId": b[0], "className": names.get(str(b[0])), "box": b[1:5], "outline": b[5] if len(b) > 5 else None}
                    for b in row[2]
                ],
                "findings": [], "jobId": job_id, "previewUrl": links.get(row[0]),
            }
            for row in rows
        ]

    # -- the page ----------------------------------------------------------------

    async def read(
        self, user: User, version: dict[str, Any], *, split: str | None, class_id: int | None, finding: str | None,
        every: int, limit: int, offset: int,
    ) -> dict[str, Any]:
        job_id, version_id = version["jobId"], version["versionId"]
        doc = await self.index(job_id, version_id)
        report, _found = await self._c.services["health"]._load_report(job_id, version_id)
        by_frame: dict[int, list[dict[str, str]]] = {}
        finding_counts: dict[str, int] = {}
        if report is not None:
            for flagged in report.flagged:
                items = [{"reason": r[:MAX_FINDING_TEXT], "detail": flagged.detail[:MAX_FINDING_TEXT]} for r in flagged.reasons]
                by_frame[flagged.frame] = items
                for reason in dict.fromkeys(i["reason"] for i in items):
                    finding_counts[reason] = finding_counts.get(reason, 0) + 1

        names: dict[str, str] = doc.get("classes") or {}
        split_counts = {"train": 0, "val": 0}
        class_images: dict[int, int] = {}
        matched: list[list[Any]] = []
        for row in doc["frames"]:
            frame, side, boxes = row[0], row[1], row[2]
            if side in ("train", "both"):
                split_counts["train"] += 1
            if side in ("val", "both"):
                split_counts["val"] += 1
            for cid in {b[0] for b in boxes}:
                class_images[cid] = class_images.get(cid, 0) + 1
            if split is not None and side not in (split, "both"):
                continue
            if class_id is not None and not any(b[0] == class_id for b in boxes):
                continue
            if finding is not None and not any(i["reason"] == finding for i in by_frame.get(frame, [])):
                continue
            matched.append(row)
        if finding is not None and report is None:
            matched = []
        sampled = matched[::every]
        page = sampled[offset: offset + limit]
        links, reason = await self.picture_links(user, version, [row[0] for row in page])

        def view(row: list[Any]) -> dict[str, Any]:
            boxes = [
                {"classId": b[0], "className": names.get(str(b[0])), "box": b[1:5], "outline": b[5] if len(b) > 5 else None}
                for b in row[2]
            ]
            return {
                "frame": row[0], "split": row[1], "boxes": boxes, "findings": by_frame.get(row[0], []),
                "jobId": job_id, "previewUrl": links.get(row[0]),
            }

        end = offset + len(page)
        return {
            "items": [view(row) for row in page], "total": len(sampled), "nextCursor": str(end) if end < len(sampled) else None,
            "frame": doc["frame"],
            "pictures": {"available": reason is None, "reason": reason, "message": NO_PICTURE_REASONS.get(reason or "")},
            "filters": {
                "splits": split_counts,
                "classes": [{"classId": cid, "name": names.get(str(cid)), "images": n} for cid, n in sorted(class_images.items())],
                "findings": {
                    "checked": report is not None,
                    "message": None if report is not None else "This version has not been checked yet, so there are no findings.",
                    "items": [{"reason": r, "images": n} for r, n in sorted(finding_counts.items())],
                    "truncated": bool(report is not None and report.truncated.flagged),
                },
            },
            "skippedLines": int(doc.get("skippedLines") or 0), "skippedFiles": int(doc.get("skippedFiles") or 0),
            "indexTruncated": bool(doc.get("truncated")),
        }
