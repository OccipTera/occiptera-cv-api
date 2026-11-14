"""QualityService: dataset quality-check runs + reviewer issue actions.

The QC review state (summary + issues) lives in the ``jobreannotation`` table
(one row per job) — this replaces the in-memory ``quality_results`` dict and
the ``job.reannotation`` field on the job row. The "fall back to persisted
state after a restart" special cases disappear because the table *is* the
state.

The dataset-dir review files (``review/exclusions.json``) are NOT migrated —
they are hot-path artifacts consumed by the QC worker in the same filesystem
(plan §2.8). They stay on disk, accessed here.

Per-frame checks (CPU-only, no GPU / SAM2 dependencies):

* Empty mask            — a mask file that contains no pixels at all.
* Extremely small mask  — fewer than 200 foreground pixels.
* Mask too large        — covers more than 70% of the frame (likely a leak).
* Large center jump     — the mask center moves by more than 35% of the frame
                          diagonal from the previous frame (lost the object).
* Large area change     — the mask area changes by more than 60% vs. previous.
* Missing expected mask — an object is expected to be visible (it is between
                          its seed frame and end frame) but has no mask here.
* Mask/label mismatch   — the number of non-empty masks does not match the
                          number of YOLO label lines for that frame.

Expected visibility is derived per frame from each object's ``start_frame``
(the frame where it was seeded) and optional ``end_frame``.

Can also be run standalone for debugging:

    python -m foundry_api.services.quality_service <request.json> <result.json>

where ``request.json`` is ``{"dataset_dir": "...", "objects": [ ... ]}``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import traceback
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from foundry_api.config.tunables import get_tunables
from foundry_api.overrides import MASK_FOREGROUND_THRESHOLD
from foundry_api.blob import keys
from foundry_api.config.container import Container
from foundry_api.storage import entities

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# --- Thresholds (tunable) -------------------------------------------------
MIN_MASK_PIXELS = get_tunables().qc_min_mask_pixels          # masks smaller than this are suspect
MAX_MASK_AREA_RATIO = get_tunables().qc_max_mask_area_ratio     # a single mask covering >70% of the frame
CENTER_JUMP_RATIO = get_tunables().qc_center_jump_ratio       # center moving >35% of the diagonal is a jump
AREA_CHANGE_RATIO = get_tunables().qc_area_change_ratio       # >60% area change between frames is a jump


# --- Pure check helpers (CPU-only, no container) --------------------------


def _read_mask(path: Path) -> dict[str, Any] | None:
    """Read a mask image and compute basic stats, or ``None`` if unreadable."""
    try:
        with Image.open(path) as img:
            arr = np.asarray(img)
    except Exception:  # noqa: BLE001 - malformed/unsupported image
        return None

    if arr.ndim != 2:
        arr = arr[..., 0]

    mask = arr > MASK_FOREGROUND_THRESHOLD
    pixels = int(mask.sum())
    center = None
    if pixels:
        # (row, col) centroid from per-axis sums: avoids the N x 2 int64 array
        # that ``np.argwhere(mask).mean(axis=0)`` allocates for every
        # foreground pixel.
        row_counts = mask.sum(axis=1)
        col_counts = mask.sum(axis=0)
        center = (
            float(row_counts @ np.arange(mask.shape[0]) / pixels),
            float(col_counts @ np.arange(mask.shape[1]) / pixels),
        )
    return {"pixels": pixels, "total": int(arr.size), "center": center}


def _build_objects_meta(objects: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Index the annotated objects by ``object_id`` for quick lookups."""
    meta: dict[int, dict[str, Any]] = {}
    for obj in objects or []:
        try:
            object_id = int(obj.get("object_id", 0))
        except (TypeError, ValueError):
            continue
        meta[object_id] = {
            "class_name": str(obj.get("class_name") or f"object_{object_id}"),
            "start_frame": obj.get("start_frame", 0),
            "end_frame": obj.get("end_frame"),
        }
    return meta


def _is_expected_visible(object_id: int, meta: dict[int, dict[str, Any]], frame: int) -> bool:
    """True if the object should be visible at ``frame`` given its track range."""
    info = meta.get(object_id)
    if info is None:
        return False
    start = int(info.get("start_frame") or 0)
    if frame < start:
        return False
    end = info.get("end_frame")
    if end is not None and frame > int(end):
        return False
    return True


def _count_label_lines(label_path: Path) -> int | None:
    """Count non-empty YOLO label lines, or ``None`` if the file is missing."""
    if not label_path.is_file():
        return None
    lines = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return len(lines)


def _group_masks_by_frame(masks_dir: Path) -> dict[int, dict[int, Path]]:
    """List the masks directory once and group masks by frame.

    Returns ``{frame: {object_id: mask_path}}``. Listing the directory a
    single time (instead of once per frame) keeps the check fast even on slow
    bind-mounted volumes where every ``iterdir()`` is an expensive syscall.
    """
    by_frame: dict[int, dict[int, Path]] = {}
    if not masks_dir.is_dir():
        return by_frame
    for mask_path in masks_dir.iterdir():
        if not mask_path.is_file():
            continue
        parts = mask_path.name.split("_", 1)
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        frame = int(parts[0])
        stem = parts[1]
        if not stem.startswith("obj"):
            continue
        digits = stem[3:].split(".", 1)[0]
        if not digits.isdigit():
            continue
        by_frame.setdefault(frame, {})[int(digits)] = mask_path
    return by_frame


def _check_frame(
    frame: int,
    objects_meta: dict[int, dict[str, Any]],
    frame_masks: dict[int, Path],
    labels_dir: Path,
    previous_centers: dict[int, tuple[float, float]],
    previous_areas: dict[int, int],
    frame_size: tuple[int, int] | None,
) -> tuple[list[str], list[str]]:
    """Run all per-frame checks and return ``(errors, warnings)``."""
    errors: list[str] = []
    warnings: list[str] = []

    masks = frame_masks
    visible_masks = 0

    for object_id, mask_path in masks.items():
        info = _read_mask(mask_path)
        if info is None:
            errors.append(f"obj{object_id}: mask file could not be read")
            continue

        if info["pixels"] == 0:
            if _is_expected_visible(object_id, objects_meta, frame):
                errors.append(f"obj{object_id}: empty mask but object is expected to be visible")
            else:
                warnings.append(f"obj{object_id}: empty mask (object not expected at this frame)")
            continue

        visible_masks += 1

        if info["pixels"] < MIN_MASK_PIXELS:
            errors.append(f"obj{object_id}: mask is extremely small ({info['pixels']} px)")

        area_ratio = info["pixels"] / max(1, info["total"])
        if area_ratio > MAX_MASK_AREA_RATIO:
            errors.append(f"obj{object_id}: mask covers {area_ratio:.0%} of the frame (too large)")

        if info["center"] is None:
            continue

        center = info["center"]
        previous_center = previous_centers.get(object_id)
        if previous_center is not None and frame_size is not None:
            width, height = frame_size
            diagonal = (width**2 + height**2) ** 0.5
            jump = ((center[0] - previous_center[0]) ** 2 + (center[1] - previous_center[1]) ** 2) ** 0.5
            ratio = jump / max(1e-6, diagonal)
            if ratio > CENTER_JUMP_RATIO:
                errors.append(f"obj{object_id}: large center jump ({ratio:.2f})")

        previous_area = previous_areas.get(object_id)
        if previous_area:
            change = abs(info["pixels"] - previous_area) / max(1, previous_area)
            if change > AREA_CHANGE_RATIO:
                errors.append(f"obj{object_id}: large mask area change ({change:.0%})")

        previous_centers[object_id] = center
        previous_areas[object_id] = info["pixels"]

    # An object that should be visible here but has no mask at all.
    for object_id, info in objects_meta.items():
        if object_id in masks:
            continue
        if _is_expected_visible(object_id, objects_meta, frame):
            errors.append(f"obj{object_id}: no mask found but object is expected to be visible")
        else:
            previous_centers.pop(object_id, None)
            previous_areas.pop(object_id, None)

    # YOLO mask/label consistency.
    label_count = _count_label_lines(labels_dir / f"{frame:06d}.txt")
    if label_count is None:
        warnings.append(f"missing label file for frame {frame:06d}")
    elif label_count != visible_masks:
        errors.append(f"mask/label mismatch: {visible_masks} visible mask(s) but {label_count} label line(s)")

    return errors, warnings


def apply_exclusions_to_disk(
    dataset_dir: str | Path,
    objects: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Materialize the pending reviewer exclusions onto the mask/label files.

    .. warning:: DESTRUCTIVE and no longer called by the quality-check run
       (plan 01 D1). Exclusions are metadata applied at consume time; kept
       only for explicit, operator-driven pruning and its existing tests.

    The reviewer's ignore / not-visible actions are **flag-only** (they only
    update ``review/exclusions.json``); this is where the exclusions are
    actually applied to the dataset, so a quality check both reports the
    dataset state and makes it consistent with the reviewer's decisions:

    * ``ignoredFrames`` — every mask for the frame is deleted and its YOLO
      label file removed (the frame drops out of the dataset entirely).
    * ``notVisible`` — the named object's mask is deleted and the frame's
      label is rebuilt from the remaining masks (the object is hidden there).

    Idempotent: re-running on an already-materialized dataset is a no-op
    (the files are already gone). Returns a small report of what changed.
    """
    root = Path(dataset_dir)
    masks_dir = root / "masks"
    labels_dir = root / "labels"
    exclusions_path = root / "review" / "exclusions.json"

    report: dict[str, Any] = {"ignoredFrames": [], "notVisibleFrames": []}
    if not exclusions_path.is_file():
        return report

    try:
        exclusions = json.loads(exclusions_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return report
    if not isinstance(exclusions, dict):
        return report

    ignored_frames = {
        int(frame) for frame in exclusions.get("ignoredFrames", []) if str(frame).isdigit()
    }
    not_visible: dict[int, list[int]] = {}
    for frame, object_ids in (exclusions.get("notVisible") or {}).items():
        if not str(frame).isdigit() or not isinstance(object_ids, list):
            continue
        not_visible[int(frame)] = [int(o) for o in object_ids if str(o).isdigit()]

    if not ignored_frames and not not_visible:
        return report

    # object_id -> class_id, for rebuilding labels from the remaining masks.
    class_by_object: dict[int, int] = {}
    for obj in objects or []:
        try:
            class_by_object[int(obj.get("object_id"))] = int(obj.get("class_id"))
        except (TypeError, ValueError, AttributeError):
            continue

    for frame in sorted(ignored_frames):
        frame_name = f"{frame:06d}"
        for mask_path in masks_dir.glob(f"{frame_name}_obj*.png"):
            mask_path.unlink(missing_ok=True)
        (labels_dir / f"{frame_name}.txt").unlink(missing_ok=True)
        report["ignoredFrames"].append(frame_name)

    for frame in sorted(not_visible):
        frame_name = f"{frame:06d}"
        for object_id in not_visible[frame]:
            (masks_dir / f"{frame_name}_obj{object_id}.png").unlink(missing_ok=True)
        _rebuild_frame_label_from_masks(masks_dir, labels_dir, frame_name, class_by_object)
        report["notVisibleFrames"].append(frame_name)

    return report


def _rebuild_frame_label_from_masks(
    masks_dir: Path,
    labels_dir: Path,
    frame_name: str,
    class_by_object: dict[int, int],
) -> None:
    """Rebuild a frame's YOLO label file from its remaining mask PNGs."""
    label_lines: list[str] = []
    for mask_path in sorted(masks_dir.glob(f"{frame_name}_obj*.png")):
        try:
            mask_object_id = int(mask_path.stem.split("_obj", 1)[1])
            class_id = class_by_object.get(mask_object_id)
            if class_id is None:
                continue
            with Image.open(mask_path) as image:
                mask = np.asarray(image) > 0
            ys, xs = np.where(mask)
        except (OSError, ValueError, IndexError, KeyError):
            continue
        if not len(xs):
            continue
        height, width = mask.shape[:2]
        cx = (float(xs.min()) + float(xs.max()) + 1) / 2 / width
        cy = (float(ys.min()) + float(ys.max()) + 1) / 2 / height
        box_width = (float(xs.max()) - float(xs.min()) + 1) / width
        box_height = (float(ys.max()) - float(ys.min()) + 1) / height
        label_lines.append(f"{class_id} {cx:.6f} {cy:.6f} {box_width:.6f} {box_height:.6f}")

    labels_dir.mkdir(parents=True, exist_ok=True)
    (labels_dir / f"{frame_name}.txt").write_text(
        "\n".join(label_lines) + ("\n" if label_lines else ""),
        encoding="utf-8",
    )


def perform_quality_check(
    dataset_dir: str | Path,
    objects: list[dict[str, Any]] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Run the quality checks over a SAM2 tracking dataset.

    Args:
        dataset_dir: Root of the dataset containing ``masks/`` and ``labels/``
            (and optionally ``previews/``).
        objects: The annotated objects for this dataset, each with at least
            ``object_id``, ``class_name``, ``start_frame`` and optionally
            ``end_frame``. When omitted, object-aware checks are skipped.
        progress_callback: Optional ``callback(frames_checked, total_frames)``
            invoked after each frame is checked. Exceptions inside the
            callback are swallowed so a broken reporter cannot abort the run.

    Returns:
        A result dict with a ``summary``, the per-frame ``results``, and the
        ``flaggedFrames`` that failed at least one check.
    """
    root = Path(dataset_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    masks_dir = root / "masks"
    labels_dir = root / "labels"
    previews_dir = root / "previews"
    review_dir = root / "review"
    if not masks_dir.is_dir() and not labels_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset at {root} has no masks/ or labels/ subdirectories — "
            "run tracking first."
        )

    objects_meta = _build_objects_meta(objects or [])
    exclusions_path = root / "review" / "exclusions.json"
    exclusions: dict[str, Any] = {}
    if exclusions_path.is_file():
        try:
            loaded_exclusions = json.loads(exclusions_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            # The path stays in server logs only (S8: no filesystem paths
            # in client-visible errors).
            logger.warning("Could not read review exclusions at %s: %s", exclusions_path, exc)
            raise ValueError("The job's review exclusions could not be read.") from exc
        if not isinstance(loaded_exclusions, dict):
            logger.warning("Review exclusions at %s are not a JSON object", exclusions_path)
            raise ValueError("The job's review exclusions are malformed.")
        exclusions = loaded_exclusions
    raw_ignored_frames = exclusions.get("ignoredFrames", [])
    raw_not_visible = exclusions.get("notVisible", {})
    if not isinstance(raw_ignored_frames, list) or not isinstance(raw_not_visible, dict):
        raise ValueError(f"Review exclusions at {exclusions_path} have an invalid format.")
    ignored_frames = {
        int(frame) for frame in raw_ignored_frames
        if str(frame).isdigit()
    }
    not_visible: dict[int, set[int]] = {}
    for frame, object_ids in raw_not_visible.items():
        if not str(frame).isdigit():
            continue
        if not isinstance(object_ids, list):
            raise ValueError(f"Review exclusions for frame {frame} must be a list of object ids.")
        not_visible[int(frame)] = {int(object_id) for object_id in object_ids}

    frame_size: tuple[int, int] | None = None
    if previews_dir.is_dir():
        for preview_path in sorted(previews_dir.iterdir()):
            if preview_path.is_file():
                with Image.open(preview_path) as img:
                    frame_size = (img.width, img.height)
                break

    # List the masks directory once and group by frame; passing each frame's
    # masks in (instead of re-listing the directory per frame) keeps the check
    # fast on slow bind-mounted volumes.
    masks_by_frame = _group_masks_by_frame(masks_dir)
    frame_indices = sorted(masks_by_frame)

    results: dict[int, dict[str, Any]] = {}
    previous_centers: dict[int, tuple[float, float]] = {}
    previous_areas: dict[int, int] = {}

    total_frames = len(frame_indices)
    for checked, frame in enumerate(frame_indices, start=1):
        if frame in ignored_frames:
            continue

        excluded_objects = not_visible.get(frame, set())
        for object_id in excluded_objects:
            previous_centers.pop(object_id, None)
            previous_areas.pop(object_id, None)
        frame_masks = {
            object_id: path
            for object_id, path in masks_by_frame.get(frame, {}).items()
            if object_id not in excluded_objects
        }
        visible_objects = {
            object_id: info
            for object_id, info in objects_meta.items()
            if object_id not in excluded_objects
        }
        errors, warnings = _check_frame(
            frame=frame,
            objects_meta=visible_objects,
            frame_masks=frame_masks,
            labels_dir=labels_dir,
            previous_centers=previous_centers,
            previous_areas=previous_areas,
            frame_size=frame_size,
        )
        if progress_callback is not None:
            try:
                progress_callback(checked, total_frames)
            except Exception:  # noqa: BLE001 - reporting must never abort the check
                pass
        flagged = bool(errors)
        results[frame] = {
            "flagged": flagged,
            "errors": errors,
            "warnings": warnings,
            "frame_name": f"{frame:06d}",
            "filename": f"{frame:06d}.jpg",
            "preview": str(previews_dir / f"{frame:06d}.jpg") if previews_dir.is_dir() else None,
        }

    good = sum(1 for entry in results.values() if not entry["flagged"])
    bad = len(results) - good

    review_dir.mkdir(exist_ok=True)
    suspicious_lines = [
        f"{entry['frame_name']}: {'; '.join(entry['errors']) or '; '.join(entry['warnings'])}"
        for entry in results.values()
        if entry["flagged"]
    ]
    (review_dir / "suspicious_frames.txt").write_text(
        "\n".join(suspicious_lines) if suspicious_lines else "No suspicious frames found.\n",
        encoding="utf-8",
    )
    (review_dir / "review_frames.txt").write_text(
        "\n".join(f"{entry['frame_name']}.jpg" for entry in results.values() if entry["flagged"]),
        encoding="utf-8",
    )

    return {
        "status": "completed",
        "datasetDir": str(root),
        "summary": {
            "totalFrames": len(results),
            "goodFrames": good,
            "flaggedFrames": bad,
        },
        "results": {str(idx): entry for idx, entry in results.items()},
        "flaggedFrames": sorted(idx for idx, entry in results.items() if entry["flagged"]),
        "total": len(results),
        "good": good,
        "bad": bad,
    }


# --- QualityService (async orchestration + persistence) --------------------


class QualityService:
    def __init__(self, container: Container) -> None:
        self._c = container
        self._jobs = container.services["job"]
        self._dataset = container.services["dataset"]
        self._objects = container.services["objects"]
        self._steps = container.services["steps"]
        # Guards against concurrent runs of the (CPU-bound) worker per job.
        self._running: dict[str, asyncio.Future] = {}

    # -- formatting / persistence ------------------------------------------

    def format_issues(self, result: dict[str, Any]) -> list[dict[str, Any]]:
        """Return the flagged frames (at least one error), sorted by frame id."""
        issues: list[dict[str, Any]] = []
        for frame_idx, entry in (result.get("results") or {}).items():
            if not entry.get("errors"):
                continue
            frame_id = entry.get("frame_name") or f"{int(frame_idx):06d}"
            issues.append(
                {
                    "frameId": frame_id,
                    "fileName": entry.get("filename", f"{frame_id}.jpg"),
                    "errors": entry.get("errors", []),
                    "warnings": entry.get("warnings", []),
                    "status": "pending",
                }
            )
        issues.sort(key=lambda issue: issue["frameId"])
        return issues

    async def persist_reannotation(
        self, job_id: str, summary: dict[str, Any] | None, issues: list[dict[str, Any]]
    ) -> None:
        """Write the QC review state to the ``jobreannotation`` table.

        Also keeps the job's persisted ``steps`` in sync with the outcome: a
        clean pass records the ``reannotate`` step; open issues drop it.
        """
        if not job_id or any(part in job_id for part in ("/", "\\", "..")):
            raise ValueError("Invalid job id for quality-check persistence")
        blob_client = self._c.blob_client
        if blob_client is None:
            raise RuntimeError("Blob storage is not configured for quality-check persistence")

        issues_blob_key = keys.dataset_key(job_id, "review/quality-check.json")
        issues_payload = json.dumps(
            issues, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        await asyncio.to_thread(
            blob_client.upload_bytes,
            issues_payload,
            self._c.settings.blob.dataset_container,
            issues_blob_key,
            "application/json; charset=utf-8",
        )
        reannotation = {
            "issues": [],
            "summary": summary,
            "updatedAt": _now_iso(),
        }
        entity = entities.reannotation_to_entity(job_id, reannotation)
        entity["issuesBlobKey"] = issues_blob_key
        entity["issueCount"] = len(issues)
        await asyncio.to_thread(self._c.reannotation_repo.upsert, entity)
        # Write-through invalidation (plan §5.3): drop the cached read after
        # the table write succeeds. Failure is tolerated — the TTL is the
        # backstop and the table is authoritative.
        await self._c.cache.delete(self.reannotation_cache_key(job_id))

        flagged = 0
        if isinstance(summary, dict):
            try:
                flagged = int(summary.get("flaggedFrames", 0))
            except (TypeError, ValueError):
                flagged = 0
        if flagged == 0:
            await self._steps.record_step(job_id, "reannotate")
        else:
            await self._steps.invalidate_steps_from(job_id, "reannotate")

    @staticmethod
    def reannotation_cache_key(job_id: str) -> str:
        return f"job:reannotation:{job_id}"

    async def get_reannotation(self, job_id: str) -> dict[str, Any] | None:
        """Return the persisted QC state for a job (``None`` if never checked).

        Read-through the Stage 2 cache (plan §5.1): this is the hot QC read
        (polled by the Track & fix UI), so a warm hit avoids a table round
        trip. Only non-``None`` values are cached; a never-checked job is a
        cheap single-row 404 on the table.
        """
        key = self.reannotation_cache_key(job_id)
        cached = await self._c.cache.get_json(key)
        if cached is not None:
            return cached
        entity = await asyncio.to_thread(self._c.reannotation_repo.get, job_id)
        if entity is None:
            return None
        value = entities.reannotation_from_entity(entity)
        issues_blob_key = entity.get("issuesBlobKey")
        if issues_blob_key is not None:
            expected_key = keys.dataset_key(job_id, "review/quality-check.json")
            if issues_blob_key != expected_key:
                raise RuntimeError("Quality-check issue reference is invalid")
            blob_client = self._c.blob_client
            if blob_client is None:
                raise RuntimeError("Blob storage is not configured for quality-check reads")
            try:
                payload = await asyncio.to_thread(
                    blob_client.download_bytes,
                    self._c.settings.blob.dataset_container,
                    expected_key,
                )
                issues = json.loads(payload)
            except FileNotFoundError as exc:
                raise RuntimeError(
                    "Persisted quality-check issues are missing from Blob Storage"
                ) from exc
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise RuntimeError(
                    "Persisted quality-check issue document is invalid"
                ) from exc
            if not isinstance(issues, list):
                raise RuntimeError("Persisted quality-check issue document must contain a list")
            value["issues"] = issues
        await self._c.cache.set_json(key, value, self._c.settings.cache.default_ttl_seconds)
        return value

    # -- run ----------------------------------------------------------------

    async def run_quality_check(self, job_id: str) -> dict[str, Any]:
        """Run the checks and persist the result. Returns the response payload."""
        if job_id in self._running:
            raise RuntimeError("running")
        # Reserve the slot before the first await so two concurrent requests
        # cannot both pass the check above.
        reservation = asyncio.get_running_loop().create_future()
        self._running[job_id] = reservation
        try:
            # Load the job's object tracks on the event loop (own table) and
            # pass them to the sync worker thread — the thread must not await.
            objects_payload = [obj.to_dict() for obj in await self._objects.list(job_id)]
            task = asyncio.create_task(asyncio.to_thread(self._run_sync, job_id, objects_payload))
            self._running[job_id] = task
            result = await task
        except FileNotFoundError as exc:
            raise LookupError(str(exc)) from exc
        except LookupError as exc:
            raise LookupError(str(exc)) from exc
        finally:
            self._running.pop(job_id, None)

        issues = self.format_issues(result)
        summary = self._summary(result)
        await self.persist_reannotation(job_id, summary, issues)
        return {"summary": summary, "issues": issues}

    def _summary(self, result: dict[str, Any]) -> dict[str, Any]:
        return {
            "totalFrames": result.get("total", 0),
            "goodFrames": result.get("good", 0),
            "flaggedFrames": result.get("bad", 0),
        }

    def _run_sync(self, job_id: str, objects_payload: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Run the checks, resolving the dataset from memory or from disk."""
        job = self._jobs.get_live(job_id)
        if job is not None and job.output_dir and Path(job.output_dir).is_dir():
            objects = objects_payload if objects_payload is not None else []
            dataset_dir = Path(job.output_dir)
        else:
            dataset_dir = self._dataset.find_dataset_dir(job_id)
            if dataset_dir is None:
                raise LookupError(
                    f"No annotated dataset found for job {job_id}. Run tracking first."
                )
            objects = self._dataset.load_objects(dataset_dir)

        # Read-only with respect to the dataset: the check already honours
        # ``review/exclusions.json`` while it evaluates, and training applies
        # the exclusions when it exports labels. Nothing is deleted or
        # re-published here (the old materialize-and-prune step destroyed
        # masks/labels irreversibly and could race with concurrent staging).
        return perform_quality_check(dataset_dir=str(dataset_dir), objects=objects)

    # -- issue actions (flag-only exclusions) -------------------------------

    def _load_exclusions(self, dataset_dir: Path) -> dict[str, Any]:
        review_dir = dataset_dir / "review"
        review_dir.mkdir(exist_ok=True)
        exclusions_path = review_dir / "exclusions.json"
        try:
            exclusions = (
                json.loads(exclusions_path.read_text(encoding="utf-8"))
                if exclusions_path.is_file()
                else {}
            )
        except (json.JSONDecodeError, OSError) as exc:
            raise RuntimeError(f"Could not read review exclusions: {exc}") from exc
        if not isinstance(exclusions, dict):
            raise RuntimeError("Review exclusions file has an invalid format.")
        exclusions.setdefault("ignoredFrames", [])
        exclusions.setdefault("notVisible", {})
        if not isinstance(exclusions["ignoredFrames"], list) or not isinstance(
            exclusions["notVisible"], dict
        ):
            raise RuntimeError("Review exclusions file has an invalid format.")
        return exclusions

    def _save_exclusions(self, dataset_dir: Path, exclusions: dict[str, Any]) -> None:
        review_dir = dataset_dir / "review"
        review_dir.mkdir(exist_ok=True)
        try:
            (review_dir / "exclusions.json").write_text(
                json.dumps(exclusions, indent=2), encoding="utf-8"
            )
        except OSError as exc:
            raise RuntimeError(f"Could not save review exclusions: {exc}") from exc

    def apply_frame_actions(
        self, dataset_dir: Path, actions: list[tuple[str, str, int | None]]
    ) -> None:
        """Record reviewer exclusions for one or more frames (flag-only)."""
        if not actions:
            return
        exclusions = self._load_exclusions(dataset_dir)
        ignored_set = {int(v) for v in exclusions["ignoredFrames"] if str(v).isdigit()}

        for frame_id, action, object_id in actions:
            if not frame_id.isdigit():
                raise ValueError("Frame id must be numeric.")
            frame = int(frame_id)
            if action == "ignored":
                ignored_set.add(frame)
                exclusions["notVisible"].pop(str(frame), None)
            else:  # not_visible
                if object_id is None:
                    raise ValueError("An object id is required for the not-visible action.")
                ignored_set.discard(frame)
                frame_objects = {
                    int(v)
                    for v in exclusions["notVisible"].get(str(frame), [])
                    if str(v).isdigit()
                }
                frame_objects.add(object_id)
                exclusions["notVisible"][str(frame)] = sorted(frame_objects)

        exclusions["ignoredFrames"] = sorted(ignored_set)
        self._save_exclusions(dataset_dir, exclusions)

    def restore_frame_actions(
        self, dataset_dir: Path, actions: list[tuple[str, str, int | None]]
    ) -> None:
        """Remove reviewer exclusions for one or more frames (flag-only)."""
        if not actions:
            return
        exclusions = self._load_exclusions(dataset_dir)
        ignored_set = {int(v) for v in exclusions["ignoredFrames"] if str(v).isdigit()}

        for frame_id, _action, object_id in actions:
            if not frame_id.isdigit():
                raise ValueError("Frame id must be numeric.")
            frame = int(frame_id)
            ignored_set.discard(frame)
            if object_id is not None:
                frame_objects = {
                    int(v)
                    for v in exclusions["notVisible"].get(str(frame), [])
                    if str(v).isdigit()
                }
                frame_objects.discard(object_id)
                if frame_objects:
                    exclusions["notVisible"][str(frame)] = sorted(frame_objects)
                else:
                    exclusions["notVisible"].pop(str(frame), None)

        exclusions["ignoredFrames"] = sorted(ignored_set)
        self._save_exclusions(dataset_dir, exclusions)

    # -- reviewer issue actions (endpoint orchestration) -------------------
    #
    # The quality-check routes' issue-action commands, moved here from the
    # route layer: load the persisted issue list, synthesize a missing issue
    # for a frame the reviewer is excluding, resolve the dataset, apply the
    # flag-only exclusion to disk, publish, and persist the updated list.

    VALID_ISSUE_ACTIONS = ("accepted", "reannotated", "not_visible", "ignored")

    async def _resolve_dataset_dir_or_raise(self, job_id: str) -> Path:
        dataset_dir = self._dataset.find_dataset_dir(job_id)
        if dataset_dir is None or not dataset_dir.is_dir():
            raise LookupError("Annotated dataset not found for this job.")
        return dataset_dir

    async def _known_object_ids(self, job_id: str, dataset_dir: Path) -> list[int]:
        """The job's object ids: the objects table first, falling back to the
        dataset's objects manifest for legacy jobs without table rows."""
        table_objects = await self._objects.list(job_id)
        if table_objects:
            return [obj.object_id for obj in table_objects]
        return [
            int(obj["object_id"])
            for obj in self._dataset.load_objects(dataset_dir)
            if "object_id" in obj
        ]

    async def apply_issue_action(
        self, job_id: str, frame_id: str, action: str, object_id: int | None = None
    ) -> dict[str, str]:
        """Apply a reviewer action to a single flagged frame.

        Raises ``ValueError`` for invalid input and ``LookupError`` when the
        issue or dataset cannot be found.
        """
        if not frame_id.isdigit():
            raise ValueError("Frame id must be numeric.")
        if action not in self.VALID_ISSUE_ACTIONS:
            raise ValueError(f"Unsupported action: {action}")

        entry = await self.get_reannotation(job_id)
        issues = [dict(item) for item in (entry.get("issues") if entry else [])]
        issue = next((item for item in issues if item["frameId"] == frame_id), None)

        if issue is None and action in {"not_visible", "ignored"}:
            # The Review step can exclude ANY frame, not just flagged ones.
            issue = {
                "frameId": frame_id,
                "fileName": f"{frame_id}.jpg",
                "errors": [],
                "warnings": [],
                "status": "pending",
            }
            issues.append(issue)
            issues.sort(key=lambda item: item["frameId"])

        if issue is None:
            raise LookupError("Issue not found")

        if action in {"not_visible", "ignored"}:
            dataset_dir = await self._resolve_dataset_dir_or_raise(job_id)
            if action == "not_visible" and object_id is None:
                raise ValueError("objectId is required for the not-visible action.")
            if object_id is not None and object_id not in await self._known_object_ids(job_id, dataset_dir):
                raise ValueError(f"Object {object_id} is not part of this dataset.")
            self.apply_frame_actions(dataset_dir, [(frame_id, action, object_id)])
            self._dataset.publish_dataset(job_id, dataset_dir)

        issue["status"] = action
        summary = entry.get("summary") if entry else None
        await self.persist_reannotation(job_id, summary, issues)
        return {"frameId": frame_id, "status": action}

    async def apply_issue_actions_bulk(
        self, job_id: str, action: str, frame_ids: list[str], object_id: int | None = None
    ) -> dict[str, Any]:
        """Apply a review action to many frames in a single call.

        Returns ``{"status", "applied", "skipped"}``. Raises ``ValueError``
        for invalid input and ``LookupError`` when no issue can be applied.
        """
        if action not in self.VALID_ISSUE_ACTIONS:
            raise ValueError(f"Unsupported action: {action}")
        frame_ids = [str(f).strip() for f in frame_ids if str(f).strip()]
        if not frame_ids:
            raise ValueError("frameIds must not be empty.")

        entry = await self.get_reannotation(job_id)
        issues = [dict(item) for item in (entry.get("issues") if entry else [])]
        issues_by_frame = {item["frameId"]: item for item in issues}

        if action in {"not_visible", "ignored"}:
            for frame_id in frame_ids:
                if frame_id not in issues_by_frame:
                    issue = {
                        "frameId": frame_id,
                        "fileName": f"{frame_id}.jpg",
                        "errors": [],
                        "warnings": [],
                        "status": "pending",
                    }
                    issues.append(issue)
                    issues_by_frame[frame_id] = issue
            issues.sort(key=lambda item: item["frameId"])
            skipped: list[str] = []
            applied_ids = list(frame_ids)
        else:
            skipped = [frame_id for frame_id in frame_ids if frame_id not in issues_by_frame]
            applied_ids = [frame_id for frame_id in frame_ids if frame_id in issues_by_frame]
            if not applied_ids:
                missing = ", ".join(frame_ids)
                raise LookupError(f"Issue(s) not found: {missing}")

        if action in {"not_visible", "ignored"} and applied_ids:
            dataset_dir = await self._resolve_dataset_dir_or_raise(job_id)
            if action == "not_visible" and object_id is None:
                raise ValueError("objectId is required for the not-visible action.")
            self.apply_frame_actions(
                dataset_dir, [(frame_id, action, object_id) for frame_id in applied_ids]
            )
            self._dataset.publish_dataset(job_id, dataset_dir)

        for frame_id in applied_ids:
            issues_by_frame[frame_id]["status"] = action
        summary = entry.get("summary") if entry else None
        await self.persist_reannotation(job_id, summary, issues)
        return {"status": action, "applied": applied_ids, "skipped": skipped}

    async def restore_issue_actions(
        self, job_id: str, frame_ids: list[str], object_id: int | None = None
    ) -> dict[str, Any]:
        """Restore reviewer exclusions for one or more frames (back to pending).

        Returns ``{"status", "restored", "skipped"}``. Raises ``ValueError``
        for invalid input and ``LookupError`` when no issue can be restored.
        """
        frame_ids = [str(f).strip() for f in frame_ids if str(f).strip()]
        if not frame_ids:
            raise ValueError("frameIds must not be empty.")

        entry = await self.get_reannotation(job_id)
        issues = [dict(item) for item in (entry.get("issues") if entry else [])]
        issues_by_frame = {item["frameId"]: item for item in issues}

        # Frames not in the issue list are skipped (stale).
        restored_ids = [fid for fid in frame_ids if fid in issues_by_frame]
        skipped = [fid for fid in frame_ids if fid not in issues_by_frame]

        if not restored_ids:
            missing = ", ".join(frame_ids)
            raise LookupError(f"Issue(s) not found: {missing}")

        dataset_dir = await self._resolve_dataset_dir_or_raise(job_id)
        self.restore_frame_actions(
            dataset_dir, [(fid, "restore", object_id) for fid in restored_ids]
        )
        self._dataset.publish_dataset(job_id, dataset_dir)

        for fid in restored_ids:
            issues_by_frame[fid]["status"] = "pending"
        summary = entry.get("summary") if entry else None
        await self.persist_reannotation(job_id, summary, issues)
        return {"status": "pending", "restored": restored_ids, "skipped": skipped}

    async def reset_quality_check(self, job_id: str) -> dict[str, Any]:
        """Clear the reviewer's exclusions and return every issue to pending."""
        dataset_dir = await self._resolve_dataset_dir_or_raise(job_id)

        # Delete the exclusions file.
        exclusions_path = dataset_dir / "review" / "exclusions.json"
        if exclusions_path.is_file():
            exclusions_path.unlink()
        self._dataset.publish_dataset(
            job_id, dataset_dir, delete_paths=("review/exclusions.json",)
        )

        # Reset every issue's status to pending.
        entry = await self.get_reannotation(job_id)
        if entry is not None:
            issues = [dict(item) for item in (entry.get("issues") or [])]
            for item in issues:
                item["status"] = "pending"
            summary = entry.get("summary")
            await self.persist_reannotation(job_id, summary, issues)

        return {"jobId": job_id, "reset": True}


# --- Standalone debug entry point -------------------------------------------


def main() -> int:
    """Standalone entry point: ``python -m foundry_api.services.quality_service <request.json> <result.json>``."""
    if len(sys.argv) < 3:
        print("Usage: python -m foundry_api.services.quality_service <request.json> <result.json>")
        return 2

    request_path = Path(sys.argv[1])
    result_path = Path(sys.argv[2])
    request = json.loads(request_path.read_text(encoding="utf-8"))

    try:
        result = perform_quality_check(
            dataset_dir=request.get("dataset_dir", request.get("output_dir")),
            objects=request.get("objects"),
        )
    except Exception as exc:  # noqa: BLE001 - report the failure as JSON
        result = {"status": "error", "error": str(exc), "traceback": traceback.format_exc()}

    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote result to {result_path}")
    return 0 if result.get("status") == "completed" else 1


__all__ = ["QualityService", "perform_quality_check", "apply_exclusions_to_disk"]


if __name__ == "__main__":
    raise SystemExit(main())
