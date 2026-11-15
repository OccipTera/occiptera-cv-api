"""The dataset quality check itself (plan 06 §3.6): pure file work, no services.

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

    python -m foundry_api.quality_check <request.json> <result.json>

where ``request.json`` is ``{"dataset_dir": "...", "objects": [ ... ]}``.
"""

from __future__ import annotations

import json
import logging
import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from foundry_api.config.tunables import get_tunables
from foundry_api.overrides import MASK_FOREGROUND_THRESHOLD

logger = logging.getLogger(__name__)

# --- Thresholds (tunable) -------------------------------------------------
MIN_MASK_PIXELS = get_tunables().qc_min_mask_pixels          # masks smaller than this are suspect
MAX_MASK_AREA_RATIO = get_tunables().qc_max_mask_area_ratio     # a single mask covering >70% of the frame
CENTER_JUMP_RATIO = get_tunables().qc_center_jump_ratio       # center moving >35% of the diagonal is a jump
AREA_CHANGE_RATIO = get_tunables().qc_area_change_ratio       # >60% area change between frames is a jump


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
        raw_obj_id = obj.get("object_id")
        raw_class_id = obj.get("class_id")
        if raw_obj_id is None or raw_class_id is None:
            continue
        try:
            class_by_object[int(raw_obj_id)] = int(raw_class_id)
        except (TypeError, ValueError):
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


def main() -> int:
    """Standalone entry point: ``python -m foundry_api.quality_check <request.json> <result.json>``."""
    if len(sys.argv) < 3:
        print("Usage: python -m foundry_api.quality_check <request.json> <result.json>")
        return 2

    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    result_path = Path(sys.argv[2])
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


if __name__ == "__main__":
    raise SystemExit(main())
