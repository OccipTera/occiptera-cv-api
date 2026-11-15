"""Pure helpers for the in-app Review step's per-frame box overrides.

The Review step lets the user move, resize or delete a tracked object's box
on individual frames. Edits are stored in ``review/box_overrides.json`` under
the dataset directory, keyed by zero-padded frame and object id::

    {"000007": {"1": [x, y, w, h], "2": null}}

``null`` means the box was deleted on that frame. All coordinates are
source-video pixels. The raw dataset artifacts (``masks/``, ``labels/``,
``previews/``, ``objects.json``) are never modified by review edits — the
overrides are applied at training time by ``apply_frame_overrides``.

This module is intentionally dependency-light (PIL + numpy + stdlib, no
FastAPI) so it can be unit-tested in isolation and reused by the training
prep path.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

OVERRIDES_FILENAME = "box_overrides.json"

# ``masks/{frame:06d}_obj{id}.png`` — the object id comes from the filename,
# which is the only reliable per-frame object identity (YOLO label lines
# carry no object id).
_MASK_NAME = re.compile(r"^(\d{6})_obj(\d+)\.png$")


def _overrides_path(dataset_dir: Path | str) -> Path:
    return Path(dataset_dir) / "review" / OVERRIDES_FILENAME


def load_box_overrides(dataset_dir: Path | str) -> dict[str, dict[str, Any]]:
    """Read the per-frame box overrides for a dataset.

    Returns ``{}`` when the file is missing or malformed so a corrupt
    overrides file can never break training or the review view.
    """
    path = _overrides_path(dataset_dir)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    if not isinstance(data, dict):
        return {}
    return data


def save_box_override(
    dataset_dir: Path | str,
    frame: int,
    object_id: int,
    bbox: list[float] | None,
) -> None:
    """Persist a single box override (or deletion) atomically.

    ``bbox`` is ``[x, y, w, h]`` in source-video pixels, or ``None`` to
    delete the box for ``object_id`` on ``frame``. The file is written to a
    temp file in the same directory and moved into place with
    ``os.replace`` so a crash mid-write can never corrupt it. A frame entry
    that becomes empty is dropped entirely.
    """
    path = _overrides_path(dataset_dir)
    overrides = load_box_overrides(dataset_dir)
    frame_key = f"{int(frame):06d}"
    object_key = str(int(object_id))

    frame_map = overrides.get(frame_key)
    if not isinstance(frame_map, dict):
        frame_map = {}
    if bbox is None:
        frame_map.pop(object_key, None)
    else:
        frame_map[object_key] = [float(v) for v in bbox]
    if frame_map:
        overrides[frame_key] = frame_map
    else:
        overrides.pop(frame_key, None)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{OVERRIDES_FILENAME}.tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(overrides, handle, indent=2)
        os.replace(str(tmp_path), str(path))
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def merge_box_overrides(
    overrides: dict[str, dict[str, Any]],
    frames: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Merge per-frame changes into an override map (pure; returns a new map).

    ``frames`` maps zero-padded frame keys (``"000007"``) to object maps
    (``{"1": [x, y, w, h], "2": null}``). ``null`` deletes; a frame left empty
    is dropped. Validation of ranges and bounds is the caller's job; the shape
    of each bbox is checked here.
    """
    merged_all = {key: dict(value) for key, value in overrides.items() if isinstance(value, dict)}
    for frame_key, frame_map in frames.items():
        if not isinstance(frame_map, dict):
            raise ValueError(f"Frame {frame_key} must be an object map.")
        existing = merged_all.get(frame_key)
        merged = dict(existing) if isinstance(existing, dict) else {}
        for object_key, bbox in frame_map.items():
            if bbox is None:
                merged.pop(str(object_key), None)
            else:
                if (
                    not isinstance(bbox, (list, tuple))
                    or len(bbox) != 4
                    or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in bbox)
                ):
                    raise ValueError(
                        f"Object {object_key} on frame {frame_key} must have a [x, y, w, h] bbox."
                    )
                merged[str(object_key)] = [float(v) for v in bbox]
        if merged:
            merged_all[frame_key] = merged
        else:
            merged_all.pop(frame_key, None)
    return merged_all


def save_box_overrides_bulk(
    dataset_dir: Path | str,
    frames: dict[str, dict[str, Any]],
) -> None:
    """Apply a full set of per-frame override changes in ONE atomic write.

    See :func:`merge_box_overrides` for the merge rules. The file is written
    once at the end instead of once per edit (Issue 10D: N round-trips -> 1).
    """
    path = _overrides_path(dataset_dir)
    overrides = merge_box_overrides(load_box_overrides(dataset_dir), frames)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{OVERRIDES_FILENAME}.tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(overrides, handle, indent=2)
        os.replace(str(tmp_path), str(path))
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


# A mask pixel is foreground when its value is above this. The workers write
# binary 0/255 masks and derive their YOLO boxes with ``> 0`` (workers/common.py
# ``mask_to_bbox``); every reader here uses the same rule so a box, a quality
# check and a training label always agree.
MASK_FOREGROUND_THRESHOLD = 0


def _mask_bbox(mask_path: Path) -> tuple[int, int, int, int] | None:
    """Pixel bbox ``(x1, y1, x2, y2)`` (x2/y2 exclusive) of a mask PNG.

    Same math as ``mask_to_bbox`` in ``workers/common.py``.
    """
    with Image.open(mask_path) as image:
        mask = np.asarray(image)
    ys, xs = np.where(mask > MASK_FOREGROUND_THRESHOLD)
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def _yolo_line(class_id: int, bbox: tuple[float, float, float, float], width: int, height: int) -> str:
    """``<class_id> <cx> <cy> <bw> <bh>`` at 6 dp — same conversion as
    ``bbox_to_yolo`` + ``format_yolo_line`` in ``workers/common.py``."""
    x1, y1, x2, y2 = bbox
    cx = ((x1 + x2) / 2) / width
    cy = ((y1 + y2) / 2) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def _class_by_object(dataset_dir: Path) -> dict[int, int]:
    """Map object id -> class id from the dataset's ``objects.json``."""
    objects_file = dataset_dir / "objects.json"
    if not objects_file.is_file():
        return {}
    try:
        manifest = json.loads(objects_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    if not isinstance(manifest, list):
        return {}
    class_by_object: dict[int, int] = {}
    for item in manifest:
        if isinstance(item, dict) and "object_id" in item and "class_id" in item:
            try:
                class_by_object[int(item["object_id"])] = int(item["class_id"])
            except (TypeError, ValueError):
                continue
    return class_by_object


def frame_boxes(dataset_dir: Path | str, frame: int) -> list[dict[str, Any]]:
    """Per-object boxes for one frame, mask-anchored (plan D2).

    Returns ``[{"objectId": int, "bbox": [x, y, w, h]}, ...]`` in source-video
    pixels, one entry per object that has a mask file
    ``masks/{frame:06d}_obj{id}.png`` on this frame. The object id comes from
    the mask filename — the only reliable per-frame object identity (YOLO label
    lines carry no object id, and two objects may share a class). This is the
    same mask-reading the label rebuild uses, exposed for the review view so
    the editor renders exactly the boxes training will consume.
    """
    dataset_dir = Path(dataset_dir)
    frame_name = f"{int(frame):06d}"
    masks_dir = dataset_dir / "masks"
    if not masks_dir.is_dir():
        return []
    class_by_object = _class_by_object(dataset_dir)
    boxes: list[dict[str, Any]] = []
    for mask_path in sorted(masks_dir.glob(f"{frame_name}_obj*.png")):
        match = _MASK_NAME.match(mask_path.name)
        if match is None:
            continue
        object_id = int(match.group(2))
        if class_by_object.get(object_id) is None:
            continue
        bbox = _mask_bbox(mask_path)
        if bbox is None:
            continue
        x1, y1, x2, y2 = bbox
        boxes.append({"objectId": object_id, "bbox": [x1, y1, x2 - x1, y2 - y1]})
    return boxes


def apply_frame_overrides(
    dataset_dir: Path | str,
    frame: int,
    overrides_for_frame: dict[str, Any],
    width: int,
    height: int,
) -> str:
    """Rebuild one frame's YOLO label text with the given box overrides.

    Mask-anchored (plan D2): for each object that has a mask file
    ``masks/{frame:06d}_obj{id}.png`` on this frame, the object's current
    pixel box is read from the mask (object identity comes from the mask
    filename) and its ``class_id`` from ``objects.json``. An override
    ``[x, y, w, h]`` replaces the box; ``null`` drops the object (no label
    line); no override keeps the mask-derived box.

    Line order and the file's exact line endings are preserved from the
    existing ``labels/{frame:06d}.txt``, so with an empty override set the
    output is byte-identical to the existing label file. Returns the label
    text (the caller decides where to write it).

    Raises ``ValueError`` when a mask or its class metadata is missing and
    the frame cannot be rebuilt.
    """
    dataset_dir = Path(dataset_dir)
    frame_name = f"{int(frame):06d}"
    label_path = dataset_dir / "labels" / f"{frame_name}.txt"
    if not label_path.is_file():
        return ""

    raw = label_path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    # Preserve the original line endings exactly (worker-written files have
    # no trailing newline; quality-check rebuilds end with one).
    line_ending = "\r\n" if "\r\n" in raw else "\n"
    trailing_newline = raw.endswith(("\n", "\r"))

    class_by_object = _class_by_object(dataset_dir)
    masks_dir = dataset_dir / "masks"

    # Pre-compute each mask's current pixel box once (the expensive part:
    # one PNG decode per object on this frame).
    mask_boxes: dict[int, tuple[int, int, int, int]] = {}
    for mask_path in sorted(masks_dir.glob(f"{frame_name}_obj*.png")):
        match = _MASK_NAME.match(mask_path.name)
        if match is None:
            continue
        object_id = int(match.group(2))
        if class_by_object.get(object_id) is None:
            continue
        bbox = _mask_bbox(mask_path)
        if bbox is not None:
            mask_boxes[object_id] = bbox

    def _matches_line(bbox: tuple[int, int, int, int], cx: float, cy: float, bw: float, bh: float) -> bool:
        """Whether a mask's pixel box produced this label line.

        The line was written from this mask's box via the 6-dp YOLO
        normalization, so the boxes agree up to that rounding (a sub-pixel
        tolerance absorbs it even for very large frames).
        """
        x1, y1, x2, y2 = bbox
        return (
            abs(((x1 + x2) / 2) / width - cx) <= 1e-6
            and abs(((y1 + y2) / 2) / height - cy) <= 1e-6
            and abs((x2 - x1) / width - bw) <= 1e-6
            and abs((y2 - y1) / height - bh) <= 1e-6
        )

    new_lines: list[str] = []
    for line in lines:
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) < 5:
            # Malformed line: keep it verbatim rather than corrupt the label.
            new_lines.append(line)
            continue
        class_id = parts[0]
        try:
            line_class = int(class_id)
            cx, cy, bw, bh = (float(v) for v in parts[1:5])
        except ValueError:
            new_lines.append(line)
            continue

        # Find the mask that produced this line: same class, and the mask's
        # current box matches the line's box (within YOLO rounding).
        matched = False
        for object_id in sorted(mask_boxes):
            if class_by_object[object_id] != line_class:
                continue
            bbox = mask_boxes[object_id]
            if not _matches_line(bbox, cx, cy, bw, bh):
                continue
            override = overrides_for_frame.get(str(object_id))
            if str(object_id) not in overrides_for_frame:
                new_lines.append(_yolo_line(line_class, bbox, width, height))
            elif override is None:
                pass  # null: box deleted on this frame -> no label line
            else:
                # The override is [x, y, w, h]; _yolo_line wants (x1, y1, x2, y2).
                x, y, w, h = (float(v) for v in override)
                new_lines.append(_yolo_line(line_class, (x, y, x + w, y + h), width, height))
            matched = True
            break
        if not matched:
            # No matching mask (deleted by a quality-check action or a
            # metadata mismatch): keep the original line verbatim.
            new_lines.append(line)

    text = line_ending.join(new_lines)
    if trailing_newline and new_lines:
        text += line_ending
    return text


__all__ = [
    "OVERRIDES_FILENAME",
    "load_box_overrides",
    "save_box_override",
    "save_box_overrides_bulk",
    "merge_box_overrides",
    "frame_boxes",
    "apply_frame_overrides",
]
