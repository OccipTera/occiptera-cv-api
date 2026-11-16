"""The review index (plan 06 §3.2): everything the Review view needs, in one small document.

Workers write ``review/index.json`` next to the dataset after tracking and after a
re-anchor. The API then answers review requests from this document and the small
overrides document, without ever downloading masks or previews.

    {"version": 1, "frameCount": 300, "width": 1280, "height": 720,
     "objects": {"1": 0, "2": 1},                      # object id -> class id
     "frames": {"000000": [{"objectId": 1, "bbox": [x, y, w, h]}, ...]}}

Boxes are derived from the masks with the same rule training and the quality check
use (``overrides.frame_boxes``), so the editor shows exactly what training will see.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from foundry_api.overrides import _MASK_NAME, _class_by_object, _mask_bbox

INDEX_KEY = "review/index.json"
VERSION = 1


def _preview_size(dataset_dir: Path) -> tuple[int, int] | None:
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


def build_review_index(dataset_dir: Path | str) -> dict[str, Any]:
    """Scan a dataset directory once and return its review index."""
    root = Path(dataset_dir)
    class_by_object = _class_by_object(root)
    labels = root / "labels"
    frame_count = sum(1 for _ in labels.glob("*.txt")) if labels.is_dir() else 0
    frames: dict[str, list[dict[str, Any]]] = {}
    masks_dir = root / "masks"
    if masks_dir.is_dir():
        for mask_path in sorted(masks_dir.glob("*_obj*.png")):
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
            frames.setdefault(match.group(1), []).append(
                {"objectId": object_id, "bbox": [x1, y1, x2 - x1, y2 - y1]}
            )
    size = _preview_size(root)
    return {
        "version": VERSION,
        "frameCount": frame_count,
        "width": size[0] if size else None,
        "height": size[1] if size else None,
        "objects": {str(k): v for k, v in sorted(class_by_object.items())},
        "frames": frames,
    }


def update_review_index(dataset_dir: Path | str, first: int, last: int) -> Path | None:
    """Refresh the boxes of frames ``first..last`` in an existing index, from the masks on disk.

    For a dataset that was only partly downloaded (a re-anchor of a late range).
    Returns the index path, or ``None`` when there is no index to update.
    """
    root = Path(dataset_dir)
    target = root / INDEX_KEY
    try:
        index = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(index, dict) or index.get("version") != VERSION:
        return None
    class_by_object = _class_by_object(root)
    frames: dict[str, list[dict[str, Any]]] = index.setdefault("frames", {})
    for key in [k for k in frames if first <= int(k) <= last]:
        del frames[key]
    for mask_path in sorted((root / "masks").glob("*_obj*.png")):
        match = _MASK_NAME.match(mask_path.name)
        if match is None or not first <= int(match.group(1)) <= last:
            continue
        object_id = int(match.group(2))
        if class_by_object.get(object_id) is None:
            continue
        bbox = _mask_bbox(mask_path)
        if bbox is None:
            continue
        x1, y1, x2, y2 = bbox
        frames.setdefault(match.group(1), []).append({"objectId": object_id, "bbox": [x1, y1, x2 - x1, y2 - y1]})
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(index, separators=(",", ":")), encoding="utf-8")
    temporary.replace(target)
    return target


def write_review_index(dataset_dir: Path | str) -> Path:
    """Build the index and write it to ``review/index.json`` under the dataset."""
    root = Path(dataset_dir)
    index = build_review_index(root)
    target = root / INDEX_KEY
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(index, separators=(",", ":")), encoding="utf-8")
    temporary.replace(target)
    return target
