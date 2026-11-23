"""Pure converters that turn a frozen dataset version folder into export layouts.

A version folder (see ``version_build.py``) holds, per kept frame: ``labels/{frame:06d}.txt`` with the
final YOLO rows in raw class ids, ``masks/{frame:06d}_obj{id}.png`` with the binary full-frame masks of
the objects still visible, plus ``objects.json``, ``split.json`` and ``manifest.json``. The converters
here read that folder and write YOLO, COCO, Pascal VOC and mask-PNG layouts into a caller-chosen output
folder. They never touch the version, never write images (the caller adds the frames cut from the video)
and never zip anything.

Boxes are in source-video pixels before normalisation: the YOLO values are multiplied by the manifest's
frame width/height. The contiguous-id rule is the one from ``training_prep`` and is reused, not copied.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import yaml

from cvf_core.domain.training_prep import class_id_remap, dataset_class_names

SPLITS = ("train", "val")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _frame_size(version_dir: Path) -> tuple[int, int]:
    manifest = _read_json(version_dir / "manifest.json")
    frame = manifest.get("frame") or {}
    return int(frame.get("width") or 0), int(frame.get("height") or 0)


def _split_frames(version_dir: Path) -> dict[str, list[int]]:
    split = _read_json(version_dir / "split.json")
    return {name: [int(f) for f in split.get(name) or []] for name in SPLITS}


def _label_rows(version_dir: Path, frame: int) -> list[tuple[int, float, float, float, float]]:
    """The frame's final YOLO rows as ``(class_id, cx, cy, w, h)`` in normalised values."""
    label_file = version_dir / "labels" / f"{frame:06d}.txt"
    rows: list[tuple[int, float, float, float, float]] = []
    for line in label_file.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 5:
            rows.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
    return rows


def _pixels(row: tuple[int, float, float, float, float], width: int, height: int) -> tuple[int, float, float, float, float, float]:
    """One YOLO row as ``(class_id, x, y, w, h)`` in pixels, clamped to the frame."""
    class_id, cx, cy, w, h = row
    x1 = (cx - w / 2) * width
    y1 = (cy - h / 2) * height
    x2 = (cx + w / 2) * width
    y2 = (cy + h / 2) * height
    x1 = max(0.0, min(float(width), x1))
    y1 = max(0.0, min(float(height), y1))
    x2 = max(0.0, min(float(width), x2))
    y2 = max(0.0, min(float(height), y2))
    return class_id, x1, y1, x2 - x1, y2 - y1, (x2 - x1) * (y2 - y1)


def _object_class(version_dir: Path) -> dict[int, int]:
    objects = _read_json(version_dir / "objects.json")
    return {int(o["object_id"]): int(o["class_id"]) for o in objects if isinstance(o, dict) and "object_id" in o and "class_id" in o}


def _mask_paths(version_dir: Path, frame: int) -> dict[int, Path]:
    """The frame's kept masks as ``object_id -> path`` (only objects still visible)."""
    masks_dir = version_dir / "masks"
    return {
        int(path.name.rsplit("_obj", 1)[1].removesuffix(".png")): path
        for path in sorted(masks_dir.glob(f"{frame:06d}_obj*.png"))
    }


def _data_yaml(version_dir: Path) -> dict[str, Any]:
    names = dataset_class_names(version_dir)
    remap = class_id_remap(version_dir)
    return {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "nc": len(names),
        "names": {remap[cid]: names[cid] for cid in sorted(names)},
    }


def export_yolo(version_dir: Path, out_dir: Path) -> None:
    """``labels/{split}/{frame}.txt`` with contiguous class ids, plus ``data.yaml``."""
    version_dir = Path(version_dir)
    out_dir = Path(out_dir)
    remap = class_id_remap(version_dir)
    for split, frames in _split_frames(version_dir).items():
        for frame in frames:
            text = "\n".join(
                f"{remap.get(cid, cid)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
                for cid, cx, cy, w, h in _label_rows(version_dir, frame)
            )
            target = out_dir / "labels" / split / f"{frame:06d}.txt"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text + "\n" if text else "", encoding="utf-8")
    (out_dir / "data.yaml").write_text(yaml.safe_dump(_data_yaml(version_dir), sort_keys=False, allow_unicode=True), encoding="utf-8")


def export_coco(version_dir: Path, out_dir: Path) -> None:
    """``annotations/instances_{split}.json`` with pixel bboxes, areas and ``iscrowd: 0``."""
    version_dir = Path(version_dir)
    out_dir = Path(out_dir)
    width, height = _frame_size(version_dir)
    names = dataset_class_names(version_dir)
    remap = class_id_remap(version_dir)
    categories = [{"id": remap[cid], "name": names[cid], "supercategory": ""} for cid in sorted(names)]
    for split, frames in _split_frames(version_dir).items():
        images = [{"id": frame, "file_name": f"images/{split}/{frame:06d}.jpg", "width": width, "height": height} for frame in frames]
        annotations: list[dict[str, Any]] = []
        for frame in frames:
            for cid, x, y, w, h, area in (_pixels(row, width, height) for row in _label_rows(version_dir, frame)):
                annotations.append({
                    "id": len(annotations) + 1,
                    "image_id": frame,
                    "category_id": remap.get(cid, cid),
                    "bbox": [x, y, w, h],
                    "area": area,
                    "iscrowd": 0,
                })
        _write_json(out_dir / "annotations" / f"instances_{split}.json", {
            "images": images,
            "categories": categories,
            "annotations": annotations,
        })


def export_voc(version_dir: Path, out_dir: Path) -> None:
    """``Annotations/{frame}.xml`` per frame plus ``ImageSets/Main/{split}.txt``."""
    version_dir = Path(version_dir)
    out_dir = Path(out_dir)
    width, height = _frame_size(version_dir)
    names = dataset_class_names(version_dir)
    for split, frames in _split_frames(version_dir).items():
        for frame in frames:
            key = f"{frame:06d}"
            parts = [
                "<annotation>",
                f'  <folder>images/{split}</folder>',
                f"  <filename>{key}.jpg</filename>",
                "  <size>",
                f"    <width>{width}</width>",
                f"    <height>{height}</height>",
                "    <depth>3</depth>",
                "  </size>",
            ]
            for cid, x, y, w, h, _area in (_pixels(row, width, height) for row in _label_rows(version_dir, frame)):
                parts += [
                    "  <object>",
                    f"    <name>{names.get(cid, f'class_{cid}')}</name>",
                    "    <pose>Unspecified</pose>",
                    "    <truncated>0</truncated>",
                    "    <difficult>0</difficult>",
                    "    <bndbox>",
                    f"      <xmin>{x:.1f}</xmin>",
                    f"      <ymin>{y:.1f}</ymin>",
                    f"      <xmax>{x + w:.1f}</xmax>",
                    f"      <ymax>{y + h:.1f}</ymax>",
                    "    </bndbox>",
                    "  </object>",
                ]
            parts.append("</annotation>")
            target = out_dir / "Annotations" / f"{key}.xml"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text('<?xml version="1.0" encoding="UTF-8"?>\n' + "\n".join(parts) + "\n", encoding="utf-8")
        listing = out_dir / "ImageSets" / "Main" / f"{split}.txt"
        listing.parent.mkdir(parents=True, exist_ok=True)
        listing.write_text("\n".join(f"{frame:06d}" for frame in frames) + ("\n" if frames else ""), encoding="utf-8")


def export_masks(version_dir: Path, out_dir: Path) -> None:
    """Kept masks copied as ``masks/{split}/{frame}_obj{id}.png``, plus ``classes.json``."""
    version_dir = Path(version_dir)
    out_dir = Path(out_dir)
    object_class = _object_class(version_dir)
    for split, frames in _split_frames(version_dir).items():
        for frame in frames:
            for object_id, source in _mask_paths(version_dir, frame).items():
                target = out_dir / "masks" / split / source.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
    names = dataset_class_names(version_dir)
    remap = class_id_remap(version_dir)
    _write_json(out_dir / "classes.json", {
        "objects": {str(oid): remap.get(cid, cid) for oid, cid in sorted(object_class.items())},
        "names": {str(remap[cid]): names[cid] for cid in sorted(names)},
    })


__all__ = ["export_yolo", "export_coco", "export_voc", "export_masks"]
