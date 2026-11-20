"""Pure dataset-prep helpers for the training run (extracted from training.py).

These are filesystem-only helpers (no FastAPI, no container) so they can be
unit-tested in isolation and run in a worker thread. The training *lifecycle*
lives in ``TrainingService``; this module is the blocking prep work it
dispatches to a thread.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from foundry_api.exclusions import Exclusions, load_exclusions
from foundry_api.overrides import apply_frame_overrides, load_box_overrides
from foundry_api.training_images import ensure_train_val_split, materialize_training_images


def write_json_atomically(path: Path, payload: dict[str, Any]) -> None:
    temporary_path = path.with_name(f"{path.name}.tmp")
    temporary_path.write_text(json.dumps(payload), encoding="utf-8")
    temporary_path.replace(path)


def dataset_class_names(dataset_dir: Path) -> dict[int, str]:
    """Map class_id -> class_name from the dataset's ``objects.json``."""
    objects_file = dataset_dir / "objects.json"
    if not objects_file.is_file():
        return {}
    try:
        manifest = json.loads(objects_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    if not isinstance(manifest, list):
        return {}
    names: dict[int, str] = {}
    for item in manifest:
        if not isinstance(item, dict):
            continue
        raw_class_id = item.get("class_id")
        if raw_class_id is None:
            continue
        try:
            class_id = int(raw_class_id)
        except (TypeError, ValueError):
            continue
        name = item.get("class_name")
        if isinstance(name, str) and name:
            names[class_id] = name
    return names


def class_id_remap(dataset_dir: Path) -> dict[int, int]:
    """Map the dataset's raw class ids to contiguous ``0..nc-1``."""
    return {raw: new for new, raw in enumerate(sorted(dataset_class_names(dataset_dir)))}


def _remap_label_text(text: str, remap: dict[int, int]) -> str:
    lines = []
    for line in text.splitlines():
        if not line.strip():
            lines.append(line)
            continue
        parts = line.split()
        if len(parts) >= 5:
            try:
                parts[0] = str(remap.get(int(parts[0]), int(parts[0])))
            except ValueError:
                pass
        lines.append(" ".join(parts))
    return "\n".join(lines)


def write_training_data_yaml(data_dir: Path, dataset_dir: Path) -> Path:
    """Write a ``data.yaml`` for the local dataset into ``data_dir``."""
    class_names = dataset_class_names(dataset_dir)
    remap = class_id_remap(dataset_dir)
    names = {
        remap[class_id]: class_names.get(class_id, f"class_{class_id}")
        for class_id in sorted(class_names)
    }
    config = {
        "path": str(data_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(names),
        "names": names,
    }
    data_yaml = data_dir / "data.yaml"
    data_yaml.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return data_yaml


def preview_size(dataset_dir: Path) -> tuple[int, int]:
    """Frame size from the first preview image, or ``(0, 0)`` when unknown."""
    previews = dataset_dir / "previews"
    first = next(iter(sorted(previews.glob("*.jpg"))), None) if previews.is_dir() else None
    if first is None:
        return 0, 0
    from PIL import Image

    with Image.open(first) as img:
        return img.size


def effective_label_text(
    dataset_dir: Path,
    label_file: Path,
    overrides: dict[str, Any],
    exclusions: Exclusions,
    width: int,
    height: int,
) -> str | None:
    """The YOLO label text training should use for one frame, or ``None``
    when the frame contributes nothing (ignored, or every box removed).

    Applies, in order: the reviewer's *ignored frame* flag, then box overrides
    merged with *not visible* objects (a ``null`` override drops the object).
    The dataset files themselves are never modified.
    """
    frame_key = label_file.stem
    frame = int(frame_key)
    if frame in exclusions.ignored_frames:
        return None
    frame_overrides = dict(overrides.get(frame_key) or {})
    hidden = exclusions.hidden_objects(frame)
    if hidden and not (width and height):
        # Never silently train on an object the reviewer marked not visible.
        raise RuntimeError(
            f"Cannot apply the reviewer's not-visible exclusions to frame {frame_key}: "
            "the dataset has no preview images to read the frame size from."
        )
    for object_id in hidden:
        frame_overrides[str(object_id)] = None
    if frame_overrides and width and height:
        text = apply_frame_overrides(dataset_dir, frame, frame_overrides, width, height)
        return text or None
    return label_file.read_text(encoding="utf-8")


def copy_dataset_labels(dataset_dir: Path, data_dir: Path) -> tuple[int, set[int]]:
    """Copy the dataset's YOLO labels into the training data dir, applying
    box overrides and reviewer exclusions (without touching the dataset)."""
    labels_dir = dataset_dir / "labels"
    if not labels_dir.is_dir():
        raise RuntimeError("The dataset contains no label files to train on")

    overrides = load_box_overrides(dataset_dir)
    exclusions = load_exclusions(dataset_dir)
    out_labels = data_dir / "labels"
    out_labels.mkdir(parents=True, exist_ok=True)

    remap = class_id_remap(dataset_dir)
    width, height = preview_size(dataset_dir)

    written = 0
    kept_frames: set[int] = set()
    for label_file in sorted(labels_dir.glob("*.txt")):
        text = effective_label_text(dataset_dir, label_file, overrides, exclusions, width, height)
        if text is None:
            continue
        (out_labels / label_file.name).write_text(_remap_label_text(text, remap), encoding="utf-8")
        written += 1
        kept_frames.add(int(label_file.stem))
    return written, kept_frames


def copy_version_labels(version_dir: Path, data_dir: Path) -> int:
    """Copy a published version's labels into the training data dir, with the class ids made contiguous.

    The labels are final (corrections and exclusions were applied when the version was published), so nothing is
    recomputed here. The version's own train/validation split is copied next to them for the split step.
    """
    labels_dir = version_dir / "labels"
    if not labels_dir.is_dir():
        raise RuntimeError("The version contains no label files to train on")
    out_labels = data_dir / "labels"
    out_labels.mkdir(parents=True, exist_ok=True)
    remap = class_id_remap(version_dir)
    written = 0
    for label_file in sorted(labels_dir.glob("*.txt")):
        text = label_file.read_text(encoding="utf-8")
        (out_labels / label_file.name).write_text(_remap_label_text(text, remap), encoding="utf-8")
        written += 1
    split_file = version_dir / "split.json"
    if split_file.is_file():
        (data_dir / "split.json").write_text(split_file.read_text(encoding="utf-8"), encoding="utf-8")
    return written


__all__ = [
    "copy_version_labels",
    "write_json_atomically",
    "dataset_class_names",
    "class_id_remap",
    "write_training_data_yaml",
    "copy_dataset_labels",
    "effective_label_text",
    "preview_size",
    "materialize_training_images",
    "ensure_train_val_split",
]
