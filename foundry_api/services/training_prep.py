"""Pure dataset-prep helpers for the training run (extracted from training.py).

These are filesystem-only helpers (no FastAPI, no container) so they can be
unit-tested in isolation and run in a worker thread. The training *lifecycle*
lives in ``TrainingService``; this module is the blocking prep work it
dispatches to a thread.
"""

from __future__ import annotations

import json
import random
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable

import yaml

from foundry_api.exclusions import Exclusions, load_exclusions
from foundry_api.overrides import apply_frame_overrides, load_box_overrides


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
        try:
            class_id = int(item.get("class_id"))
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


def materialize_training_images(
    data_dir: Path,
    video_path: Path,
    progress: Callable[[int, int], Any] | None = None,
) -> tuple[int, Any]:
    """Rebuild YOLO training images from the original source video."""
    labels_dir = data_dir / "labels"
    label_files = sorted(labels_dir.glob("*.txt")) if labels_dir.is_dir() else []
    if not label_files:
        raise RuntimeError("The dataset contains no label files to train on")

    frame_targets: dict[int, list[Path]] = {}
    for label_file in label_files:
        frame_index = int(label_file.stem)
        image_path = data_dir / "images" / Path(label_file.name).with_suffix(".jpg")
        frame_targets.setdefault(frame_index, []).append(image_path)

    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open local source video: {video_path}")

    total_frames = len(frame_targets)
    remaining = set(frame_targets)
    written = 0
    frames_done = 0
    frame_index = 0
    last_tick = None
    try:
        while remaining:
            ok, frame = capture.read()
            if not ok:
                break
            targets = frame_targets.get(frame_index)
            if targets:
                for target in targets:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(target), frame):
                        raise RuntimeError(f"Could not write training image: {target}")
                    written += 1
                remaining.remove(frame_index)
                frames_done += 1
                if progress is not None:
                    last_tick = progress(frames_done, total_frames)
            frame_index += 1
    finally:
        capture.release()

    if remaining:
        missing = ", ".join(str(index) for index in sorted(remaining)[:5])
        raise RuntimeError(
            "The local source video does not contain all annotated frames "
            f"required by the dataset (missing frame indices: {missing})"
        )
    return written, last_tick


def ensure_train_val_split(data_dir: Path, data_yaml: Path) -> tuple[int, bool]:
    """Create Ultralytics-required train/val directories from exported labels."""
    try:
        config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise RuntimeError(f"Could not read Ultralytics dataset configuration: {exc}") from exc
    if not isinstance(config, dict):
        raise RuntimeError("Ultralytics dataset configuration must be a YAML mapping")

    labels_root = data_dir / "labels"
    labels = sorted(labels_root.rglob("*.txt")) if labels_root.is_dir() else []
    if not labels:
        raise RuntimeError(f"No YOLO annotation files were found under {labels_root}")

    pairs: list[tuple[Path, Path]] = []
    for label in labels:
        relative_label = label.relative_to(labels_root)
        image = (data_dir / "images" / relative_label).with_suffix(".jpg")
        if not image.is_file():
            raise RuntimeError(
                f"Training image is missing for annotation '{label.relative_to(data_dir)}'"
            )
        pairs.append((image, label))

    indices = list(range(len(pairs)))
    random.Random(42).shuffle(indices)
    if len(indices) == 1:
        train_indices = val_indices = indices
        independent_validation = False
    else:
        val_count = min(len(indices) - 1, max(1, round(len(indices) * 0.2)))
        val_indices = indices[:val_count]
        train_indices = indices[val_count:]
        independent_validation = True

    staging_dir = Path(tempfile.mkdtemp(prefix=".training-split-", dir=data_dir))
    try:
        for subset, subset_indices in (("train", train_indices), ("val", val_indices)):
            for index in subset_indices:
                image, label = pairs[index]
                relative_stem = label.relative_to(labels_root).with_suffix("")
                if relative_stem.parts[0].lower() in {"train", "val", "valid", "test"}:
                    relative_stem = Path(*relative_stem.parts[1:])
                staged_image = staging_dir / "images" / subset / relative_stem.with_suffix(".jpg")
                staged_label = staging_dir / "labels" / subset / relative_stem.with_suffix(".txt")
                staged_image.parent.mkdir(parents=True, exist_ok=True)
                staged_label.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(image, staged_image)
                shutil.copy2(label, staged_label)

        for directory_name in ("images", "labels"):
            source = data_dir / directory_name
            if source.exists():
                shutil.rmtree(source)
            (staging_dir / directory_name).replace(source)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)

    config["path"] = str(data_dir.resolve())
    config["train"] = "images/train"
    config["val"] = "images/val"
    data_yaml.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return len(val_indices), independent_validation


__all__ = [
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
