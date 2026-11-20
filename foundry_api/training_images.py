"""Rebuilding YOLO training images from the original source video.

Kept free of API-only imports so the training worker can use it: the API never
decodes video (plan 07), the worker that trains does. ``cv2`` is imported only
when images are actually extracted.
"""

from __future__ import annotations

import json
import random
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable

import yaml

from foundry_api.config.tunables import get_tunables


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


def _published_split(data_dir: Path, pairs: list[tuple[Path, Path]], labels_root: Path) -> tuple[list[int], list[int]] | None:
    """Train and validation positions from the version's ``split.json`` next to the data, or None when there is none."""
    path = data_dir / "split.json"
    if not path.is_file():
        return None
    try:
        split = json.loads(path.read_text(encoding="utf-8"))
        train_frames = {int(f) for f in split["train"]}
        val_frames = {int(f) for f in split["val"]}
    except (OSError, ValueError, KeyError, TypeError):
        return None
    train, val = [], []
    for position, (_, label) in enumerate(pairs):
        stem = label.relative_to(labels_root).with_suffix("").name
        if not stem.isdigit():
            continue
        frame = int(stem)
        if frame in val_frames:
            val.append(position)
        if frame in train_frames:
            train.append(position)
    return (train, val) if train and val else None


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
    tunables = get_tunables()
    random.Random(tunables.training_split_seed).shuffle(indices)
    published = _published_split(data_dir, pairs, labels_root)
    if published is not None:
        # A published version fixed its split when it was made, so every model trained on it sees the same validation frames.
        train_indices, val_indices = published
        independent_validation = set(train_indices).isdisjoint(val_indices)
    elif len(indices) == 1:
        train_indices = val_indices = indices
        independent_validation = False
    else:
        val_count = min(len(indices) - 1, max(1, round(len(indices) * tunables.training_val_fraction)))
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


__all__ = ["materialize_training_images", "ensure_train_val_split"]
