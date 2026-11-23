"""Build one frozen dataset version from a job's draft dataset in storage.

A version holds the final answer for every frame the user kept: the label files with the user's box overrides and
"not visible" marks already applied, the masks of the objects still visible on those frames, the objects list, the
train/validation split and a manifest. Ignored frames are not in it. The draft is only read, never changed, and the
version is written under its own prefix in its own container, so later edits and re-tracking cannot reach it.

Blocking storage calls and image reads: run it in a worker thread.
"""

from __future__ import annotations

import json
import random
import re
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from cvf_core.blob import keys
from cvf_core.domain.training_prep import effective_label_text
from foundry_api import corrections

_LABEL = re.compile(r"^labels/(\d{6})\.txt$")
_MASK = re.compile(r"^masks/(\d{6})_obj(\d+)\.png$")


class NothingToPublish(Exception):
    """Every frame is excluded, or no frame has a label, so there is nothing to put in a version."""


def split_frames(frames: list[int], val_share: float, seed: int) -> dict[str, Any]:
    """A seeded train/validation split of the kept frames. One frame goes to both lists."""
    ordered = sorted(frames)
    if len(ordered) == 1:
        return {"seed": seed, "valShare": val_share, "train": ordered, "val": ordered}
    indices = list(range(len(ordered)))
    random.Random(seed).shuffle(indices)
    val_count = min(len(ordered) - 1, max(1, round(len(ordered) * val_share)))
    val = sorted(ordered[i] for i in indices[:val_count])
    train = sorted(ordered[i] for i in indices[val_count:])
    return {"seed": seed, "valShare": val_share, "train": train, "val": val}


def _read_json(blob, container: str, key: str) -> Any:
    try:
        return json.loads(blob.download_bytes(container, key))
    except (FileNotFoundError, ValueError):
        return None


def build_version(
    blob,
    *,
    dataset_container: str,
    version_container: str,
    job_id: str,
    version_id: str,
    number: int,
    val_share: float,
    seed: int,
    video_file: str = "",
    video_etag: str = "",
    source: str = "draft",
    workers: int = 16,
) -> dict[str, Any]:
    """Write the version's files and return its manifest (also stored as ``manifest.json``)."""
    prefix = keys.dataset_prefix(job_id)
    vprefix = keys.version_prefix(job_id, version_id)
    names = {b["name"][len(prefix):] for b in blob.list_blobs(dataset_container, prefix)}

    label_frames = sorted(int(m.group(1)) for n in names if (m := _LABEL.match(n)))
    if not label_frames:
        raise NothingToPublish("The draft has no label files yet.")
    masks: dict[int, list[int]] = {}
    for name in names:
        m = _MASK.match(name)
        if m:
            masks.setdefault(int(m.group(1)), []).append(int(m.group(2)))

    objects_meta = _read_json(blob, dataset_container, keys.dataset_key(job_id, "objects.json"))
    objects_meta = [o for o in objects_meta if isinstance(o, dict)] if isinstance(objects_meta, list) else []
    known = {int(o["object_id"]) for o in objects_meta if "object_id" in o}

    overrides, exclusions = corrections.read_corrections(blob, dataset_container, job_id)
    index = _read_json(blob, dataset_container, keys.dataset_key(job_id, "review/index.json"))
    width = int(index.get("width") or 0) if isinstance(index, dict) else 0
    height = int(index.get("height") or 0) if isinstance(index, dict) else 0

    size_box = {"size": (width, height)}

    def work(frame: int) -> tuple[int, bool, Counter]:
        key = f"{frame:06d}"
        if frame in exclusions.ignored_frames:
            return frame, False, Counter()
        frame_overrides = dict(overrides.get(key) or {})
        hidden = exclusions.hidden_objects(frame)
        removed = {int(oid) for oid, box in frame_overrides.items() if box is None and str(oid).lstrip("-").isdigit()} | set(hidden)
        label_bytes = blob.download_bytes(dataset_container, keys.dataset_key(job_id, f"labels/{key}.txt"))
        text = label_bytes.decode("utf-8")
        visible = [oid for oid in masks.get(frame, []) if oid in known and oid not in removed]

        if frame_overrides or hidden:
            with tempfile.TemporaryDirectory(prefix="version-frame-") as scratch:
                root = Path(scratch)
                (root / "labels").mkdir()
                (root / "masks").mkdir()
                (root / "objects.json").write_text(json.dumps(objects_meta), encoding="utf-8")
                (root / "labels" / f"{key}.txt").write_text(text, encoding="utf-8")
                for oid in masks.get(frame, []):
                    blob.download(dataset_container, keys.dataset_key(job_id, f"masks/{key}_obj{oid}.png"), root / "masks" / f"{key}_obj{oid}.png")
                w, h = size_box["size"]
                if not (w and h):
                    first = next(iter(sorted((root / "masks").glob("*.png"))), None)
                    if first is not None:
                        with Image.open(first) as image:
                            size_box["size"] = w, h = image.size
                effective = effective_label_text(root, root / "labels" / f"{key}.txt", overrides, exclusions, w, h)
            if effective is None:
                return frame, False, Counter()
            text = effective

        blob.upload_bytes(text.encode("utf-8"), version_container, keys.version_key(job_id, version_id, f"labels/{key}.txt"), "text/plain")
        for oid in visible:
            blob.copy(
                dataset_container, keys.dataset_key(job_id, f"masks/{key}_obj{oid}.png"),
                version_container, keys.version_key(job_id, version_id, f"masks/{key}_obj{oid}.png"),
            )
        counts: Counter = Counter()
        for line in text.splitlines():
            parts = line.split()
            if len(parts) >= 5 and parts[0].lstrip("-").isdigit():
                counts[int(parts[0])] += 1
        return frame, True, counts

    kept: list[int] = []
    class_counts: Counter = Counter()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for frame, was_kept, counts in pool.map(work, label_frames):
            if was_kept:
                kept.append(frame)
                class_counts.update(counts)
    if not kept:
        raise NothingToPublish("Every frame is excluded or has no boxes left.")
    kept.sort()

    split = split_frames(kept, val_share, seed)
    now = datetime.now(timezone.utc).isoformat()
    classes = {}
    for o in objects_meta:
        if "class_id" in o:
            classes[str(int(o["class_id"]))] = str(o.get("class_name") or f"class_{o['class_id']}")
    manifest = {
        "jobId": job_id, "versionId": version_id, "number": number, "source": source, "createdAt": now,
        "video": {"file": video_file, "etag": video_etag},
        "frame": {"width": size_box["size"][0], "height": size_box["size"][1]},
        "frameCount": len(kept),
        "objects": len(known),
        "classes": classes,
        "classCounts": {str(k): v for k, v in sorted(class_counts.items())},
        "split": {"seed": seed, "valShare": val_share, "train": len(split["train"]), "val": len(split["val"])},
    }
    for rel, payload in (
        ("objects.json", objects_meta), ("split.json", split), ("manifest.json", manifest),
    ):
        blob.upload_bytes(json.dumps(payload, indent=2).encode("utf-8"), version_container, keys.version_key(job_id, version_id, rel), "application/json")
    return manifest
