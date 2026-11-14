"""Reviewer exclusions (``review/exclusions.json``), read as metadata.

The Track & Fix reviewer can *ignore* a whole frame or mark one object *not
visible* on a frame. These decisions are stored as flags in
``review/exclusions.json`` and are applied **when a consumer builds its view
of the dataset** (quality check, training export) — never by deleting the
dataset's mask/label files or their blobs. Deleting them (the old behaviour of
the quality-check run) was irreversible and raced with concurrent staging.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Exclusions:
    ignored_frames: frozenset[int] = frozenset()
    # frame -> object ids hidden on that frame
    not_visible: dict[int, frozenset[int]] = field(default_factory=dict)

    def hidden_objects(self, frame: int) -> frozenset[int]:
        return self.not_visible.get(frame, frozenset())

    @property
    def empty(self) -> bool:
        return not self.ignored_frames and not self.not_visible


def parse_exclusions(raw: Any) -> Exclusions:
    """Tolerantly parse the on-disk shape; malformed parts are skipped."""
    if not isinstance(raw, dict):
        return Exclusions()
    ignored = frozenset(
        int(frame) for frame in raw.get("ignoredFrames", []) if str(frame).isdigit()
    ) if isinstance(raw.get("ignoredFrames"), list) else frozenset()
    not_visible: dict[int, frozenset[int]] = {}
    raw_nv = raw.get("notVisible")
    if isinstance(raw_nv, dict):
        for frame, object_ids in raw_nv.items():
            if str(frame).isdigit() and isinstance(object_ids, list):
                ids = frozenset(int(o) for o in object_ids if str(o).lstrip("-").isdigit())
                if ids:
                    not_visible[int(frame)] = ids
    return Exclusions(ignored_frames=ignored, not_visible=not_visible)


def load_exclusions(dataset_dir: Path | str) -> Exclusions:
    """Read the dataset's exclusions; a missing/unreadable file means none."""
    path = Path(dataset_dir) / "review" / "exclusions.json"
    if not path.is_file():
        return Exclusions()
    try:
        return parse_exclusions(json.loads(path.read_text(encoding="utf-8")))
    except (json.JSONDecodeError, OSError):
        return Exclusions()


__all__ = ["Exclusions", "load_exclusions", "parse_exclusions"]
