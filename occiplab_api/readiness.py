"""Dataset readiness: advisory warnings about a ready version, shown before someone trains on it.

The rules are pure (no I/O) and never block anything; ``check`` answers a list of warnings, empty when nothing fires.
``with_readiness`` is the one place that adds the ``classNames`` and ``readiness`` fields to version views, so the job
routes and the dataset routes share it.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class Thresholds:
    min_frames: int = 50
    small_frames: int = 200
    min_val_frames: int = 10
    rare_share: float = 0.25
    rare_min_boxes: int = 10
    name_max: int = 40


THRESHOLDS = Thresholds()

_GENERIC = re.compile(r"^class_\d+$")


@dataclass(frozen=True)
class ReadinessWarning:
    code: str
    severity: str  # "warn" | "info"
    reason: str
    next_step: str
    class_ids: tuple[str, ...] = ()

    def as_view(self) -> dict[str, Any]:
        return {
            "code": self.code, "severity": self.severity, "reason": self.reason, "nextStep": self.next_step,
            "classIds": list(self.class_ids),
        }


def _cut(name: str) -> str:
    limit = THRESHOLDS.name_max
    return name if len(name) <= limit else name[: limit - 1] + "…"


def _is_unnamed(name: str) -> bool:
    text = name.strip()
    return not text or text.isdigit() or bool(_GENERIC.match(text))


def _id_key(class_id: str) -> tuple[int, int, str]:
    return (0, int(class_id), "") if class_id.isdigit() else (1, 0, class_id)


def _listed(items: list[str]) -> str:
    """Up to three items as "a, b and c"; more as "a, b, c and {k} more"."""
    if len(items) == 1:
        return items[0]
    if len(items) <= 3:
        return ", ".join(items[:-1]) + " and " + items[-1]
    return ", ".join(items[:3]) + f" and {len(items) - 3} more"


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def check(version: dict[str, Any], class_names: dict[str, str] | None) -> list[ReadinessWarning]:
    t = THRESHOLDS
    frames = version.get("frameCount") or 0
    counts: dict[str, int] = {str(k): int(v) for k, v in (version.get("classCounts") or {}).items()}
    split = version.get("split") or {}
    train, val = split.get("train"), split.get("val")
    has_split = _is_int(train) and _is_int(val)

    def name_of(class_id: str) -> str:
        return (class_names or {}).get(class_id, class_id)

    found: list[ReadinessWarning] = []
    few = frames < t.min_frames

    if has_split and val == 0:
        found.append(ReadinessWarning(
            "validation_empty", "warn",
            "No frames are held back for validation, so training cannot measure how well the model does on frames it has not seen.",
            "Publish again with more frames; the validation share is set when you publish."))
    if few:
        found.append(ReadinessWarning(
            "few_frames", "warn",
            f"Only {frames} frames are labelled. A model trained on so few usually misses objects in new footage.",
            "Track more of the video, or add another video, and publish again. Aim for at least 200 frames."))
    if has_split and not few and isinstance(val, int) and 0 < val < t.min_val_frames:
        found.append(ReadinessWarning(
            "validation_small", "warn",
            f"Only {val} frames are held back for validation, so the scores after training will jump around and can mislead.",
            "Add frames in the job and publish again, or publish with a larger validation share (up to 45%)."))

    if class_names is not None:
        unnamed = sorted((i for i in counts if _is_unnamed(name_of(i))), key=_id_key)
        if len(unnamed) == 1:
            class_id = unnamed[0]
            name = name_of(class_id)
            if name.strip():
                reason = (f'Class {class_id} is named "{_cut(name)}", so the trained model will report what it finds '
                          f'as "{_cut(name)}".')
            else:
                reason = f"Class {class_id} has no name, so the trained model will report what it finds under its number."
            found.append(ReadinessWarning("unnamed_class", "warn", reason,
                                          "Rename the class in the job and publish again.", (class_id,)))
        elif unnamed:
            found.append(ReadinessWarning(
                "unnamed_class", "warn",
                f"Classes {_listed([_cut(name_of(i)).strip() or i for i in unnamed])} have no real names, "
                f"so the trained model will report what it finds under those names.",
                "Rename the classes in the job and publish again.", tuple(unnamed)))

    if len(counts) >= 2:
        average = sum(counts.values()) / len(counts)
        under_share = {i for i, n in counts.items() if n < t.rare_share * average}
        under_floor = {i for i, n in counts.items() if n < t.rare_min_boxes}
        rare = sorted(under_share | under_floor, key=_id_key)
        shown = round(average)
        # The reason only says what is true of every class it names: below the share, below the floor, or one of the two.
        if len(rare) == 1:
            name = _cut(name_of(rare[0]))
            box = "box" if counts[rare[0]] == 1 else "boxes"
            why = (f"under a quarter of the average of {shown} per class" if rare[0] in under_share
                   else f"fewer than {t.rare_min_boxes}")
            found.append(ReadinessWarning(
                "class_rare", "warn",
                f"{name} has {counts[rare[0]]} labelled {box}, {why}. The model will often miss it.",
                f"Label more {name}s in the job and publish again, or remove the class if you do not need it.", (rare[0],)))
        elif rare:
            names = _listed([_cut(name_of(i)) for i in rare])
            # A class under the floor but not under the share means the average is at most 40, so every class under the share
            # is then under the floor too: one of the two sentences is always true of all of them.
            if under_share.issuperset(rare):
                why = f"have few labelled boxes compared with the average of {shown} per class"
            else:
                why = f"have fewer than {t.rare_min_boxes} labelled boxes each"
            found.append(ReadinessWarning(
                "class_rare", "warn", f"{names} {why}. The model will often miss them.",
                "Label more of these classes in the job and publish again, or remove the ones you do not need.", tuple(rare)))

    if len(counts) == 1:
        only = _cut(name_of(next(iter(counts))))
        found.append(ReadinessWarning(
            "single_class", "info",
            f"Only one class is labelled ({only}). The model will find it but cannot tell it apart from other objects.",
            "That is fine if this is all you need. To tell things apart, label a second class in the job and publish again."))

    if t.min_frames <= frames < t.small_frames:
        found.append(ReadinessWarning(
            "small_dataset", "info",
            f"{frames} frames are labelled. That is enough to try, but expect a rough first model.",
            "Train now to see where it struggles, then add frames where it misses."))
    return found


class _NameSource(Protocol):
    async def class_names(self, job_id: str, version_id: str) -> dict[str, str] | None: ...


async def with_readiness(service: _NameSource, versions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add ``classNames``, ``classColors`` (read live from the job) and ``readiness`` to the ready versions; other versions get neither key."""

    async def one(version: dict[str, Any]) -> dict[str, Any]:
        if version.get("state") != "ready":
            return version
        names = await service.class_names(version["jobId"], version["versionId"])
        colors_of = getattr(service, "class_colors", None)
        colors = await colors_of(version["jobId"]) if colors_of else {}
        return {**version, "classNames": names, "classColors": colors, "readiness": [w.as_view() for w in check(version, names)]}

    return list(await asyncio.gather(*(one(v) for v in versions)))
