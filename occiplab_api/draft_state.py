"""The draft's rules: each object's tracking state, which corrections an action drops, and what blocks publishing.

Pure functions, no I/O, so every rule is unit-tested without a database or a blob store. The behaviour is
the contract in ``docs/design/core-flow/README.md`` (section 2 for the states, section 3 for the publish
checklist). The services call these functions; none of them decides a rule on its own.

An object is ``new`` (never tracked), ``tracking`` (in a run now), ``tracked`` (has results) or ``stale``
(has results, but its seed box or seed frame changed since). A run only ever touches the objects it was
started for, and a correction is only dropped when the object it belongs to is tracked again.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Literal

from cvf_core.domain.exclusions import Exclusions
from cvf_core.domain.models import ObjectTrack


class TrackState(str, Enum):
    NEW = "new"
    TRACKING = "tracking"
    TRACKED = "tracked"
    STALE = "stale"


class ObjectBusy(Exception):
    """The object is being tracked, so it cannot be changed or deleted until the run ends."""

    def __init__(self, object_id: int) -> None:
        super().__init__(f"Object {object_id} is being tracked. Wait for the run to finish or stop it.")
        self.object_id = object_id


Outcome = Literal["finished", "failed", "cancelled"]
Scope = Literal["changed", "all"]

_EPSILON = 1e-6


def parse_state(raw: Any, default: TrackState = TrackState.NEW) -> TrackState:
    """Read a stored state; anything unknown or missing becomes ``default``."""
    try:
        return TrackState(str(raw).lower())
    except ValueError:
        return default


def seed_changed(old: ObjectTrack, new: ObjectTrack) -> bool:
    """True when the seed box or the seed frame differs. Class, name, end frame and re-anchors alone are not a seed change."""
    if old.start_frame != new.start_frame:
        return True
    a, b = old.initial_bbox, new.initial_bbox
    return any(abs(x - y) > _EPSILON for x, y in ((a.x1, b.x1), (a.y1, b.y1), (a.x2, b.x2), (a.y2, b.y2)))


def _same_object(old: ObjectTrack, new: ObjectTrack) -> bool:
    return (
        not seed_changed(old, new)
        and old.class_id == new.class_id
        and old.class_name == new.class_name
        and old.end_frame == new.end_frame
        and [r.to_dict() for r in old.reanchors] == [r.to_dict() for r in new.reanchors]
    )


def next_state_on_edit(state: TrackState, old: ObjectTrack, new: ObjectTrack) -> TrackState:
    """The state after the user saves ``new`` over ``old``.

    A tracked object whose seed changed becomes stale; any other change keeps the state. An object that is
    being tracked cannot be changed (raises :class:`ObjectBusy`), but saving it unchanged is fine.
    """
    if state is TrackState.TRACKING:
        if _same_object(old, new):
            return state
        raise ObjectBusy(old.object_id)
    if state is TrackState.TRACKED and seed_changed(old, new):
        return TrackState.STALE
    return state


def check_can_delete(state: TrackState, object_id: int) -> None:
    """Raise :class:`ObjectBusy` when the object is in a run."""
    if state is TrackState.TRACKING:
        raise ObjectBusy(object_id)


def next_state_on_run_end(state: TrackState, outcome: Outcome) -> TrackState:
    """The state of an object after the run it was in ended. Objects not in a run are left as they are."""
    if state is not TrackState.TRACKING:
        return state
    return TrackState.TRACKED if outcome == "finished" else TrackState.NEW


def objects_to_track(objects: Iterable[ObjectTrack], scope: Scope = "changed") -> list[int]:
    """Ids a run should track: the new and stale objects, or all of them for ``scope="all"``. Sorted."""
    ids = []
    for obj in objects:
        state = parse_state(getattr(obj, "track_state", TrackState.NEW))
        if scope == "all" or state in (TrackState.NEW, TrackState.STALE):
            ids.append(obj.object_id)
    return sorted(ids)


def _frame_of(key: Any) -> int | None:
    text = str(key)
    return int(text) if text.isdigit() else None


def drop_object_corrections(
    overrides: dict[str, dict[str, Any]],
    exclusions: Exclusions,
    object_id: int,
    from_frame: int | None = None,
) -> tuple[dict[str, dict[str, Any]], Exclusions, int]:
    """Remove one object's corrections at ``from_frame`` and later (all of them when ``from_frame`` is None).

    Box overrides and "not visible" marks belong to an object; excluded (ignored) frames belong to the frame
    and are never dropped. Returns new objects (the inputs are not changed) and how many corrections went.
    """
    key = str(object_id)
    start = 0 if from_frame is None else from_frame
    dropped = 0

    kept_overrides: dict[str, dict[str, Any]] = {}
    for frame_key, per_object in overrides.items():
        frame = _frame_of(frame_key)
        if not isinstance(per_object, dict):
            kept_overrides[frame_key] = per_object
            continue
        if frame is not None and frame >= start and key in per_object:
            remaining = {k: v for k, v in per_object.items() if k != key}
            dropped += 1
            if remaining:
                kept_overrides[frame_key] = remaining
        else:
            kept_overrides[frame_key] = per_object

    kept_not_visible: dict[int, frozenset[int]] = {}
    for frame, hidden in exclusions.not_visible.items():
        if frame >= start and object_id in hidden:
            dropped += 1
            remaining_ids = hidden - {object_id}
            if remaining_ids:
                kept_not_visible[frame] = remaining_ids
        else:
            kept_not_visible[frame] = hidden

    new_exclusions = Exclusions(ignored_frames=exclusions.ignored_frames, not_visible=kept_not_visible)
    return kept_overrides, new_exclusions, dropped


@dataclass(frozen=True)
class Blocker:
    """One reason Publish is not available, with the step that fixes it."""

    code: str
    message: str
    step: str  # "annotate" | "track" | "review"


@dataclass(frozen=True)
class PublishFacts:
    object_states: tuple[TrackState, ...]
    run_active: bool          # a tracking or re-anchor run is in progress
    flagged_pending: int      # flagged frames nobody has decided
    frames_remaining: int | None = None  # frames left after exclusions; None when not known


def _plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def publish_blockers(facts: PublishFacts) -> list[Blocker]:
    """Everything that stops a publish right now, in the order the user should fix it. Empty means ready."""
    blockers: list[Blocker] = []
    states = facts.object_states
    if not states:
        return [Blocker("no_objects", "Add at least one object to the video.", "annotate")]

    waiting = sum(1 for s in states if s in (TrackState.NEW, TrackState.STALE))
    if waiting:
        blockers.append(Blocker(
            "objects_not_tracked",
            f"{_plural(waiting, 'object needs', 'objects need')} tracking.",
            "track",
        ))
    if facts.run_active or any(s is TrackState.TRACKING for s in states):
        blockers.append(Blocker("run_active", "A tracking run is still going. Wait for it to finish.", "track"))
    if facts.flagged_pending > 0:
        blockers.append(Blocker(
            "flagged_pending",
            f"{_plural(facts.flagged_pending, 'flagged frame needs', 'flagged frames need')} a decision.",
            "review",
        ))
    if facts.frames_remaining is not None and facts.frames_remaining <= 0:
        blockers.append(Blocker("no_frames", "Every frame is excluded, so there is nothing to publish.", "review"))
    return blockers
