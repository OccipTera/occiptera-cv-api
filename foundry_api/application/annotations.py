"""Command: make a job's classes and objects match a desired state.

Application layer (plan 05 §5): no HTTP, no request objects. The router checks the
caller and the ETag and translates these errors into responses; the rules live here.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from cvf_core.domain.models import ObjectTrack
from foundry_api.draft_state import ObjectBusy, TrackState, check_can_delete, next_state_on_edit, parse_state
from foundry_api.services.job_classes_service import ClassInUseError


class AnnotationsRejected(ValueError):
    """The requested state is not valid (nothing was written)."""


class ClassStillInUse(AnnotationsRejected):
    """A class to be removed is still used by an object that remains."""


class ObjectInRun(AnnotationsRejected):
    """An object that is being tracked was changed or removed; nothing was written."""


@dataclass(frozen=True)
class ClassSpec:
    id: str | None
    name: str
    color: str = "#2563eb"

    def as_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"name": self.name, "color": self.color}
        if self.id is not None:
            data["id"] = self.id
        return data


@dataclass
class ReplaceResult:
    classes_created: int = 0
    classes_updated: int = 0
    classes_deleted: int = 0
    objects_written: int = 0
    objects_deleted: int = 0
    changed: bool = False
    notes: list[str] = field(default_factory=list)
    deleted_object_ids: list[int] = field(default_factory=list)
    stale_object_ids: list[int] = field(default_factory=list)


def annotations_etag(classes: list[dict[str, Any]], objects: list[Any]) -> str:
    """A weak validator over a job's classes and objects: it changes when either does."""
    payload = [
        sorted(classes, key=lambda c: str(c.get("id"))),
        sorted((o.to_dict() if hasattr(o, "to_dict") else o for o in objects), key=lambda o: o.get("object_id", 0)),
    ]
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:20]
    return f'W/"a-{digest}"'


def validate_objects(objects: list[ObjectTrack], final_class_ids: set[int] | None) -> None:
    ids = [o.object_id for o in objects]
    if len(ids) != len(set(ids)):
        raise AnnotationsRejected("Object ids must be unique.")
    if final_class_ids is not None:
        for obj in objects:
            if obj.class_id not in final_class_ids:
                raise AnnotationsRejected(f"Object {obj.object_id} references unknown class_id {obj.class_id}.")
    for obj in objects:
        box = obj.initial_bbox
        if box.x2 <= box.x1 or box.y2 <= box.y1:
            raise AnnotationsRejected(f"Object {obj.object_id} has an empty bounding box.")


async def replace_annotations(
    job_id: str,
    classes: list[ClassSpec] | None,
    objects: list[ObjectTrack],
    *,
    classes_service,
    objects_service,
) -> ReplaceResult:
    """Make the job's objects (and its classes, when ``classes`` is given) match.

    The whole request is validated before anything is written. Objects missing from
    ``objects`` are deleted; classes are matched by ``id`` and new ones get the next
    free id. Raises :class:`AnnotationsRejected` (and :class:`ClassStillInUse` when a
    removed class is still referenced).
    """
    stale_ids: list[int] = []
    existing_classes = await classes_service.list(job_id)
    existing_ids = {str(c["id"]) for c in existing_classes}

    updates: list[ClassSpec] = []
    creates: list[ClassSpec] = []
    deletes: list[str] = []
    if classes is not None:
        keep: set[str] = set()
        for spec in classes:
            if spec.id is not None and spec.id in existing_ids:
                keep.add(spec.id)
                updates.append(spec)
            else:
                creates.append(spec)
        deletes = sorted(existing_ids - keep)
        # Final ids = kept ids + ids that creation will assign. A new class without an
        # explicit id takes max+1, so objects can only reference kept ids or explicit new ids here.
        final_class_ids = {int(i) for i in keep if i.lstrip("-").isdigit()}
        final_class_ids |= {int(c.id) for c in creates if c.id and c.id.lstrip("-").isdigit()}
    else:
        final_class_ids = {int(i) for i in existing_ids if i.lstrip("-").isdigit()}

    validate_objects(objects, final_class_ids)

    # Per-object tracking state (design contract section 2). Decided before anything is written, so a refusal changes nothing.
    current = await objects_service.list(job_id)
    existing = {o.object_id: o for o in current}
    wanted = {o.object_id for o in objects}
    delete_ids = [o.object_id for o in current if o.object_id not in wanted]
    try:
        for obj in objects:
            old = existing.get(obj.object_id)
            if old is None:
                obj.track_state, obj.tracked_at = TrackState.NEW.value, None
                continue
            before = parse_state(old.track_state)
            after = next_state_on_edit(before, old, obj)
            obj.track_state, obj.tracked_at = after.value, old.tracked_at
            if after is TrackState.STALE and before is not TrackState.STALE:
                stale_ids.append(obj.object_id)
        for object_id in delete_ids:
            check_can_delete(parse_state(existing[object_id].track_state), object_id)
    except ObjectBusy as exc:
        raise ObjectInRun(str(exc)) from exc

    result = ReplaceResult()
    result.stale_object_ids = stale_ids
    for spec in creates:
        await classes_service.create(job_id, spec.as_dict())
        result.classes_created += 1
    for spec in updates:
        await classes_service.update(job_id, spec.id, {"name": spec.name, "color": spec.color})
        result.classes_updated += 1

    written, _, deleted, any_mutation = await objects_service.sync(job_id, objects, [], delete_ids)
    result.objects_written, result.objects_deleted = written, deleted
    result.deleted_object_ids = delete_ids

    for class_id in deletes:
        try:
            await classes_service.delete(job_id, class_id)
            result.classes_deleted += 1
        except ClassInUseError as exc:
            raise ClassStillInUse(str(exc)) from exc

    result.changed = bool(
        any_mutation or result.classes_created or result.classes_updated or result.classes_deleted
    )
    return result
