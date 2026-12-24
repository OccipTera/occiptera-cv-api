"""Q1: unit tests for occiplab_api.services.job_classes_service (per-job classes).

The focus is the id-allocation contract: after a middle class is deleted the
next id must be ``max(existing) + 1`` (NOT the row count), so ids stay unique
and never silently overwrite a live class. A past bug reused ids here; these
tests prove it stays fixed. Uses the in-memory fake class/object repositories.
"""

import asyncio

import pytest

from occiplab_api.services.job_classes_service import (
    ClassInUseError,
    JobClassesService,
)
from occiplab_api.storage import entities
from occiplab_api.tests.fakes.tables import FakeClassRepository, FakeObjectRepository


class _Container:
    """Minimal container wiring the fake class + object repositories."""

    def __init__(self) -> None:
        self.class_repo = FakeClassRepository()
        self.object_repo = FakeObjectRepository()
        # "job" is read by the service constructor but unused by the methods tested.
        self.services = {"job": None, "objects": _ObjectsService(self.object_repo)}


class _ObjectsService:
    """Returns the job's object tracks (the delete guard reads these)."""

    def __init__(self, repo) -> None:
        self._repo = repo

    async def list(self, job_id):
        return [entities.object_from_entity(row) for row in self._repo.list(job_id)]


def _service() -> JobClassesService:
    return JobClassesService(_Container())


def _seed(svc: JobClassesService, job_id: str, classes: list[dict]) -> None:
    for class_def in classes:
        asyncio.run(svc.create(job_id, dict(class_def)))


def test_create_defaults_the_id_to_max_plus_one():
    svc = _service()
    first = asyncio.run(svc.create("j", {"name": "a"}))
    second = asyncio.run(svc.create("j", {"name": "b"}))
    assert first["id"] == "0"
    assert second["id"] == "1"


def test_ids_stay_unique_after_deleting_a_middle_class():
    # The regression: deleting the middle class made the count equal an id still
    # in use, so the next create overwrote the surviving class.
    svc = _service()
    _seed(svc, "j", [{"name": "a"}, {"name": "b"}, {"name": "c"}])
    asyncio.run(svc.delete("j", "1"))  # remove the middle class
    added = asyncio.run(svc.create("j", {"name": "d"}))
    # The new id is 3 (max 2 + 1), not 2 (the row count, which is still in use).
    assert added["id"] == "3"
    listed = asyncio.run(svc.list("j"))
    assert [c["id"] for c in listed] == ["0", "2", "3"]
    # The surviving class "c" (id 2) was not overwritten.
    assert [c["name"] for c in listed] == ["a", "c", "d"]


def test_create_with_an_explicit_id_uses_it():
    svc = _service()
    created = asyncio.run(svc.create("j", {"id": "5", "name": "explicit"}))
    assert created["id"] == "5"


def test_renaming_updates_the_name_and_keeps_the_id():
    svc = _service()
    _seed(svc, "j", [{"name": "a"}])
    updated = asyncio.run(svc.update("j", "0", {"name": "renamed"}))
    assert updated["id"] == "0"
    assert updated["name"] == "renamed"


def test_renaming_an_absent_class_returns_none():
    svc = _service()
    assert asyncio.run(svc.update("j", "99", {"name": "x"})) is None


def test_an_empty_name_is_stored_as_an_empty_string():
    # class_to_entity stringifies the name; an empty/missing name becomes "".
    svc = _service()
    created = asyncio.run(svc.create("j", {"name": ""}))
    assert created["name"] == ""


def test_deleting_a_class_referenced_by_an_object_is_refused():
    from cvf_core.domain.models import ObjectTrack

    svc = _service()
    _seed(svc, "j", [{"name": "a"}])
    # An object track references class_id 0.
    obj = ObjectTrack.from_dict({
        "object_id": 1, "class_id": 0, "class_name": "a", "start_frame": 0,
        "initial_bbox": {"x1": 1, "y1": 1, "x2": 20, "y2": 20},
    })
    svc._c.object_repo.upsert(entities.object_to_entity("j", obj))
    with pytest.raises(ClassInUseError):
        asyncio.run(svc.delete("j", "0"))


def test_deleting_an_unreferenced_class_succeeds():
    svc = _service()
    _seed(svc, "j", [{"name": "a"}, {"name": "b"}])
    asyncio.run(svc.delete("j", "0"))
    listed = asyncio.run(svc.list("j"))
    assert [c["id"] for c in listed] == ["1"]


def test_validate_class_id_uses_membership_not_length():
    # After a middle delete the ids are non-contiguous; membership, not
    # ``< len(classes)``, decides validity.
    svc = _service()
    _seed(svc, "j", [{"name": "a"}, {"name": "b"}, {"name": "c"}])
    asyncio.run(svc.delete("j", "1"))
    asyncio.run(svc.validate_class_id("j", 2))  # id 2 is present
    with pytest.raises(ValueError):
        asyncio.run(svc.validate_class_id("j", 1))  # id 1 was deleted


def test_list_returns_classes_in_stable_id_order():
    svc = _service()
    # Insert out of order; list must sort numerically by id.
    _seed(svc, "j", [{"id": "2", "name": "c"}, {"id": "0", "name": "a"}, {"id": "1", "name": "b"}])
    listed = asyncio.run(svc.list("j"))
    assert [c["id"] for c in listed] == ["0", "1", "2"]
