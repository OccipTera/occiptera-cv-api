"""In-memory fake repositories for unit tests (no Azurite required).

Each fake implements the same method surface as its real repository and stores
rows in a plain dict, so tests can build a container with fakes (via
``build_container(..., job_repo=FakeJobRepository(), ...)``) and exercise the
full service + route stack without a live table service.

The fakes mirror the real repositories' semantics closely enough for the test
suite: 404 -> ``None``, upsert is create-or-update, delete is a no-op when
absent, and the counter allocation is a simple read-modify-write (single
process, so no ETag conflicts).
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from occiplab_api.config.container import Container


class FakeJobRepository:
    def __init__(self) -> None:
        self._rows: dict[str, dict[str, Any]] = {}

    def get(self, job_id: str) -> dict[str, Any] | None:
        row = self._rows.get(str(job_id))
        return copy.deepcopy(row) if row is not None else None

    def exists(self, job_id: str) -> bool:
        return str(job_id) in self._rows

    def list(self) -> list[dict[str, Any]]:
        return [copy.deepcopy(row) for row in self._rows.values()]

    def upsert(self, entity: dict[str, Any]) -> None:
        # Merge, like the real table: columns the entity does not name (the card summary) are kept.
        self._rows[str(entity["RowKey"])] = {**self._rows.get(str(entity["RowKey"]), {}), **copy.deepcopy(entity)}

    def update_existing(self, entity: dict[str, Any]) -> bool:
        key = str(entity["RowKey"])
        if key not in self._rows:
            return False
        self._rows[key] = {**self._rows[key], **copy.deepcopy(entity)}
        return True

    def delete(self, job_id: str) -> None:
        self._rows.pop(str(job_id), None)


class _SingleRowPerJob:
    """Base for the one-row-per-job tables (reannotation/review)."""

    def __init__(self) -> None:
        self._rows: dict[str, dict[str, Any]] = {}

    def get(self, job_id: str) -> dict[str, Any] | None:
        row = self._rows.get(str(job_id))
        return copy.deepcopy(row) if row is not None else None

    def upsert(self, entity: dict[str, Any]) -> None:
        self._rows[str(entity["PartitionKey"])] = copy.deepcopy(entity)

    def delete(self, job_id: str) -> None:
        self._rows.pop(str(job_id), None)


class FakeReannotationRepository(_SingleRowPerJob):
    pass


class FakeReviewRepository(_SingleRowPerJob):
    def list(self) -> list[dict[str, Any]]:
        return [copy.deepcopy(row) for row in self._rows.values()]

    pass


class FakeTrainingRepository:
    def __init__(self) -> None:
        self._runs: dict[str, dict[str, Any]] = {}
        self._links: dict[str, dict[str, Any]] = {}

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        row = self._runs.get(str(run_id))
        return copy.deepcopy(row) if row is not None else None

    def list_runs(self) -> list[dict[str, Any]]:
        return [copy.deepcopy(row) for row in self._runs.values()]

    def upsert_run(self, entity: dict[str, Any]) -> None:
        # Like the real table's MERGE: the columns sent replace the stored ones, the others stay.
        row = self._runs.setdefault(str(entity["RowKey"]), {})
        row.update({k: copy.deepcopy(v) for k, v in entity.items() if v is not None})

    def delete_run(self, run_id: str) -> None:
        self._runs.pop(str(run_id), None)

    def get_link(self, job_id: str) -> dict[str, Any] | None:
        row = self._links.get(str(job_id))
        return copy.deepcopy(row) if row is not None else None

    def upsert_link(self, entity: dict[str, Any]) -> None:
        self._links[str(entity["PartitionKey"])] = copy.deepcopy(entity)

    def delete_link(self, job_id: str) -> None:
        self._links.pop(str(job_id), None)


class FakeRunRepository:
    """In-memory ``JobRuns`` table with real ETag (version) semantics."""

    def __init__(self) -> None:
        self._rows: dict[tuple[str, str], dict[str, Any]] = {}
        self._version = 0

    def _key(self, entity: dict[str, Any]) -> tuple[str, str]:
        return str(entity["PartitionKey"]), str(entity["RowKey"])

    def _stamp(self, row: dict[str, Any]) -> dict[str, Any]:
        self._version += 1
        row["etag"] = f"v{self._version}"
        return row

    def get(self, job_id: str, attempt_id: str) -> dict[str, Any] | None:
        row = self._rows.get((str(job_id), str(attempt_id)))
        return copy.deepcopy(row) if row is not None else None

    def create(self, entity: dict[str, Any]) -> bool:
        key = self._key(entity)
        if key in self._rows:
            return False
        self._rows[key] = self._stamp(copy.deepcopy(entity))
        return True

    def update_if_match(self, entity: dict[str, Any], etag: str | None) -> bool:
        key = self._key(entity)
        current = self._rows.get(key)
        if current is None:
            return False
        if etag is not None and current.get("etag") != etag:
            return False
        merged = {**current, **copy.deepcopy(entity)}
        merged.pop("etag", None)
        self._rows[key] = self._stamp(merged)
        return True

    def list_for_job(self, job_id: str) -> list[dict[str, Any]]:
        return [copy.deepcopy(r) for (pk, _), r in self._rows.items() if pk == str(job_id)]

    def list_active(self) -> list[dict[str, Any]]:
        terminal = {"COMPLETED", "FAILED", "CANCELLED", "DRAFT"}
        return [copy.deepcopy(r) for r in self._rows.values() if r.get("state") not in terminal]

    def list_for_user(self, user_id: int) -> list[dict[str, Any]]:
        from occiplab_api.storage.repositories.run_repository import LIST_COLUMNS

        keep = {"PartitionKey", "RowKey", *LIST_COLUMNS}
        return [
            {k: copy.deepcopy(v) for k, v in r.items() if k in keep}
            for r in self._rows.values() if int(r.get("userId", 0)) == int(user_id)
        ]

    def delete_by_job(self, job_id: str) -> int:
        keys = [k for k in self._rows if k[0] == str(job_id)]
        for key in keys:
            self._rows.pop(key, None)
        return len(keys)


class FakeLocalWorkRepository:
    """In-memory ``LocalWork`` table (the waiting line of a pool's machine runs).

    Rows are keyed by ``(poolId, rowKey)``. ``add`` is an upsert (the row key
    comes from the run, so a repair write hits the same row) and
    ``list_for_pool`` returns row-key order, like the real table.
    """

    def __init__(self) -> None:
        self._rows: dict[tuple[str, str], dict[str, Any]] = {}

    def add(self, entity: dict[str, Any]) -> None:
        key = (str(entity["PartitionKey"]), str(entity["RowKey"]))
        self._rows[key] = copy.deepcopy(entity)

    def get(self, pool_id: str, row_key: str) -> dict[str, Any] | None:
        row = self._rows.get((str(pool_id), str(row_key)))
        return copy.deepcopy(row) if row is not None else None

    def list_for_pool(self, pool_id: str) -> list[dict[str, Any]]:
        rows = [
            copy.deepcopy(row)
            for (pk, _rk), row in self._rows.items()
            if pk == str(pool_id)
        ]
        rows.sort(key=lambda r: str(r.get("RowKey", "")))
        return rows

    def delete(self, pool_id: str, row_key: str) -> None:
        self._rows.pop((str(pool_id), str(row_key)), None)


class FakeVideoRepository:
    def __init__(self) -> None:
        self._rows: dict[str, dict[str, Any]] = {}

    def get(self, filename: str) -> dict[str, Any] | None:
        row = self._rows.get(str(filename))
        return copy.deepcopy(row) if row is not None else None

    def exists(self, filename: str) -> bool:
        return str(filename) in self._rows

    def list(self) -> list[dict[str, Any]]:
        return [copy.deepcopy(row) for row in self._rows.values()]

    def list_for_job(self, job_id: str) -> list[dict[str, Any]]:
        return [copy.deepcopy(r) for r in self._rows.values() if str(r.get("jobId") or "") == str(job_id)]

    def list_in_progress(self) -> list[dict[str, Any]]:
        return [copy.deepcopy(r) for r in self._rows.values() if r.get("status") == "uploading"]

    def upsert(self, entity: dict[str, Any]) -> None:
        self._rows[str(entity["RowKey"])] = copy.deepcopy(entity)

    def delete(self, filename: str) -> None:
        self._rows.pop(str(filename), None)


class _RowsPerJob:
    """Base for the multi-row-per-job tables (JobObjects / JobClasses).

    Rows are keyed by (partition, row) so ``list`` can return them in
    insertion order (the classes service sorts by id itself).
    """

    def __init__(self) -> None:
        self._rows: dict[tuple[str, str], dict[str, Any]] = {}

    def get(self, job_id: str, row_key: int | str) -> dict[str, Any] | None:
        row = self._rows.get((str(job_id), str(row_key)))
        return copy.deepcopy(row) if row is not None else None

    def exists(self, job_id: str, row_key: int | str) -> bool:
        return (str(job_id), str(row_key)) in self._rows

    def list(self, job_id: str) -> list[dict[str, Any]]:
        return [
            copy.deepcopy(row)
            for (pk, _rk), row in self._rows.items()
            if pk == str(job_id)
        ]

    def upsert(self, entity: dict[str, Any]) -> None:
        self._rows[(str(entity["PartitionKey"]), str(entity["RowKey"]))] = (
            copy.deepcopy(entity)
        )

    def delete(self, job_id: str, row_key: int | str) -> None:
        self._rows.pop((str(job_id), str(row_key)), None)

    def delete_by_job(self, job_id: str) -> None:
        for key in [k for k in self._rows if k[0] == str(job_id)]:
            self._rows.pop(key, None)


class FakeObjectRepository(_RowsPerJob):
    pass


class FakeClassRepository(_RowsPerJob):
    pass


class FakeStepsRepository:
    def __init__(self) -> None:
        self._rows: dict[str, dict[str, Any]] = {}

    def get(self, job_id: str) -> dict[str, Any] | None:
        row = self._rows.get(str(job_id))
        return copy.deepcopy(row) if row is not None else None

    def exists(self, job_id: str) -> bool:
        return str(job_id) in self._rows

    def upsert(self, entity: dict[str, Any]) -> None:
        self._rows[str(entity["PartitionKey"])] = copy.deepcopy(entity)

    def delete(self, job_id: str) -> None:
        self._rows.pop(str(job_id), None)

    def delete_by_job(self, job_id: str) -> None:
        self.delete(job_id)


class FakeDatasetVersionRepository:
    def __init__(self) -> None:
        self._rows: dict[tuple[str, str], dict[str, Any]] = {}

    def get(self, job_id: str, version_id: str) -> dict[str, Any] | None:
        row = self._rows.get((str(job_id), str(version_id)))
        return copy.deepcopy(row) if row is not None else None

    def list(self, job_id: str) -> list[dict[str, Any]]:
        return [copy.deepcopy(r) for (j, _), r in self._rows.items() if j == str(job_id)]

    def upsert(self, entity: dict[str, Any]) -> None:
        self._rows[(str(entity["PartitionKey"]), str(entity["RowKey"]))] = copy.deepcopy(entity)

    def delete(self, job_id: str, version_id: str) -> None:
        self._rows.pop((str(job_id), str(version_id)), None)

    def update_size(self, job_id: str, version_id: str, size_bytes: int) -> bool:
        """Merge the size into an existing row; False when the row is gone (never upserts)."""
        key = (str(job_id), str(version_id))
        if key not in self._rows:
            return False
        self._rows[key]["sizeBytes"] = int(size_bytes)
        return True

    def delete_by_job(self, job_id: str) -> None:
        for key in [k for k in self._rows if k[0] == str(job_id)]:
            del self._rows[key]


class FakeNotificationRepository:
    def __init__(self) -> None:
        self._rows: dict[tuple[str, str], dict[str, Any]] = {}

    def list(self, user_id: int) -> list[dict[str, Any]]:
        rows = [copy.deepcopy(r) for (u, _), r in self._rows.items() if u == str(user_id)]
        return sorted(rows, key=lambda r: str(r["RowKey"]))

    def get(self, user_id: int, row_key: str) -> dict[str, Any] | None:
        row = self._rows.get((str(user_id), str(row_key)))
        return copy.deepcopy(row) if row is not None else None

    def upsert(self, entity: dict[str, Any]) -> None:
        self._rows[(str(entity["PartitionKey"]), str(entity["RowKey"]))] = copy.deepcopy(entity)

    def delete(self, user_id: int, row_key: str) -> None:
        self._rows.pop((str(user_id), str(row_key)), None)


class FakeDatasetRepository:
    def __init__(self) -> None:
        self._rows: dict[str, dict[str, Any]] = {}

    def get(self, dataset_id: str) -> dict[str, Any] | None:
        row = self._rows.get(str(dataset_id))
        return copy.deepcopy(row) if row is not None else None

    def list_for_owner(self, owner_user_id: int) -> list[dict[str, Any]]:
        return [copy.deepcopy(r) for r in self._rows.values() if int(r.get("ownerUserId", 0)) == int(owner_user_id)]

    def list_all(self) -> list[dict[str, Any]]:
        return [copy.deepcopy(r) for r in self._rows.values()]

    def upsert(self, entity: dict[str, Any]) -> None:
        self._rows[str(entity["RowKey"])] = copy.deepcopy(entity)

    def delete(self, dataset_id: str) -> None:
        self._rows.pop(str(dataset_id), None)


class FakeCounterRepository:
    def __init__(self) -> None:
        self._counters: dict[str, int] = {}

    def get(self, name: str) -> int | None:
        return self._counters.get(str(name))

    def set(self, name: str, value: int) -> None:
        self._counters[str(name)] = int(value)

    def allocate(self, name: str, default: int) -> int:
        current = self._counters.get(str(name), default)
        self._counters[str(name)] = current + 1
        return current


class FakeUserRepository:
    """In-memory ``Users`` table (mirrors ``UserRepository``)."""

    def __init__(self) -> None:
        self._rows: dict[str, dict[str, Any]] = {}

    def get(self, user_id: int) -> dict[str, Any] | None:
        row = self._rows.get(str(user_id))
        if row is None:
            return None
        out = copy.deepcopy(row)
        out["etag"] = "fake-etag"
        return out

    def create(self, entity: dict[str, Any]) -> None:
        key = str(entity["RowKey"])
        if key in self._rows:
            from azure.core.exceptions import ResourceExistsError

            raise ResourceExistsError(f"User {key} already exists")
        self._rows[key] = copy.deepcopy(entity)

    def update(self, entity: dict[str, Any]) -> None:
        # Like the real table: a partial update keeps the columns it does not mention.
        key = str(entity["RowKey"])
        self._rows[key] = {**self._rows.get(key, {}), **copy.deepcopy(entity)}

    def list_recent(self, limit: int = 10) -> list[dict[str, Any]]:
        rows = [copy.deepcopy(r) for r in self._rows.values()]
        rows.sort(key=lambda r: str(r.get("createdAt") or ""), reverse=True)
        return rows[:limit]


class FakeUserIdentitiesRepository:
    """In-memory ``UserIdentities`` table (mirrors ``UserIdentitiesRepository``).

    Rows are keyed by ``(issuer-partition-hash, subject)`` — the same key the
    real repository derives — so ``get`` and ``create`` agree.
    """

    def __init__(self) -> None:
        from occiplab_api.storage import entities

        self._hash = staticmethod(entities._issuer_partition_key)
        self._rows: dict[tuple[str, str], dict[str, Any]] = {}

    def _key(self, issuer: str, subject: str) -> tuple[str, str]:
        return (self._hash(issuer), str(subject))

    def get(self, issuer: str, subject: str) -> dict[str, Any] | None:
        row = self._rows.get(self._key(issuer, subject))
        return copy.deepcopy(row) if row is not None else None

    def create(self, entity: dict[str, Any]) -> None:
        key = self._key(str(entity["issuer"]), str(entity["RowKey"]))
        if key in self._rows:
            from azure.core.exceptions import ResourceExistsError

            raise ResourceExistsError(f"Identity {key} already exists")
        self._rows[key] = copy.deepcopy(entity)

    def list_by_user(self, user_id: int) -> list[dict[str, Any]]:
        return [
            copy.deepcopy(row)
            for row in self._rows.values()
            if int(row.get("userId", 0) or 0) == int(user_id)
        ]


class FakeLogArchiveRepository:
    """In-memory ``LogArchives`` table (mirrors ``LogArchiveRepository``).

    Rows are keyed by ``(job_id, row_key)``; ``list_segments`` returns them
    sorted by row key (chronological — the real table's natural key order).
    """

    def __init__(self) -> None:
        self._rows: dict[tuple[str, str], dict[str, Any]] = {}

    def upsert_segment(self, job_id: str, row: dict[str, Any]) -> None:
        self._rows[(str(job_id), str(row["RowKey"]))] = copy.deepcopy(row)

    def get_segment(self, job_id: str, row_key: str) -> dict[str, Any] | None:
        row = self._rows.get((str(job_id), str(row_key)))
        return copy.deepcopy(row) if row is not None else None

    def list_segments(self, job_id: str) -> list[dict[str, Any]]:
        rows = [
            copy.deepcopy(row)
            for (pk, _rk), row in self._rows.items()
            if pk == str(job_id)
        ]
        rows.sort(key=lambda r: str(r.get("RowKey", "")))
        return rows

    def delete_job(self, job_id: str) -> int:
        keys = [k for k in self._rows if k[0] == str(job_id)]
        for key in keys:
            self._rows.pop(key, None)
        return len(keys)


def build_fake_container(settings, blob_client=None, staging=None) -> "Container":
    """Build a container wired with in-memory fakes (for tests).

    ``blob_client`` / ``staging`` are optional: when omitted a real
    (lazy, no-I/O) blob client is built from settings. Unit tests that
    exercise the blob-backed video flow pass a :class:`FakeBlobClient` so no
    Azurite is required.
    """
    from cvf_core.queue.job_queue import InMemoryJobQueue
    from occiplab_api.config.container import build_container

    container = build_container(
        settings,
        blob_client=blob_client,
        staging=staging,
        job_repo=FakeJobRepository(),
        reannotation_repo=FakeReannotationRepository(),
        review_repo=FakeReviewRepository(),
        training_repo=FakeTrainingRepository(),
        video_repo=FakeVideoRepository(),
        counter_repo=FakeCounterRepository(),
        object_repo=FakeObjectRepository(),
        class_repo=FakeClassRepository(),
        steps_repo=FakeStepsRepository(),
        version_repo=FakeDatasetVersionRepository(),
        notification_repo=FakeNotificationRepository(),
        dataset_repo=FakeDatasetRepository(),
        user_repo=FakeUserRepository(),
        user_identity_repo=FakeUserIdentitiesRepository(),
        run_repo=FakeRunRepository(),
        job_queue=InMemoryJobQueue(),
    )
    container.provision_storage = False
    return container


__all__ = [
    "FakeRunRepository",
    "FakeLocalWorkRepository",
    "FakeJobRepository",
    "FakeReannotationRepository",
    "FakeReviewRepository",
    "FakeTrainingRepository",
    "FakeVideoRepository",
    "FakeCounterRepository",
    "FakeObjectRepository",
    "FakeClassRepository",
    "FakeStepsRepository",
    "FakeDatasetVersionRepository",
    "FakeNotificationRepository",
    "FakeDatasetRepository",
    "FakeUserRepository",
    "FakeUserIdentitiesRepository",
    "FakeLogArchiveRepository",
    "build_fake_container",
]
