"""Azurite integration tests.

These exercise the **real** Azure Table SDK against a live Azurite emulator —
the only place the ETag optimistic-concurrency paths and the real table
round-trip are covered. They skip cleanly when Azurite is not running, so the
unit suite stays green in environments without the emulator.

Start Azurite locally (Table endpoint on 127.0.0.1:10002) to run them:
    npx azurite --silent --location <tmp> --tableHost 127.0.0.1 --tablePort 10002
or via the docker-compose ``azurite`` service.
"""

import socket
import uuid

import pytest

# The Azurite Table endpoint the local dev settings default to.
AZURITE_HOST = "127.0.0.1"
AZURITE_PORT = 10002
AZURITE_ACCOUNT_URL = f"http://{AZURITE_HOST}:{AZURITE_PORT}/devstoreaccount1"
AZURITE_DEV_KEY = (
    "Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw=="
)


def _azurite_reachable() -> bool:
    """True when something is listening on the Azurite Table port."""
    try:
        with socket.create_connection((AZURITE_HOST, AZURITE_PORT), timeout=1.0):
            return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(
    not _azurite_reachable(),
    reason="Azurite is not reachable on 127.0.0.1:10002 — start it to run the integration tests",
)


@pytest.fixture()
def table_factory():
    """A real TableClientFactory pointed at Azurite, with all tables created."""
    from occiplab_api.config import StorageSettings
    from occiplab_api.storage.table_client import TableClientFactory

    settings = StorageSettings(
        account_url=AZURITE_ACCOUNT_URL,
        account_key=AZURITE_DEV_KEY,
        connection_string=(
            f"DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;"
            f"AccountKey={AZURITE_DEV_KEY};TableEndpoint={AZURITE_ACCOUNT_URL};"
        ),
        retry_max_attempts=3,
        retry_backoff_seconds=0.1,
    )
    factory = TableClientFactory(settings)
    factory.ensure_tables()
    yield factory


# ---------------------------------------------------------------------------
# Real table round-trip (every entity type through the live SDK)
# ---------------------------------------------------------------------------

def test_job_roundtrip_through_real_table(table_factory):
    from cvf_core.domain.models import TrackingJob, TrackingJobStatus
    from occiplab_api.storage import entities
    from occiplab_api.storage.repositories.job_repository import JobRepository

    repo = JobRepository(table_factory)
    job_id = f"it-{uuid.uuid4().hex[:8]}"
    job = TrackingJob(
        job_id=job_id,
        video_file="/opt/uploads/v.mp4",
        output_dir=f"/opt/uploads/tracking/{job_id}",
        objects=[],
        status=TrackingJobStatus.COMPLETED,
        progress=100.0,
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-02T00:00:00+00:00",
        model_id="base_plus",
    )
    try:
        repo.upsert(entities.job_to_entity(job, dataset_path="/fork/path"))
        row = repo.get(job_id)
        assert row is not None
        restored = entities.job_from_entity(row)
        assert restored.job_id == job_id
        assert restored.status == TrackingJobStatus.COMPLETED
        assert restored.model_id == "base_plus"
        # objects/classes/steps live in their own tables (JobObjects/
        # JobClasses/JobSteps) — the row is slim; their live round-trip is
        # covered by test_object_class_steps_upsert_create_then_update.
        assert restored.classes == []
        assert restored.steps is None
        assert entities.dataset_path_from_entity(row) == "/fork/path"
    finally:
        repo.delete(job_id)


def test_object_class_steps_upsert_create_then_update(table_factory):
    """The JobObjects/JobClasses/JobSteps repositories must round-trip a
    create-then-update against the live SDK.

    Regression: the new repositories' update path called
    ``update_entity(entity=..., etag="*")`` — an ETag on an unconditional
    op, which the real SDK rejects with ``ValueError: Etag is not supported
    for an Unconditional operation``. The in-memory fakes never surface this
    (they are plain dicts), so only a live-Azurite test catches it.
    """
    from cvf_core.domain.models import BoundingBox, ObjectTrack
    from occiplab_api.storage import entities
    from occiplab_api.storage.repositories.class_repository import ClassRepository
    from occiplab_api.storage.repositories.object_repository import ObjectRepository
    from occiplab_api.storage.repositories.steps_repository import StepsRepository

    job_id = f"it-ent-{uuid.uuid4().hex[:8]}"
    obj_repo = ObjectRepository(table_factory)
    cls_repo = ClassRepository(table_factory)
    steps_repo = StepsRepository(table_factory)
    try:
        # --- objects: create then update ---
        obj = ObjectTrack(
            object_id=1, class_id=0, class_name="player", start_frame=0,
            initial_bbox=BoundingBox(10, 10, 50, 60),
        )
        obj_repo.upsert(entities.object_to_entity(job_id, obj))
        assert obj_repo.get(job_id, 1) is not None
        # Update (the path that raised ValueError with etag="*").
        obj2 = ObjectTrack(
            object_id=1, class_id=0, class_name="player", start_frame=5,
            initial_bbox=BoundingBox(12, 12, 52, 62),
        )
        obj_repo.upsert(entities.object_to_entity(job_id, obj2))
        restored = entities.object_from_entity(obj_repo.get(job_id, 1))
        assert restored.start_frame == 5
        assert restored.initial_bbox.x1 == 12

        # --- classes: create then update ---
        cls_repo.upsert(entities.class_to_entity(job_id, {"id": "0", "name": "player", "color": "#ff0000"}))
        assert cls_repo.get(job_id, "0") is not None
        cls_repo.upsert(entities.class_to_entity(job_id, {"id": "0", "name": "player", "color": "#00ff00"}))
        assert entities.class_from_entity(cls_repo.get(job_id, "0"))["color"] == "#00ff00"

        # --- steps: create then update ---
        steps_repo.upsert(entities.steps_to_entity(job_id, {"maxReached": 1, "completed": {"annotate": {"at": "2026-01-01T00:00:00+00:00"}}}))
        assert steps_repo.get(job_id) is not None
        steps_repo.upsert(entities.steps_to_entity(job_id, {"maxReached": 3, "completed": {"annotate": {"at": "2026-01-01T00:00:00+00:00"}, "tracking": {"at": "2026-01-02T00:00:00+00:00"}}}))
        restored_steps = entities.steps_from_entity(steps_repo.get(job_id))
        assert restored_steps["maxReached"] == 3
        assert "tracking" in restored_steps["completed"]
    finally:
        obj_repo.delete_by_job(job_id)
        cls_repo.delete_by_job(job_id)
        steps_repo.delete_by_job(job_id)


def test_counter_allocation_through_real_table(table_factory):
    from occiplab_api.storage.repositories.counter_repository import CounterRepository

    repo = CounterRepository(table_factory)
    name = f"it-counter-{uuid.uuid4().hex[:8]}"
    try:
        # First allocation: row does not exist -> returns default, stores default+1.
        assert repo.allocate(name, 1001) == 1001
        assert repo.get(name) == 1002
        # Subsequent allocations advance monotonically.
        assert repo.allocate(name, 1001) == 1002
        assert repo.allocate(name, 1001) == 1003
        assert repo.get(name) == 1004
    finally:
        # Clean up the counter row.
        table_factory.execute(
            lambda: table_factory.get("appcounters").delete_entity(
                partition_key="counters", row_key=name
            )
        )


# ---------------------------------------------------------------------------
# ETag optimistic concurrency
# ---------------------------------------------------------------------------

def test_concurrent_job_upserts_do_not_lose_data(table_factory):
    """Two threads upserting the same job row must both succeed (the loser
    re-reads + retries on the ETag conflict) and the final row must reflect
    one of the two writes — never a torn/missing row."""
    import threading

    from cvf_core.domain.models import TrackingJob, TrackingJobStatus
    from occiplab_api.storage import entities
    from occiplab_api.storage.repositories.job_repository import JobRepository

    repo = JobRepository(table_factory)
    job_id = f"it-conc-{uuid.uuid4().hex[:8]}"

    def _make_job(status: TrackingJobStatus, progress: float) -> TrackingJob:
        return TrackingJob(
            job_id=job_id,
            video_file="/opt/uploads/v.mp4",
            output_dir=f"/opt/uploads/tracking/{job_id}",
            objects=[],
            status=status,
            progress=progress,
            created_at="2026-01-01T00:00:00+00:00",
            updated_at="2026-01-01T00:00:00+00:00",
        )

    errors: list[Exception] = []

    def _upsert(status: TrackingJobStatus, progress: float) -> None:
        try:
            repo.upsert(entities.job_to_entity(_make_job(status, progress)))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    try:
        threads = [
            threading.Thread(target=_upsert, args=(TrackingJobStatus.TRACKING, 25.0)),
            threading.Thread(target=_upsert, args=(TrackingJobStatus.TRACKING, 75.0)),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"concurrent upsert raised: {errors}"
        row = repo.get(job_id)
        assert row is not None, "the row must exist after concurrent upserts"
        restored = entities.job_from_entity(row)
        # The final state is one of the two writes (last writer wins), with a
        # consistent progress value — never a torn mix.
        assert restored.progress in (25.0, 75.0)
        assert restored.status == TrackingJobStatus.TRACKING
    finally:
        repo.delete(job_id)


def test_counter_allocation_retries_on_etag_conflict(table_factory):
    """A lost counter update (HTTP 412) is re-read and retried; the allocation
    still returns a unique, monotonic value.

    The API is single-process with rare allocations, so a modest contention
    level (4 threads) is realistic — enough to force ETag conflicts without
    exhausting the bounded 5-attempt retry.
    """
    import threading

    from occiplab_api.storage.repositories.counter_repository import CounterRepository

    repo = CounterRepository(table_factory)
    name = f"it-counter-conc-{uuid.uuid4().hex[:8]}"
    values: list[int] = []
    errors: list[Exception] = []

    def _allocate() -> None:
        try:
            values.append(repo.allocate(name, 5000))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    try:
        threads = [threading.Thread(target=_allocate) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"concurrent allocation raised: {errors}"
        # Every allocation is unique and starts at the default.
        assert len(values) == 4
        assert len(set(values)) == 4, f"allocations were not unique: {values}"
        assert min(values) == 5000
        # The counter advanced by exactly the number of allocations.
        assert repo.get(name) == 5000 + 4
    finally:
        table_factory.execute(
            lambda: table_factory.get("appcounters").delete_entity(
                partition_key="counters", row_key=name
            )
        )


# ---------------------------------------------------------------------------
# Blob Storage (Stage 1 uploads) — real SDK against a live Azurite blob endpoint
# ---------------------------------------------------------------------------

AZURITE_BLOB_PORT = 10000
AZURITE_BLOB_URL = f"http://{AZURITE_HOST}:{AZURITE_BLOB_PORT}/devstoreaccount1"


def _blob_reachable() -> bool:
    """True when something is listening on the Azurite blob port."""
    try:
        with socket.create_connection((AZURITE_HOST, AZURITE_BLOB_PORT), timeout=1.0):
            return True
    except OSError:
        return False


@pytest.fixture()
def blob_client():
    """A real BlobClient pointed at Azurite, with the video container created."""
    from cvf_core.blob import BlobClient
    from occiplab_api.config import BlobSettings

    settings = BlobSettings(
        account_url=AZURITE_BLOB_URL,
        public_account_url=AZURITE_BLOB_URL,
        account_key=AZURITE_DEV_KEY,
        connection_string=(
            f"DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;"
            f"AccountKey={AZURITE_DEV_KEY};BlobEndpoint={AZURITE_BLOB_URL};"
        ),
        video_container="videos",
        dataset_container="datasets",
        training_container="training",
        logs_container="job-logs",
        signed_url_ttl_seconds=60,
        staging_max_age_hours=24,
        cors_origins=("http://localhost:5173",),
        retry_max_attempts=3,
        retry_backoff_seconds=0.1,
    )
    client = BlobClient(settings)
    client.ensure_containers(("videos", "datasets", "training"))
    yield client


@pytest.mark.skipif(
    not _blob_reachable(),
    reason="Azurite blob endpoint is not reachable on 127.0.0.1:10000 — start it to run the blob integration tests",
)
class TestBlobUploads:
    """Upload -> list -> range-serve -> metadata -> delete, end to end."""

    def test_blocks_are_staged_listed_committed_and_read_back(self, blob_client):
        """The upload path the browser uses: stage blocks, list the uncommitted ones (resume), commit the list."""
        import base64
        import io

        container = "videos"
        key = f"it-blocks/{uuid.uuid4().hex[:8]}.bin"
        parts = [b"a" * 1024, b"b" * 1024, b"c" * 300]
        ids = [base64.b64encode(f"{i:06d}".encode("ascii")).decode("ascii") for i in range(len(parts))]
        try:
            assert blob_client.get_stored_blocks(container, key) == []  # a fresh upload has nothing stored
            for block_id, data in zip(ids, parts):
                blob_client.stage_block(container, key, block_id, io.BytesIO(data), len(data))
            stored = blob_client.get_stored_blocks(container, key)
            assert [name for name, _ in stored] == ids  # resume sees every staged block
            blob_client.commit_block_list(container, key, ids, "video/mp4")
            assert blob_client.get_size(container, key) == sum(len(p) for p in parts)
            assert blob_client.download_bytes(container, key) == b"".join(parts)
        finally:
            blob_client.delete(container, key)

    def test_upload_list_range_delete_roundtrip(self, blob_client, tmp_path):
        from cvf_core.blob import keys

        container = "videos"
        video_id = f"it-{uuid.uuid4().hex[:8]}.mp4"
        key = keys.legacy_video_key(video_id)
        payload = b"fake-video-bytes" * 4096  # 40 KiB

        assert blob_client.health_check()

        # Upload.
        import io

        blob_client.upload_stream(
            io.BytesIO(payload), container, key, content_type="video/mp4", size_hint=len(payload)
        )
        try:
            replacement = b"updated-video-bytes"
            blob_client.upload_bytes(replacement, container, key, content_type="video/mp4")
            assert blob_client.download_bytes(container, key) == replacement

            # List (keys are container-relative, so list the whole container).
            blobs = blob_client.list_blobs(container, "")
            names = [b["name"] for b in blobs]
            assert key in names
            size_entry = next(b for b in blobs if b["name"] == key)
            assert size_entry["size"] == len(replacement)

            # Range download returns the exact slice.
            slice_ = blob_client.download_range(container, key, 10, 20)
            assert slice_ == replacement[10:30]

            # get_size matches.
            assert blob_client.get_size(container, key) == len(replacement)

            # Download to a local file (the staging path).
            dest = tmp_path / "staged" / video_id
            written = blob_client.download(container, key, dest)
            assert written == len(replacement)
            assert dest.read_bytes() == replacement
        finally:
            # Delete.
            assert blob_client.delete(container, key) is True
            assert blob_client.get_size(container, key) is None
            assert blob_client.exists(container, key) is False

    def test_download_missing_blob_raises_file_not_found(self, blob_client):
        from cvf_core.blob import keys

        key = keys.legacy_video_key(f"missing-{uuid.uuid4().hex[:8]}.mp4")
        with pytest.raises(FileNotFoundError):
            blob_client.download_bytes("videos", key)
        with pytest.raises(FileNotFoundError):
            blob_client.download_range("videos", key, 0, 10)

    def test_delete_prefix_removes_all(self, blob_client):
        from cvf_core.blob import keys

        job_id = f"it-{uuid.uuid4().hex[:8]}"
        prefix = keys.dataset_prefix(job_id)
        blob_client.upload_bytes(b"a", "datasets", keys.dataset_key(job_id, "objects.json"))
        blob_client.upload_bytes(b"b", "datasets", keys.dataset_key(job_id, "masks/000001_obj1.png"))
        try:
            assert len(blob_client.list_blobs("datasets", prefix)) == 2
            deleted = blob_client.delete_prefix("datasets", prefix)
            assert deleted == 2
            assert blob_client.list_blobs("datasets", prefix) == []
        finally:
            blob_client.delete_prefix("datasets", prefix)

    def test_presigned_upload_sas_roundtrip(self, blob_client):
        """generate_upload_sas must mint a URL the browser can PUT to.

        Regression: the 12.25.0 credential exposes ``account_key`` (not
        ``key``); a wrong attribute lookup made generate_blob_sas raise
        "Either user_delegation_key or account_key must be provided".
        """
        import urllib.request

        from cvf_core.blob import keys

        container = "videos"
        video_id = f"it-{uuid.uuid4().hex[:8]}.mp4"
        key = keys.legacy_video_key(video_id)
        payload = b"presigned-video-bytes" * 1024
        try:
            url = blob_client.generate_upload_sas(container, key)
            assert url.startswith("http") and "sig=" in url
            req = urllib.request.Request(
                url, data=payload, method="PUT", headers={"x-ms-blob-type": "BlockBlob"}
            )
            with urllib.request.urlopen(req) as resp:
                assert 200 <= resp.status < 300
            assert blob_client.get_size(container, key) == len(payload)
            assert blob_client.download_bytes(container, key) == payload
        finally:
            blob_client.delete(container, key)


def test_run_repository_etag_guard_against_real_table(table_factory):
    """The conditional update must really lose when the row moved on."""
    from cvf_core.domain.state_machine import RunState
    from cvf_core.queue.messages import JobKind
    from occiplab_api.dispatch.runs import RunRecord, utcnow
    from occiplab_api.storage.repositories.run_repository import RunRepository

    repo = RunRepository(table_factory)
    job_id = f"it-{uuid.uuid4().hex[:8]}"
    run = RunRecord(job_id=job_id, attempt_id="A1", kind=JobKind.TRACKING_RUN, user_id=1000,
                    state=RunState.QUEUED, queued_at=utcnow())
    try:
        assert repo.create(run.to_entity()) is True
        assert repo.create(run.to_entity()) is False  # duplicate attempt id

        first = repo.get(job_id, "A1")
        stale_etag = first["etag"]
        loaded = RunRecord.from_entity(first)
        assert loaded.state is RunState.QUEUED and loaded.kind is JobKind.TRACKING_RUN

        loaded.state = RunState.STARTING
        loaded.lease_owner = "w1"
        loaded.lease_expires_at = utcnow()
        assert repo.update_if_match(loaded.to_entity(), stale_etag) is True

        loaded.state = RunState.CANCELLED  # a writer holding the OLD etag
        assert repo.update_if_match(loaded.to_entity(), stale_etag) is False
        now = RunRecord.from_entity(repo.get(job_id, "A1"))
        assert now.state is RunState.STARTING and now.lease_owner == "w1"

        active = [r for r in repo.list_active() if r["PartitionKey"] == job_id]
        assert len(active) == 1
    finally:
        repo.delete_by_job(job_id)


def test_run_repository_lists_one_users_rows_without_the_heavy_columns(table_factory):
    """The all-runs list asks the table for one user and reads only the columns it shows (#823)."""
    from cvf_core.queue.messages import JobKind
    from occiplab_api.dispatch.runs import RunRecord, utcnow
    from occiplab_api.storage.repositories.run_repository import RunRepository

    repo = RunRepository(table_factory)
    job_id = f"it-{uuid.uuid4().hex[:8]}"
    user = 880000 + uuid.uuid4().int % 100000
    try:
        for attempt, owner in (("A1", user), ("A2", user + 1)):
            run = RunRecord(job_id=job_id, attempt_id=attempt, kind=JobKind.TRACKING_RUN, user_id=owner, queued_at=utcnow(),
                            request_ref="secret/ref", lease_owner="worker-1", result={"x": 1})
            assert repo.create(run.to_entity())
        rows = repo.list_for_user(user)
        assert [r["RowKey"] for r in rows] == ["A1"]
        assert not {"requestRef", "leaseOwner", "resultJson"} & set(rows[0])
    finally:
        repo.delete_by_job(job_id)


@pytest.mark.skipif(not _blob_reachable(), reason="Azurite blob endpoint is not reachable on 127.0.0.1:10000")
def test_pinned_download_against_real_blob_storage(blob_client, tmp_path):
    """If-Match on the real service: a changed blob fails with BlobModifiedError."""
    from cvf_core.blob.client import BlobModifiedError

    key = f"it-{uuid.uuid4().hex[:8]}/pinned.bin"
    try:
        blob_client.upload_bytes(b"original", "videos", key)
        etag = blob_client.get_properties("videos", key)["etag"]
        assert blob_client.download("videos", key, tmp_path / "a", etag=etag) == 8
        blob_client.upload_bytes(b"replaced-bytes", "videos", key)
        with pytest.raises(BlobModifiedError):
            blob_client.download("videos", key, tmp_path / "b", etag=etag)
        assert not (tmp_path / "b").exists()
    finally:
        blob_client.delete("videos", key)


@pytest.mark.skipif(not _blob_reachable(), reason="Azurite blob endpoint is not reachable on 127.0.0.1:10000")
def test_lock_lease_against_real_blob_storage(blob_client):
    key = f"locks/it-{uuid.uuid4().hex[:8]}"
    first = blob_client.acquire_lock("videos", key, 15)
    try:
        assert first
        assert blob_client.acquire_lock("videos", key, 15) is None
        assert blob_client.renew_lock("videos", key, first) is True
        blob_client.release_lock("videos", key, first)
        second = blob_client.acquire_lock("videos", key, 15)
        assert second and second != first
        blob_client.release_lock("videos", key, second)
    finally:
        blob_client.delete("videos", key)
