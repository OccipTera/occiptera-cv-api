"""Regression tests for ``DELETE /tracking/jobs/{job_id}``.

Covers that deleting a job removes the table record, the uploaded video blob,
the per-job dataset dir, and the worker files, and that the table no longer
contains the job. The video lives in the ``videos`` blob container (a
FakeBlobClient in these tests); the delete route removes the blob + staged
copy and reports any orphaned artifacts.
"""

import pytest
from fastapi.testclient import TestClient


def _seed_job(container, upload_root, worker_dir, job_id="1001", **kwargs):
    """Seed a job row + a video blob + on-disk dataset/worker files for a delete test."""
    from foundry_api.blob import keys
    from foundry_api.models import TrackingJob, TrackingJobStatus
    from foundry_api.storage import entities

    video_file = f"{job_id}.mp4"
    # The video is job-anchored in blob (videos/{job_id}/{video_file}).
    container.blob_client.upload_bytes(
        b"fake-video-bytes",
        container.settings.blob.video_container,
        keys.video_key(job_id, video_file),
    )
    dataset = upload_root / "tracking" / job_id
    dataset.mkdir(parents=True)
    (dataset / "objects.json").write_text("{}", encoding="utf-8")

    defaults = dict(
        job_id=job_id,
        video_file=video_file,
        output_dir=str(dataset),
        objects=[],
        status=TrackingJobStatus.COMPLETED,
        progress=0.0,
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )
    defaults.update(kwargs)
    job = TrackingJob(**defaults)
    container.job_repo.upsert(entities.job_to_entity(job))

    # Seed the worker files the route must clean up.
    (worker_dir / f"{job_id}.job.json").write_text("{}", encoding="utf-8")
    (worker_dir / f"{job_id}.log.jsonl").write_text("", encoding="utf-8")
    return video_file, dataset


@pytest.fixture()
def env(fake_container):
    """Yield (TestClient, container, upload_root, worker_dir)."""
    from pathlib import Path

    from foundry_api.main import app

    upload_root = Path(fake_container.settings.upload_dir)
    worker_dir = Path(fake_container.settings.tracking_jobs_dir)
    with TestClient(app) as client:
        yield client, fake_container, upload_root, worker_dir


def test_delete_job_removes_record_video_dataset_and_worker_files(env):
    client, container, upload_root, worker_dir = env
    video_name, dataset = _seed_job(container, upload_root, worker_dir)

    resp = client.delete("/tracking/jobs/1001")
    assert resp.status_code == 200
    assert "deleted" in resp.json()["message"]
    # No orphaned artifacts on a clean delete.
    assert resp.json()["orphanedArtifacts"] == []

    # Table record is gone.
    assert container.job_repo.get("1001") is None

    # Video blob was removed (the whole job video folder is deleted).
    from foundry_api.blob import keys

    assert container.blob_client.get_size(
        container.settings.blob.video_container, keys.video_key("1001", video_name)
    ) is None

    # Dataset dir was removed.
    assert not dataset.exists()

    # Worker files were removed (the stop marker is created then cleaned up).
    assert not (worker_dir / "1001.job.json").exists()
    assert not (worker_dir / "1001.log.jsonl").exists()
    assert not (worker_dir / "1001.stop").exists()


def test_delete_job_removes_active_and_removed_videos(env):
    """The delete removes the whole job video folder (active + removed/).

    A re-upload moves the old video under ``videos/{job_id}/removed/``; deleting
    the job must clean up both the active video and the removed ones (the whole
    ``videos/{job_id}/`` prefix), not just the active one.
    """
    client, container, upload_root, worker_dir = env
    from foundry_api.blob import keys
    from foundry_api.models import TrackingJob, TrackingJobStatus
    from foundry_api.storage import entities

    job_id = "1002"
    active = "active-guid.mp4"
    removed = "old-guid.mp4"
    container.blob_client.upload_bytes(
        b"active", container.settings.blob.video_container,
        keys.video_key(job_id, active),
    )
    container.blob_client.upload_bytes(
        b"removed", container.settings.blob.video_container,
        keys.removed_video_key(job_id, removed),
    )
    job = TrackingJob(
        job_id=job_id,
        video_file=active,
        output_dir="",
        objects=[],
        status=TrackingJobStatus.COMPLETED,
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )
    container.job_repo.upsert(entities.job_to_entity(job))

    resp = client.delete(f"/tracking/jobs/{job_id}")
    assert resp.status_code == 200
    assert "deleted" in resp.json()["message"]
    # Both the active and the removed video are gone.
    assert container.blob_client.get_size(
        container.settings.blob.video_container, keys.video_key(job_id, active)
    ) is None
    assert container.blob_client.get_size(
        container.settings.blob.video_container,
        keys.removed_video_key(job_id, removed),
    ) is None
    assert container.job_repo.get(job_id) is None


def test_delete_missing_job_raises_404(env):
    client, _, _, _ = env
    resp = client.delete("/tracking/jobs/9999")
    assert resp.status_code == 404


def test_delete_job_cascades_object_class_and_steps_rows(env):
    """Deleting a job removes its JobObjects / JobClasses / JobSteps rows."""
    client, container, _, _ = env
    from foundry_api.models import ObjectTrack, TrackingJob, TrackingJobStatus
    from foundry_api.storage import entities

    job_id = "1003"
    video_file = f"{job_id}.mp4"
    from foundry_api.blob import keys

    container.blob_client.upload_bytes(
        b"fake-video-bytes",
        container.settings.blob.video_container,
        keys.video_key(job_id, video_file),
    )
    job = TrackingJob(
        job_id=job_id,
        video_file=video_file,
        output_dir="",
        status=TrackingJobStatus.COMPLETED,
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )
    container.job_repo.upsert(entities.job_to_entity(job))

    # Seed the per-entity rows the cascade must remove.
    obj = ObjectTrack.from_dict(
        {
            "object_id": 1,
            "class_id": 0,
            "class_name": "player",
            "start_frame": 0,
            "initial_bbox": {"x1": 1, "y1": 1, "x2": 2, "y2": 2},
        }
    )
    container.object_repo.upsert(entities.object_to_entity(job_id, obj))
    container.class_repo.upsert(
        entities.class_to_entity(job_id, {"id": "0", "name": "player", "color": "#ff0000"})
    )
    container.steps_repo.upsert(
        entities.steps_to_entity(
            job_id,
            {"maxReached": 1, "completed": {"annotate": {"at": "t"}}, "status": {}, "updatedAt": "t"},
        )
    )
    # Sanity: the rows exist before the delete.
    assert container.object_repo.get(job_id, 1) is not None
    assert container.class_repo.get(job_id, "0") is not None
    assert container.steps_repo.get(job_id) is not None

    resp = client.delete(f"/tracking/jobs/{job_id}")
    assert resp.status_code == 200

    # All per-entity rows are gone.
    assert container.object_repo.get(job_id, 1) is None
    assert container.class_repo.get(job_id, "0") is None
    assert container.steps_repo.get(job_id) is None
    assert container.job_repo.get(job_id) is None


# ---------------------------------------------------------------------------
# Key normalization (replaces the old _resolve_video_path URL-mapping tests)
# ---------------------------------------------------------------------------

def test_normalize_video_id_maps_http_url_to_basename(env):
    from foundry_api.blob import keys

    assert keys.normalize_video_id("http://localhost:8000/uploads/1001.mp4") == "1001.mp4"
    # https and a nested path both reduce to the basename.
    assert keys.normalize_video_id("https://host/uploads/sub/dir/vid.mp4") == "vid.mp4"


def test_normalize_video_id_handles_local_paths(env):
    from foundry_api.blob import keys

    # Local filesystem paths (the legacy stored form) reduce to the basename.
    assert keys.normalize_video_id("/opt/uploads/1001.mp4") == "1001.mp4"
    assert keys.normalize_video_id("C:\\uploads\\clip.mp4") == "clip.mp4"
    # A bare filename passes through.
    assert keys.normalize_video_id("clip.mp4") == "clip.mp4"


def test_video_key_layout(env):
    from foundry_api.blob import keys

    # Keys are container-relative (the container name is not part of the key).
    # Job-anchored: {job_id}/{video_file} inside the videos container.
    assert keys.video_key("1001", "clip.mp4") == "1001/clip.mp4"
    # Replaced videos live under the job's removed/ subfolder.
    assert keys.removed_video_key("1001", "clip.mp4") == "1001/removed/clip.mp4"
    # Legacy (job-less) top-level key.
    assert keys.legacy_video_key("clip.mp4") == "clip.mp4"
    assert keys.dataset_prefix("1001") == "1001/"
    assert keys.dataset_key("1001", "masks/000001_obj1.png") == "1001/masks/000001_obj1.png"
