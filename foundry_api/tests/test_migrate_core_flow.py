"""Jobs from before the draft and versions model move over without losing anything, and running the move twice is harmless."""

from __future__ import annotations

import asyncio
import io
import json

import numpy as np
from PIL import Image

from cvf_core.blob import keys
from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from foundry_api.migrate_core_flow import migrate_all, migrate_job
from foundry_api.storage import entities


def _mask() -> bytes:
    array = np.zeros((20, 40), dtype=np.uint8)
    array[4:10, 5:15] = 255
    out = io.BytesIO()
    Image.fromarray(array).save(out, format="PNG")
    return out.getvalue()


def _old_job(container, job_id, *, status=TrackingJobStatus.COMPLETED, with_dataset=True, reviewed=False, trained=False):
    """A job as the old code left it: object rows without a state, a dataset, maybe a review and a model."""
    job = TrackingJob(
        job_id=job_id, video_file="clip.mp4", output_dir="x", objects=[], status=status,
        created_at="2026-11-01T00:00:00+00:00", updated_at="2026-11-01T00:00:00+00:00", user_id=1,
    )
    container.job_repo.upsert(entities.job_to_entity(job))
    row = entities.object_to_entity(job_id, __import__("cvf_core.domain.models", fromlist=["ObjectTrack"]).ObjectTrack.from_dict({
        "object_id": 1, "class_id": 0, "class_name": "car", "start_frame": 0, "initial_bbox": {"x1": 5, "y1": 4, "x2": 15, "y2": 10},
    }))
    row.pop("trackState")  # rows written before states existed have no such column
    row.pop("trackedAt")
    container.object_repo.upsert(row)
    if with_dataset:
        bucket = container.settings.blob.dataset_container
        for frame in range(2):
            key = f"{frame:06d}"
            container.blob_client.upload_bytes(_mask(), bucket, keys.dataset_key(job_id, f"masks/{key}_obj1.png"))
            container.blob_client.upload_bytes(b"0 0.250000 0.350000 0.250000 0.300000\n", bucket, keys.dataset_key(job_id, f"labels/{key}.txt"))
        container.blob_client.upload_bytes(
            json.dumps([{"object_id": 1, "class_id": 0, "class_name": "car", "start_frame": 0}]).encode(), bucket, keys.dataset_key(job_id, "objects.json"),
        )
    if reviewed:
        container.review_repo.upsert(entities.review_to_entity(job_id, {"completed": True, "framesReviewed": 2, "totalFrames": 2, "updatedAt": "2026-11-02T00:00:00+00:00"}))
    if trained:
        asyncio.run(container.services["training"]._update_run(
            f"train-{job_id}", status="COMPLETED", annotationJobId=job_id, modelId="yolov8n", startedAt="2026-11-03T00:00:00+00:00",
        ))


def _states(container, job_id):
    return {int(r["RowKey"]): r.get("trackState") for r in container.object_repo.list(job_id)}


def test_a_dry_run_reports_what_would_change_and_changes_nothing(fake_container):
    _old_job(fake_container, "j1", reviewed=True, trained=True)
    report = asyncio.run(migrate_job(fake_container, "j1", dry_run=True))
    assert report["objectsSet"] == {"tracked": [1]}
    assert report["importedVersion"] == "v1 (review finished)" and report["trainingRunsLinked"] == ["train-j1"]
    assert _states(fake_container, "j1") == {1: None}
    assert asyncio.run(fake_container.services["versions"].list("j1")) == []


def test_a_finished_job_gets_tracked_objects_an_imported_version_and_its_model_is_linked(fake_container):
    _old_job(fake_container, "j2", reviewed=True, trained=True)
    report = asyncio.run(migrate_job(fake_container, "j2", dry_run=False))
    assert _states(fake_container, "j2") == {1: "tracked"}
    versions = asyncio.run(fake_container.services["versions"].list("j2"))
    assert [(v["name"], v["state"], v["source"], v["frameCount"]) for v in versions] == [("v1", "ready", "imported", 2)]
    run = asyncio.run(fake_container.services["training"].list_runs(job_ids={"j2"}))[0]
    assert run["versionId"] == versions[0]["versionId"] and report["trainingRunsLinked"] == ["train-j2"]
    # The version holds the frozen files.
    files = {b["name"] for b in fake_container.blob_client.list_blobs(
        fake_container.settings.blob.dataset_version_container, keys.version_prefix("j2", versions[0]["versionId"]))}
    assert any(n.endswith("/split.json") for n in files) and any(n.endswith("/labels/000001.txt") for n in files)


def test_running_it_twice_changes_nothing_the_second_time(fake_container):
    _old_job(fake_container, "j3", reviewed=True)
    asyncio.run(migrate_job(fake_container, "j3", dry_run=False))
    again = asyncio.run(migrate_job(fake_container, "j3", dry_run=False))
    assert again["objectsSet"] == {} and again["importedVersion"] is None
    assert len(asyncio.run(fake_container.services["versions"].list("j3"))) == 1


def test_a_job_nobody_finished_gets_no_version_and_its_objects_stay_new(fake_container):
    _old_job(fake_container, "j4", status=TrackingJobStatus.FAILED, with_dataset=False)
    report = asyncio.run(migrate_job(fake_container, "j4", dry_run=False))
    assert report["objectsSet"] == {"new": [1]} and report["importedVersion"] is None
    assert asyncio.run(fake_container.services["versions"].list("j4")) == []


def test_a_tracked_job_that_was_never_reviewed_or_trained_keeps_working_without_a_version(fake_container):
    _old_job(fake_container, "j5")
    report = asyncio.run(migrate_job(fake_container, "j5", dry_run=False))
    assert _states(fake_container, "j5") == {1: "tracked"} and report["importedVersion"] is None


def test_migrate_all_visits_every_job_and_can_be_limited_to_one(fake_container):
    _old_job(fake_container, "ja", reviewed=True)
    _old_job(fake_container, "jb", reviewed=True)
    reports = asyncio.run(migrate_all(fake_container, dry_run=True))
    assert [r["jobId"] for r in reports] == ["ja", "jb"]
    only = asyncio.run(migrate_all(fake_container, dry_run=True, only="jb"))
    assert [r["jobId"] for r in only] == ["jb"]
