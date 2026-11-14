"""Regression tests for job persistence via the Azure Table entity round-trip.

Covers:
- a legacy job payload with a removed external-export field loads fine
  (unknown fields are ignored on load);
- the entity round-trip (``job_to_entity`` -> ``job_from_entity``) preserves
  all fields including review.
"""

import pytest


def test_legacy_removed_field_is_ignored_on_load():
    """A legacy payload with a removed external-export field loads fine —
    unknown fields are ignored by ``from_dict``."""
    from foundry_api.models import TrackingJob, TrackingJobStatus

    payload = {
        "job_id": "job-x",
        "video_path": "/opt/uploads/v.mp4",
        "output_dir": "/opt/uploads/tracking/job-x",
        "status": "COMPLETED",
        "externalExport": {"taskId": 4242, "projectId": 7,
                           "url": "http://example/tasks/4242",
                           "sentAt": "2026-10-10T00:00:00+00:00"},
    }
    job = TrackingJob.from_dict(payload)
    assert job.status == TrackingJobStatus.COMPLETED
    # The removed field is not part of the model anymore.
    assert not hasattr(job, "externalExport")


def test_entity_roundtrip_preserves_all_fields():
    """The entity round-trip preserves all (slim) job fields.

    Objects/classes/steps are no longer on the job row (jobs-endpoint
    decomposition) — they live in the JobObjects / JobClasses / JobSteps
    tables and round-trip via their own entity helpers (covered in
    test_storage_roundtrip.py).
    """
    from foundry_api.models import TrackingJob, TrackingJobStatus
    from foundry_api.storage import entities

    job = TrackingJob(
        job_id="1001",
        video_file="/opt/uploads/v.mp4",
        output_dir="/opt/uploads/tracking/1001",
        status=TrackingJobStatus.COMPLETED,
        progress=100.0,
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-02T00:00:00+00:00",
        model_id="base_plus",
        draft=False,
        modified=False,
    )
    entity = entities.job_to_entity(job)
    restored = entities.job_from_entity(entity)

    assert restored.job_id == "1001"
    assert restored.video_file == "/opt/uploads/v.mp4"
    assert restored.output_dir == "/opt/uploads/tracking/1001"
    assert restored.status == TrackingJobStatus.COMPLETED
    assert restored.progress == 100.0
    assert restored.model_id == "base_plus"
    assert restored.draft is False
    assert restored.modified is False
    # The decomposed collections are not on the row anymore.
    assert "objectsJson" not in entity
    assert "classesJson" not in entity
    assert "stepsJson" not in entity
    # Drawn seed boxes are derivable from objects — no boxesJson column.
    assert "boxesJson" not in entity
    assert restored.objects == []
    assert restored.classes == []
    assert restored.steps is None


def test_roundtrip_to_dict_from_dict_preserves_review():
    from foundry_api.models import TrackingJob, TrackingJobStatus

    review = {"completed": True, "framesReviewed": 10, "totalFrames": 10,
              "updatedAt": "2026-10-29T00:00:00+00:00"}
    job = TrackingJob(
        job_id="j", video_file="v", output_dir="o",
        status=TrackingJobStatus.COMPLETED, review=review,
    )
    restored = TrackingJob.from_dict(job.to_dict())
    assert restored.review == review
