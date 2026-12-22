"""Repository round-trip tests.

Every ``models.py`` field and every table entity type must survive the
``*_to_entity`` -> ``*_from_entity`` round-trip intact. These are pure unit
tests against the in-memory entity mapping — no Azurite required.

The job round-trip is covered in ``test_jobs_persistence.py``; this module
covers the remaining tables: reannotation, review, training run, job-training
link, video, and counter.
"""

import pytest

# ---------------------------------------------------------------------------
# jobreannotation
# ---------------------------------------------------------------------------

def test_reannotation_roundtrip_preserves_summary_and_issues():
    from occiplab_api.storage import entities

    reannotation = {
        "summary": {"totalFrames": 10, "goodFrames": 8, "flaggedFrames": 2},
        "issues": [
            {"frameId": "000001", "fileName": "000001.jpg",
             "errors": ["mask missing"], "warnings": [], "status": "pending"},
            {"frameId": "000005", "fileName": "000005.jpg",
             "errors": ["low confidence"], "warnings": ["small"], "status": "ignored"},
        ],
        "updatedAt": "2026-01-01T00:00:00+00:00",
    }
    entity = entities.reannotation_to_entity("1001", reannotation)
    assert entity["PartitionKey"] == "1001"
    assert entity["RowKey"] == "reannotation"

    restored = entities.reannotation_from_entity(entity)
    assert restored["summary"] == reannotation["summary"]
    assert restored["issues"] == reannotation["issues"]
    assert restored["updatedAt"] == reannotation["updatedAt"]


def test_reannotation_roundtrip_handles_empty_state():
    from occiplab_api.storage import entities

    # A clean pass: no issues, a summary, an update time.
    entity = entities.reannotation_to_entity(
        "2002", {"summary": {"totalFrames": 3, "goodFrames": 3, "flaggedFrames": 0},
                 "issues": [], "updatedAt": "2026-01-02T00:00:00+00:00"}
    )
    restored = entities.reannotation_from_entity(entity)
    assert restored["issues"] == []
    assert restored["summary"]["flaggedFrames"] == 0


def test_reannotation_roundtrip_none_issues_default_to_empty_list():
    from occiplab_api.storage import entities

    entity = entities.reannotation_to_entity("3003", {"summary": None, "issues": None, "updatedAt": None})
    restored = entities.reannotation_from_entity(entity)
    assert restored["issues"] == []
    assert restored["summary"] is None


# ---------------------------------------------------------------------------
# jobreview
# ---------------------------------------------------------------------------

def test_review_roundtrip_preserves_all_fields():
    from occiplab_api.storage import entities

    review = {"completed": True, "framesReviewed": 42, "totalFrames": 100,
              "updatedAt": "2026-01-03T00:00:00+00:00"}
    entity = entities.review_to_entity("1001", review)
    assert entity["PartitionKey"] == "1001"
    assert entity["RowKey"] == "review"

    restored = entities.review_from_entity(entity)
    assert restored == review


def test_review_roundtrip_defaults_for_missing_review():
    from occiplab_api.storage import entities

    entity = entities.review_to_entity("4004", None)
    restored = entities.review_from_entity(entity)
    assert restored["completed"] is False
    assert restored["framesReviewed"] == 0
    assert restored["totalFrames"] == 0
    assert restored["updatedAt"] is None


# ---------------------------------------------------------------------------
# trainingruns
# ---------------------------------------------------------------------------

def test_training_run_roundtrip_preserves_all_fields():
    from occiplab_api.storage import entities

    run = {
        "status": "COMPLETED",
        "percent": 100.0,
        "annotationJobId": "1001",
        "modelId": "yolov8n",
        "modelPath": "/opt/uploads/training/run-1/models/best.pt",
        "error": None,
        "startedAt": "2026-01-01T00:00:00+00:00",
        "finishedAt": "2026-01-01T01:00:00+00:00",
        "metrics": [
            {"epoch": 1, "total": 3, "boxLoss": 0.9, "map5095": 0.3},
            {"epoch": 2, "total": 3, "boxLoss": 0.8, "map5095": 0.4},
        ],
        "finalMetrics": {"val_mAP50": 0.7, "val_mAP50_95": 0.4},
    }
    entity = entities.training_run_to_entity("run-1", run)
    assert entity["PartitionKey"] == "runs"
    assert entity["RowKey"] == "run-1"

    restored = entities.training_run_from_entity(entity)
    assert restored["status"] == "COMPLETED"
    assert restored["percent"] == 100.0
    assert restored["annotationJobId"] == "1001"
    assert restored["modelId"] == "yolov8n"
    assert restored["modelPath"] == run["modelPath"]
    assert restored["error"] is None
    assert restored["startedAt"] == run["startedAt"]
    assert restored["finishedAt"] == run["finishedAt"]
    assert restored["metrics"] == run["metrics"]
    assert restored["finalMetrics"] == run["finalMetrics"]


def test_training_run_roundtrip_omits_metrics_when_absent():
    from occiplab_api.storage import entities

    run = {"status": "PREPARING", "percent": 0.0, "annotationJobId": "1001",
           "modelId": "yolov8n", "modelPath": None, "error": None,
           "startedAt": "2026-01-01T00:00:00+00:00", "finishedAt": None}
    entity = entities.training_run_to_entity("run-2", run)
    restored = entities.training_run_from_entity(entity)
    # metrics / finalMetrics are absent (not empty lists) when never set.
    assert "metrics" not in restored
    assert "finalMetrics" not in restored
    assert restored["status"] == "PREPARING"


# ---------------------------------------------------------------------------
# jobtraining
# ---------------------------------------------------------------------------

def test_job_training_roundtrip_preserves_link():
    from occiplab_api.storage import entities

    entity = entities.job_training_to_entity("1001", "run-1", True, "2026-01-01T01:00:00+00:00")
    assert entity["PartitionKey"] == "1001"
    assert entity["RowKey"] == "training"

    restored = entities.job_training_from_entity(entity)
    assert restored["lastRunId"] == "run-1"
    assert restored["completed"] is True
    assert restored["updatedAt"] == "2026-01-01T01:00:00+00:00"


def test_job_training_roundtrip_handles_incomplete_link():
    from occiplab_api.storage import entities

    # A run started but not yet completed: lastRunId set, completed False.
    entity = entities.job_training_to_entity("2002", "run-2", False, None)
    restored = entities.job_training_from_entity(entity)
    assert restored["lastRunId"] == "run-2"
    assert restored["completed"] is False
    assert restored["updatedAt"] is None


# ---------------------------------------------------------------------------
# videos
# ---------------------------------------------------------------------------

def test_video_roundtrip_preserves_all_fields():
    from occiplab_api.storage import entities

    entity = entities.video_to_entity(
        "clip.mp4", size_bytes=12345, width=1920, height=1080,
        fps=30.0, frame_count=300, uploaded_at="2026-01-01T00:00:00+00:00",
        job_ids=["1001", "1002"],
    )
    assert entity["PartitionKey"] == "videos"
    assert entity["RowKey"] == "clip.mp4"

    restored = entities.video_from_entity(entity)
    assert restored["fileName"] == "clip.mp4"
    assert restored["sizeBytes"] == 12345
    assert restored["width"] == 1920
    assert restored["height"] == 1080
    assert restored["fps"] == 30.0
    assert restored["frameCount"] == 300
    assert restored["uploadedAt"] == "2026-01-01T00:00:00+00:00"
    assert restored["jobIds"] == ["1001", "1002"]


def test_video_roundtrip_defaults_job_ids_to_empty_list():
    from occiplab_api.storage import entities

    entity = entities.video_to_entity("v.mp4", None, None, None, None, None, None)
    restored = entities.video_from_entity(entity)
    assert restored["fileName"] == "v.mp4"
    assert restored["jobIds"] == []
    assert restored["sizeBytes"] is None


# ---------------------------------------------------------------------------
# appcounters
# ---------------------------------------------------------------------------

def test_counter_roundtrip_preserves_value():
    from occiplab_api.storage import entities

    entity = entities.counter_to_entity("job_id", 1042)
    assert entity["PartitionKey"] == "counters"
    assert entity["RowKey"] == "job_id"
    assert entities.counter_from_entity(entity) == 1042


def test_counter_roundtrip_missing_value_defaults_to_zero():
    from occiplab_api.storage import entities

    assert entities.counter_from_entity({"PartitionKey": "counters", "RowKey": "x"}) == 0


# ---------------------------------------------------------------------------
# jobobjects  (one row per object track)
# ---------------------------------------------------------------------------

def test_object_roundtrip_preserves_all_fields():
    from cvf_core.domain.models import BoundingBox, ObjectTrack, Reanchor
    from occiplab_api.storage import entities

    obj = ObjectTrack(
        object_id=7,
        class_id=2,
        class_name="enemy",
        start_frame=12,
        start_time=0.4,
        initial_bbox=BoundingBox(x1=10, y1=20, x2=50, y2=60),
        end_frame=99,
        reanchors=[
            Reanchor(frame=30, bbox=BoundingBox(x1=5, y1=5, x2=20, y2=25)),
            Reanchor(frame=40, bbox=BoundingBox(x1=15, y1=15, x2=30, y2=35)),
        ],
    )
    entity = entities.object_to_entity("1001", obj)
    assert entity["PartitionKey"] == "1001"
    assert entity["RowKey"] == "7"
    assert entity["classId"] == 2
    assert entity["className"] == "enemy"
    assert entity["startFrame"] == 12
    assert entity["startTime"] == 0.4
    # initialBbox is a SINGLE JSON string column.
    import json as _json

    assert isinstance(entity["initialBbox"], str)
    assert _json.loads(entity["initialBbox"]) == {"x1": 10, "y1": 20, "x2": 50, "y2": 60}
    assert entity["endFrame"] == 99

    restored = entities.object_from_entity(entity)
    assert restored.object_id == 7
    assert restored.class_id == 2
    assert restored.class_name == "enemy"
    assert restored.start_frame == 12
    assert restored.start_time == 0.4
    assert restored.initial_bbox.to_dict() == {"x1": 10, "y1": 20, "x2": 50, "y2": 60}
    assert restored.end_frame == 99
    assert [r.to_dict() for r in restored.reanchors] == [
        {"frame": 30, "bbox": {"x1": 5, "y1": 5, "x2": 20, "y2": 25}},
        {"frame": 40, "bbox": {"x1": 15, "y1": 15, "x2": 30, "y2": 35}},
    ]


def test_object_roundtrip_handles_optional_fields_absent():
    from cvf_core.domain.models import BoundingBox, ObjectTrack
    from occiplab_api.storage import entities

    obj = ObjectTrack(
        object_id=1,
        class_id=0,
        class_name="player",
        start_frame=0,
        initial_bbox=BoundingBox(x1=1, y1=1, x2=2, y2=2),
        start_time=None,
        end_frame=None,
        reanchors=[],
    )
    entity = entities.object_to_entity("2002", obj)
    restored = entities.object_from_entity(entity)
    assert restored.start_time is None
    assert restored.end_frame is None
    assert restored.reanchors == []


# ---------------------------------------------------------------------------
# jobclasses  (one row per class)
# ---------------------------------------------------------------------------

def test_class_roundtrip_preserves_all_fields():
    from occiplab_api.storage import entities

    class_def = {"id": "1", "name": "enemy", "color": "#00ff00"}
    entity = entities.class_to_entity("1001", class_def)
    assert entity["PartitionKey"] == "1001"
    assert entity["RowKey"] == "1"
    assert entity["name"] == "enemy"
    assert entity["color"] == "#00ff00"

    restored = entities.class_from_entity(entity)
    assert restored == class_def


def test_class_roundtrip_defaults_for_missing_fields():
    from occiplab_api.storage import entities

    entity = entities.class_to_entity("3003", {"id": "0", "name": "player"})
    restored = entities.class_from_entity(entity)
    assert restored["id"] == "0"
    assert restored["name"] == "player"
    assert restored["color"] == ""


# ---------------------------------------------------------------------------
# jobsteps  (one row per job)
# ---------------------------------------------------------------------------

def test_steps_roundtrip_preserves_all_fields():
    from occiplab_api.storage import entities

    steps = {
        "maxReached": 3,
        "completed": {"annotate": {"at": "2026-01-01T00:00:00+00:00"}},
        "status": {"annotate": "completed", "tracking": "pending"},
        "updatedAt": "2026-01-02T00:00:00+00:00",
    }
    entity = entities.steps_to_entity("1001", steps)
    assert entity["PartitionKey"] == "1001"
    assert entity["RowKey"] == "steps"
    assert entity["maxReached"] == 3

    restored = entities.steps_from_entity(entity)
    assert restored == steps


def test_steps_roundtrip_handles_none_and_missing_maps():
    from occiplab_api.storage import entities

    entity = entities.steps_to_entity("4004", None)
    restored = entities.steps_from_entity(entity)
    assert restored["maxReached"] == 0
    assert restored["completed"] == {}
    assert restored["status"] == {}


# ---------------------------------------------------------------------------
# trackingjobs  (slimmed: objects/classes/steps no longer on the row)
# ---------------------------------------------------------------------------

def test_job_entity_no_longer_carries_objects_classes_steps():
    from cvf_core.domain.models import BoundingBox, ObjectTrack, TrackingJob, TrackingJobStatus
    from occiplab_api.storage import entities

    job = TrackingJob(
        job_id="1001",
        video_file="v.mp4",
        output_dir="/opt/uploads/tracking/1001",
        objects=[
            ObjectTrack(
                object_id=1,
                class_id=0,
                class_name="player",
                start_frame=0,
                initial_bbox=BoundingBox(x1=1, y1=1, x2=2, y2=2),
            )
        ],
        status=TrackingJobStatus.COMPLETED,
        classes=[{"id": "0", "name": "player", "color": "#ff0000"}],
        steps={"maxReached": 1, "completed": {}, "status": {}, "updatedAt": "t"},
    )
    entity = entities.job_to_entity(job, objects_count=1)

    # The decomposed columns are gone from the row.
    assert "objectsJson" not in entity
    assert "classesJson" not in entity
    assert "stepsJson" not in entity
    # Drawn seed boxes are derivable from objects — no boxesJson column.
    assert "boxesJson" not in entity
    # The maintained count column stays.
    assert entity["objectsCount"] == 1

    restored = entities.job_from_entity(entity)
    assert restored.objects == []
    assert restored.classes == []
    assert restored.steps is None
    assert entities.job_objects_count_from_entity(entity) == 1


def test_job_from_entity_ignores_legacy_json_columns():
    """Pre-cutover rows still carry the dead JSON columns; they are ignored."""
    from cvf_core.domain.models import TrackingJob, TrackingJobStatus
    from occiplab_api.storage import entities

    job = TrackingJob(
        job_id="6006",
        video_file="v.mp4",
        output_dir="o",
        status=TrackingJobStatus.COMPLETED,
    )
    entity = entities.job_to_entity(job)
    # Simulate a legacy row that still has the old columns.
    entity["objectsJson"] = "[]"
    entity["classesJson"] = "[]"
    entity["stepsJson"] = ""
    entity["boxesJson"] = '[{"id": "b1", "frame_index": 0}]'

    restored = entities.job_from_entity(entity)  # must not raise
    assert restored.job_id == "6006"
    assert restored.objects == []
    assert restored.steps is None


# ---------------------------------------------------------------------------
# Property size limit
# ---------------------------------------------------------------------------

def test_encode_raises_when_property_exceeds_limit():
    from occiplab_api.storage import entities
    from occiplab_api.storage.entities import PropertyTooLargeError

    # A value that would encode to > 60 KB must raise a clear error.
    big = "x" * (70 * 1024)
    with pytest.raises(PropertyTooLargeError):
        entities._encode(big)


def test_encode_allows_values_under_limit():
    import json

    from occiplab_api.storage import entities

    value = {"key": "x" * 1000}
    encoded = entities._encode(value)
    assert json.loads(encoded) == value
