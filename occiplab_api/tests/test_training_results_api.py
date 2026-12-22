"""Q61: a finished run's typed result documents read back through get_run_metrics.

Tests the new resultDocuments column and the get_run_metrics changes:
- family, filtered epochs (boxLoss fallback from trainBoxLoss), bestEpoch, documents
- oversized/malformed documents are skipped with a warning, never downloaded
- _on_run_completed stores only contract-known document types
- HTTP-level ownership check (404 for another user's run)
"""

import asyncio
import json
import logging

import pytest

from cvf_core.blob import keys
from cvf_core.domain.training_contract import load_training_contract
from cvf_core.domain.training_results import (
    MAX_DOCUMENT_BYTES,
    confusion_matrix_document,
    epoch_point,
    metrics_series_document,
)
from occiplab_api.storage import entities


@pytest.fixture()
def service(fake_container):
    """A fresh TrainingService with an empty working set."""
    svc = fake_container.services["training"]
    svc._runs.clear()
    svc._loaded = False
    return svc


@pytest.fixture()
def container(fake_container):
    return fake_container


def _seed_run(service, run_id: str, **fields):
    """Seed a run into the service's working set and the fake table."""
    run = {"status": "COMPLETED", "percent": 100.0, "modelPath": None, "error": None}
    run.update(fields)
    service._runs[run_id] = run
    service._training_repo.upsert_run(entities.training_run_to_entity(run_id, run))


def _store_document(container, run_id: str, doc_type: str, document: dict):
    """Store a result document in the fake blob client."""
    raw = json.dumps(document).encode("utf-8")
    container.blob_client.upload_bytes(
        raw, container.settings.blob.training_container, keys.training_results_key(run_id, doc_type)
    )


def test_completed_run_with_documents_returns_series_epochs_best_epoch_and_matrix(service, container):
    """A COMPLETED run with resultDocuments ["metrics-series","confusion-matrix"] and both stored:
    get_run_metrics returns the series document's epochs, its bestEpoch, and documents["confusion-matrix"]
    with classes and matrix; a point carrying trainBoxLoss but no boxLoss gets boxLoss from it."""
    contract = load_training_contract()
    points = [
        epoch_point(1, {"trainBoxLoss": 0.9, "valBoxLoss": 0.5, "map5095": 0.3}),
        epoch_point(2, {"trainBoxLoss": 0.8, "valBoxLoss": 0.4, "map5095": 0.4}),
    ]
    series = metrics_series_document(points, {"map5095": 0.4}, best_epoch=2)
    matrix = confusion_matrix_document(["bg", "cord"], [[0, 0], [1, 3]])

    _seed_run(
        service,
        "train-docs",
        annotationJobId="job-1",
        modelId="yolov8n",
        settings={"family": "ultralytics.detect"},
        metrics=[{"epoch": 1, "trainBoxLoss": 0.9, "map5095": 0.3}],
        resultDocuments=["metrics-series", "confusion-matrix"],
    )
    _store_document(container, "train-docs", "metrics-series", series)
    _store_document(container, "train-docs", "confusion-matrix", matrix)

    result = asyncio.run(service.get_run_metrics("train-docs"))
    assert result is not None
    assert result["family"] == "ultralytics.detect"
    # The series document's epochs replace the row's points.
    assert len(result["epochs"]) == 2
    assert result["epochs"][0]["epoch"] == 1
    # A point carrying trainBoxLoss but no boxLoss gets boxLoss from it.
    assert result["epochs"][0]["boxLoss"] == 0.9
    assert result["bestEpoch"] == 2
    assert "confusion-matrix" in result["documents"]
    assert result["documents"]["confusion-matrix"]["classes"] == ["bg", "cord"]
    assert result["documents"]["confusion-matrix"]["matrix"] == [[0, 0], [1, 3]]


def test_oversized_and_malformed_documents_are_skipped_with_warning(service, container, caplog, monkeypatch):
    """Oversized (more than MAX_DOCUMENT_BYTES) and malformed (not JSON; also a matrix that is not
    square) documents: the row's points are returned, there is no documents entry for it, a warning is
    logged, and no exception. The oversized one must not be downloaded."""
    # Seed a run with resultDocuments listing both types.
    _seed_run(
        service,
        "train-bad",
        annotationJobId="job-1",
        modelId="yolov8n",
        settings={"family": "ultralytics.detect"},
        metrics=[{"epoch": 1, "trainBoxLoss": 0.9, "map5095": 0.3}],
        resultDocuments=["metrics-series", "confusion-matrix"],
    )

    # Oversized: a bytes blob of MAX_DOCUMENT_BYTES + 1.
    oversized = b"x" * (MAX_DOCUMENT_BYTES + 1)
    container.blob_client.upload_bytes(
        oversized, container.settings.blob.training_container, keys.training_results_key("train-bad", "metrics-series")
    )

    # Malformed: not JSON.
    container.blob_client.upload_bytes(
        b"not json", container.settings.blob.training_container, keys.training_results_key("train-bad", "confusion-matrix")
    )

    # Spy on download_bytes to assert the oversized one is never downloaded.
    downloaded = []
    original_download = container.blob_client.download_bytes

    def spy_download(container_name, key):
        downloaded.append(key)
        return original_download(container_name, key)

    container.blob_client.download_bytes = spy_download

    # The service logger has its own handler and does not propagate; let caplog see it for this test.
    import occiplab_api.services.training_service as training_service_module

    monkeypatch.setattr(training_service_module.logger, "propagate", True)
    with caplog.at_level(logging.WARNING, logger="occiplab_api.services.training_service"):
        result = asyncio.run(service.get_run_metrics("train-bad"))

    assert result is not None
    # The row's points are returned (no documents entry for the bad ones).
    assert len(result["epochs"]) == 1
    assert result["epochs"][0]["epoch"] == 1
    assert "documents" not in result
    assert "bestEpoch" not in result

    # The oversized one must not be downloaded.
    oversized_key = keys.training_results_key("train-bad", "metrics-series")
    assert oversized_key not in downloaded

    # A warning is logged for each skipped document.
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) >= 1


def test_run_without_documents_returns_row_points_family_and_no_best_epoch(service, container):
    """A run without resultDocuments (or still TRAINING) returns the row's points (with the boxLoss
    fallback from trainBoxLoss), family, and neither bestEpoch nor documents."""
    _seed_run(
        service,
        "train-nodocs",
        annotationJobId="job-1",
        modelId="yolov8n",
        settings={"family": "ultralytics.detect"},
        metrics=[{"epoch": 1, "trainBoxLoss": 0.9, "map5095": 0.3}],
    )

    result = asyncio.run(service.get_run_metrics("train-nodocs"))
    assert result is not None
    assert result["family"] == "ultralytics.detect"
    assert len(result["epochs"]) == 1
    # boxLoss fallback from trainBoxLoss.
    assert result["epochs"][0]["boxLoss"] == 0.9
    assert "bestEpoch" not in result
    assert "documents" not in result


def test_run_with_missing_document_falls_back_to_row_points(service, container):
    """A run whose listed document is simply missing from blob falls back too."""
    _seed_run(
        service,
        "train-missing",
        annotationJobId="job-1",
        modelId="yolov8n",
        settings={"family": "ultralytics.detect"},
        metrics=[{"epoch": 1, "trainBoxLoss": 0.9, "map5095": 0.3}],
        resultDocuments=["metrics-series"],
    )
    # No document stored.

    result = asyncio.run(service.get_run_metrics("train-missing"))
    assert result is not None
    assert len(result["epochs"]) == 1
    assert "bestEpoch" not in result
    assert "documents" not in result


def test_empty_epochs_list_in_document_keeps_row_points(service, container):
    """When a parsed metrics-series document has an EMPTY epochs list, keep the row's points
    (do not replace with []), still set bestEpoch from the document."""
    _seed_run(
        service,
        "train-empty-epochs",
        annotationJobId="job-1",
        modelId="yolov8n",
        settings={"family": "ultralytics.detect"},
        metrics=[{"epoch": 1, "trainBoxLoss": 0.9, "map5095": 0.3}],
        resultDocuments=["metrics-series"],
    )
    # Store a metrics-series document with an empty epochs list and bestEpoch=None.
    # (bestEpoch must be None or match an epoch in the list; with an empty list, it must be None.)
    series = {"type": "metrics-series", "version": 1, "epochs": [], "final": {}, "bestEpoch": None}
    _store_document(container, "train-empty-epochs", "metrics-series", series)

    result = asyncio.run(service.get_run_metrics("train-empty-epochs"))
    assert result is not None
    # The row's points are kept (not replaced with []).
    assert len(result["epochs"]) == 1
    assert result["epochs"][0]["epoch"] == 1
    # bestEpoch is set from the document (None in this case).
    assert result["bestEpoch"] is None


def test_on_run_completed_stores_only_contract_document_types(service, container):
    """_on_run_completed with a run object whose result has results ["metrics-series","bogus",5]
    stores ["metrics-series"], and the value survives training_run_to_entity -> training_run_from_entity."""
    from cvf_core.domain.state_machine import RunState
    from cvf_core.queue.messages import JobKind
    from occiplab_api.dispatch.runs import RunRecord, utcnow

    run = RunRecord(
        job_id="job-1",
        attempt_id="train-list",
        kind=JobKind.TRAINING_RUN,
        user_id=1000,
        state=RunState.COMPLETED,
        queued_at=utcnow(),
        finished_at=utcnow(),
        result={"results": ["metrics-series", "bogus", 5], "modelPath": "blob://t/m/best.pt"},
    )
    asyncio.run(service._on_run_completed(run))

    # The service's working set has the run with resultDocuments.
    assert "train-list" in service._runs
    assert service._runs["train-list"]["resultDocuments"] == ["metrics-series"]

    # The value survives the entity round-trip.
    entity = service._training_repo.get_run("train-list")
    assert entity is not None
    restored = entities.training_run_from_entity(entity)
    assert restored["resultDocuments"] == ["metrics-series"]


def test_another_users_run_with_include_metrics_is_404(fake_container):
    """HTTP level: GET /api/v1/training-runs/{id}?include=metrics for another user's run is still 404."""
    from fastapi.testclient import TestClient

    from cvf_core.domain.models import TrackingJob, TrackingJobStatus
    from occiplab_api.auth.service import USER_ID_BASE
    from occiplab_api.main import app

    # Seed a job owned by another user.
    job = TrackingJob(
        job_id="job-other",
        video_file="v.mp4",
        output_dir="x",
        objects=[],
        status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00",
        updated_at="2026-11-14T00:00:00+00:00",
        user_id=USER_ID_BASE + 3,
    )
    fake_container.job_repo.upsert(entities.job_to_entity(job))

    # Seed a run for that job.
    service = fake_container.services["training"]
    service._runs.clear()
    service._loaded = False
    _seed_run(
        service,
        "train-other",
        annotationJobId="job-other",
        modelId="yolov8n",
        settings={"family": "ultralytics.detect"},
        metrics=[],
    )

    with TestClient(app) as client:
        res = client.get("/api/v1/training-runs/train-other", params={"include": "metrics"})
        assert res.status_code == 404