"""Links to a training run's sample prediction images.

GET /api/v1/training-runs/{run_id}/artifacts/predictions gives the run's owner
short-lived read links to the sample prediction images the run stored:
- the owner gets one link per stored image, the URL naming {run_id}/results/predictions/{index}.jpg
- another user's run, and a run id that no run has, are a 404
- an image over the size cap (MAX_PREDICTION_BYTES) is left out; one of exactly the cap is linked
- an unfinished run, a run without the document, a missing image and a document
  whose file is not named for its index all give {"items": []}
- no blob client, or a blob error, with links to make is a 503
- the answer carries Cache-Control: no-store

Deleting a job's runs (TrainingService.delete_runs_for_job) also removes their sample
prediction images and leaves another job's runs and images alone.
"""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from cvf_core.blob import keys
from cvf_core.blob.client import BlobStorageError
from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from cvf_core.domain.training_results import MAX_PREDICTION_BYTES, sample_predictions_document
from occiplab_api.auth.service import USER_ID_BASE
from occiplab_api.storage import entities

JOB = "job-preds"
RUN = "train-preds"


@pytest.fixture()
def service(fake_container):
    """A fresh TrainingService with an empty working set."""
    svc = fake_container.services["training"]
    svc._runs.clear()
    svc._loaded = False
    return svc


@pytest.fixture()
def client(fake_container):
    from occiplab_api.main import app

    with TestClient(app) as c:
        yield c


def _seed_job(container, job_id: str, user_id: int) -> None:
    job = TrackingJob(
        job_id=job_id, video_file="v.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00", user_id=user_id,
    )
    container.job_repo.upsert(entities.job_to_entity(job))


def _seed_run(service, run_id: str, **fields) -> None:
    """Seed a run into the service's working set and the fake table."""
    run = {"status": "COMPLETED", "percent": 100.0, "modelPath": None, "error": None}
    run.update(fields)
    service._runs[run_id] = run
    service._training_repo.upsert_run(entities.training_run_to_entity(run_id, run))


def _store_document(container, run_id: str, doc_type: str, document: dict) -> None:
    """Store a result document in the fake blob client."""
    raw = json.dumps(document).encode("utf-8")
    container.blob_client.upload_bytes(
        raw, container.settings.blob.training_container, keys.training_results_key(run_id, doc_type)
    )


def _store_image(container, run_id: str, index: int, payload: bytes = b"jpeg") -> None:
    container.blob_client.upload_bytes(
        payload, container.settings.blob.training_container, keys.training_prediction_key(run_id, index)
    )


def test_owner_gets_one_link_per_stored_image(client, service, fake_container):
    """The owner gets one link per stored image, in the document's order, each URL naming
    {run_id}/results/predictions/{index}.jpg in the training container."""
    _seed_job(fake_container, JOB, USER_ID_BASE)
    _seed_run(
        service, RUN,
        annotationJobId=JOB, modelId="yolov8n", settings={"family": "ultralytics.detect"},
        resultDocuments=["sample-predictions"],
    )
    _store_document(fake_container, RUN, "sample-predictions", sample_predictions_document([1, 2, 3]))
    for index in (1, 2, 3):
        _store_image(fake_container, RUN, index)

    res = client.get(f"/api/v1/training-runs/{RUN}/artifacts/predictions")
    assert res.status_code == 200, res.text
    items = res.json()["items"]
    assert [item["index"] for item in items] == [1, 2, 3]
    for item in items:
        assert item["url"].endswith(f"{RUN}/results/predictions/{item['index']}.jpg")
        assert item["url"].startswith(f"fake://blob/{fake_container.settings.blob.training_container}/")


def test_another_users_run_is_404(client, service, fake_container):
    """A run of another user's job is a 404, never a 403."""
    _seed_job(fake_container, JOB, USER_ID_BASE + 3)
    _seed_run(
        service, RUN,
        annotationJobId=JOB, modelId="yolov8n", settings={"family": "ultralytics.detect"},
        resultDocuments=["sample-predictions"],
    )
    _store_document(fake_container, RUN, "sample-predictions", sample_predictions_document([1]))
    _store_image(fake_container, RUN, 1)

    res = client.get(f"/api/v1/training-runs/{RUN}/artifacts/predictions")
    assert res.status_code == 404


def test_an_unfinished_run_gives_no_items(client, service, fake_container):
    """A run that is still TRAINING gives {"items": []} even with the document stored."""
    _seed_job(fake_container, JOB, USER_ID_BASE)
    _seed_run(
        service, RUN,
        status="TRAINING", annotationJobId=JOB, modelId="yolov8n",
        settings={"family": "ultralytics.detect"}, resultDocuments=["sample-predictions"],
    )
    _store_document(fake_container, RUN, "sample-predictions", sample_predictions_document([1, 2]))
    for index in (1, 2):
        _store_image(fake_container, RUN, index)

    res = client.get(f"/api/v1/training-runs/{RUN}/artifacts/predictions")
    assert res.status_code == 200, res.text
    assert res.json() == {"items": []}


def test_a_completed_run_without_the_document_gives_no_items(client, service, fake_container):
    """A COMPLETED run that does not list the document gives {"items": []}."""
    _seed_job(fake_container, JOB, USER_ID_BASE)
    _seed_run(
        service, RUN,
        annotationJobId=JOB, modelId="yolov8n", settings={"family": "ultralytics.detect"},
    )

    res = client.get(f"/api/v1/training-runs/{RUN}/artifacts/predictions")
    assert res.status_code == 200, res.text
    assert res.json() == {"items": []}


def test_one_missing_image_of_three_is_left_out(client, service, fake_container):
    """An image that is not there (get_size returns None) is left out; the others are linked."""
    _seed_job(fake_container, JOB, USER_ID_BASE)
    _seed_run(
        service, RUN,
        annotationJobId=JOB, modelId="yolov8n", settings={"family": "ultralytics.detect"},
        resultDocuments=["sample-predictions"],
    )
    _store_document(fake_container, RUN, "sample-predictions", sample_predictions_document([1, 2, 3]))
    _store_image(fake_container, RUN, 1)
    _store_image(fake_container, RUN, 3)  # index 2 is missing

    res = client.get(f"/api/v1/training-runs/{RUN}/artifacts/predictions")
    assert res.status_code == 200, res.text
    assert [item["index"] for item in res.json()["items"]] == [1, 3]


def test_a_document_whose_file_is_not_named_for_its_index_gives_no_items(client, service, fake_container):
    """The document's ``file`` is untrusted: a document whose items are not named {index}.jpg does
    not parse, and the answer is {"items": []} even though the images are there."""
    _seed_job(fake_container, JOB, USER_ID_BASE)
    _seed_run(
        service, RUN,
        annotationJobId=JOB, modelId="yolov8n", settings={"family": "ultralytics.detect"},
        resultDocuments=["sample-predictions"],
    )
    document = sample_predictions_document([1])
    document["items"][0]["file"] = "wrong.jpg"
    _store_document(fake_container, RUN, "sample-predictions", document)
    _store_image(fake_container, RUN, 1)

    res = client.get(f"/api/v1/training-runs/{RUN}/artifacts/predictions")
    assert res.status_code == 200, res.text
    assert res.json() == {"items": []}


def test_the_answer_carries_cache_control_no_store(client, service, fake_container):
    """The links are short-lived: the answer is never cached."""
    _seed_job(fake_container, JOB, USER_ID_BASE)
    _seed_run(
        service, RUN,
        annotationJobId=JOB, modelId="yolov8n", settings={"family": "ultralytics.detect"},
        resultDocuments=["sample-predictions"],
    )
    _store_document(fake_container, RUN, "sample-predictions", sample_predictions_document([1]))
    _store_image(fake_container, RUN, 1)

    res = client.get(f"/api/v1/training-runs/{RUN}/artifacts/predictions")
    assert res.status_code == 200, res.text
    assert res.headers["cache-control"] == "no-store"


def test_an_image_over_the_size_cap_is_left_out(client, service, fake_container):
    """An image larger than MAX_PREDICTION_BYTES is left out; one of exactly the cap is linked."""
    _seed_job(fake_container, JOB, USER_ID_BASE)
    _seed_run(
        service, RUN,
        annotationJobId=JOB, modelId="yolov8n", settings={"family": "ultralytics.detect"},
        resultDocuments=["sample-predictions"],
    )
    _store_document(fake_container, RUN, "sample-predictions", sample_predictions_document([1, 2]))
    _store_image(fake_container, RUN, 1, b"x" * (MAX_PREDICTION_BYTES + 1))
    _store_image(fake_container, RUN, 2, b"x" * MAX_PREDICTION_BYTES)

    res = client.get(f"/api/v1/training-runs/{RUN}/artifacts/predictions")
    assert res.status_code == 200, res.text
    assert [item["index"] for item in res.json()["items"]] == [2]


def test_no_blob_client_with_links_to_make_is_503(client, service, fake_container, monkeypatch):
    """With links to make but no blob client, the route answers 503, not an empty list.

    The service reads the document through the container's blob client too, so the pairs are
    patched in to keep the document readable while the route sees no client.
    """
    _seed_job(fake_container, JOB, USER_ID_BASE)
    _seed_run(
        service, RUN,
        annotationJobId=JOB, modelId="yolov8n", settings={"family": "ultralytics.detect"},
        resultDocuments=["sample-predictions"],
    )
    _store_document(fake_container, RUN, "sample-predictions", sample_predictions_document([1]))
    _store_image(fake_container, RUN, 1)

    async def _pairs(run_id: str) -> list[tuple[int, str]]:
        return [(1, keys.training_prediction_key(RUN, 1))]

    monkeypatch.setattr(service, "get_prediction_image_keys", _pairs)
    monkeypatch.setattr(fake_container, "blob_client", None)

    res = client.get(f"/api/v1/training-runs/{RUN}/artifacts/predictions")
    assert res.status_code == 503, res.text
    assert res.json()["detail"] == "Blob storage is unavailable"


def test_a_blob_error_while_reading_the_images_is_503(client, service, fake_container, monkeypatch):
    """A blob storage error on get_size is a 503 with the same detail, not a 500.

    get_size raises only for the prediction image, so reading the document still works.
    """
    _seed_job(fake_container, JOB, USER_ID_BASE)
    _seed_run(
        service, RUN,
        annotationJobId=JOB, modelId="yolov8n", settings={"family": "ultralytics.detect"},
        resultDocuments=["sample-predictions"],
    )
    _store_document(fake_container, RUN, "sample-predictions", sample_predictions_document([1]))
    _store_image(fake_container, RUN, 1)

    prediction_key = keys.training_prediction_key(RUN, 1)
    real_get_size = fake_container.blob_client.get_size

    def _fail_on_prediction(container: str, key: str) -> int | None:
        if key == prediction_key:
            raise BlobStorageError("blob storage is down")
        return real_get_size(container, key)

    monkeypatch.setattr(fake_container.blob_client, "get_size", _fail_on_prediction)

    res = client.get(f"/api/v1/training-runs/{RUN}/artifacts/predictions")
    assert res.status_code == 503, res.text
    assert res.json()["detail"] == "Blob storage is unavailable"


def test_an_unknown_run_is_404(client):
    """A run id that no run has is a 404, the same as another user's run."""
    res = client.get("/api/v1/training-runs/no-such-run/artifacts/predictions")
    assert res.status_code == 404


def _seed_run_with_images(service, container, run_id: str, job_id: str) -> None:
    _seed_run(
        service, run_id,
        annotationJobId=job_id, modelId="yolov8n", settings={"family": "ultralytics.detect"},
        resultDocuments=["sample-predictions"],
    )
    _store_document(container, run_id, "sample-predictions", sample_predictions_document([1, 2, 3]))
    for index in (1, 2, 3):
        _store_image(container, run_id, index)


def test_deleting_a_jobs_runs_removes_their_prediction_images(service, fake_container):
    """delete_runs_for_job removes the run's document and every image under
    {run_id}/results/predictions/; another job's run keeps all its keys."""
    other_job, other_run = "job-other", "train-other"
    _seed_run_with_images(service, fake_container, RUN, JOB)
    _seed_run_with_images(service, fake_container, other_run, other_job)
    container_name = fake_container.settings.blob.training_container
    blob = fake_container.blob_client

    def names(prefix: str) -> list[str]:
        return [b["name"] for b in blob.list_blobs(container_name, prefix)]

    deleted_images = [keys.training_prediction_key(RUN, i) for i in (1, 2, 3)]
    assert set(deleted_images) <= set(names(f"{RUN}/"))
    kept_before = names(f"{other_run}/")
    assert len(kept_before) == 4

    orphaned = asyncio.run(service.delete_runs_for_job(JOB))

    assert orphaned == []
    assert names(f"{RUN}/") == []
    for key in deleted_images:
        assert key not in names("")
    assert names(f"{other_run}/") == kept_before
    assert RUN not in service._runs
    assert other_run in service._runs
    assert service._training_repo.get_run(RUN) is None
    assert service._training_repo.get_run(other_run) is not None
