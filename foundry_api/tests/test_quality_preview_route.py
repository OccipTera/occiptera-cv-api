from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image


def _jpeg_bytes() -> bytes:
    output = BytesIO()
    Image.new("RGB", (4, 3), (40, 80, 120)).save(output, format="JPEG")
    return output.getvalue()


def _seed_job(container, job_id: str, user_id: int = 0) -> None:
    from foundry_api.models import TrackingJob, TrackingJobStatus
    from foundry_api.storage import entities

    job = TrackingJob(
        job_id=job_id,
        video_file="v.mp4",
        output_dir=f"blob://datasets/{job_id}/",
        objects=[],
        status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00",
        updated_at="2026-11-14T00:00:00+00:00",
        user_id=user_id,
    )
    container.job_repo.upsert(entities.job_to_entity(job))


def test_quality_preview_reads_frame_from_blob(fake_container):
    from foundry_api.blob import keys
    from foundry_api.main import app

    job_id = "preview-job"
    _seed_job(fake_container, job_id)
    payload = _jpeg_bytes()
    fake_container.blob_client.upload_bytes(
        payload,
        fake_container.settings.blob.dataset_container,
        keys.dataset_key(job_id, "previews/001006.jpg"),
        "image/jpeg",
    )

    with TestClient(app) as client:
        response = client.get(f"/quality-check/preview/{job_id}/001006")

    assert response.status_code == 200
    assert response.content == payload
    assert response.headers["content-type"] == "image/jpeg"
    assert response.headers["x-content-type-options"] == "nosniff"


def test_quality_preview_returns_404_for_missing_blob(fake_container):
    from foundry_api.main import app

    with TestClient(app) as client:
        response = client.get("/quality-check/preview/preview-job/001006")

    assert response.status_code == 404


def test_quality_preview_rejects_non_numeric_frame_id(fake_container):
    from foundry_api.main import app

    with TestClient(app) as client:
        response = client.get("/quality-check/preview/preview-job/frame-1006")

    assert response.status_code == 400
