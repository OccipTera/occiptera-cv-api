"""The RF-DETR Seg family (#238): the catalogue and the contract serve it, a run starts with the masks grant and no image size, and its licence is stored."""

import asyncio
import json

import pytest

from cvf_core.blob import keys
from occiplab_api.tests.test_training_routes import (  # noqa: F401  (env is a fixture)
    _seed,
    _start_run_and_wait_for_request,
    _wait_queued,
    _wait_status,
    _worker_claim,
    env,
)
from occiplab_api.tests.test_versions_api import env as versions_env  # noqa: F401  (a fixture)

SEG_MODELS = ["rfdetr-seg-nano", "rfdetr-seg-small", "rfdetr-seg-medium", "rfdetr-seg-large", "rfdetr-seg-xlarge", "rfdetr-seg-2xlarge"]


def test_the_catalogue_serves_the_six_segmentation_models_in_order(versions_env):  # noqa: F811
    client, _ = versions_env
    items = client.get("/api/v1/catalog/training-models").json()
    assert [m["id"] for m in items if m.get("family") == "rfdetr.segment"] == SEG_MODELS


def test_the_contract_serves_the_segment_family(versions_env):  # noqa: F811
    client, _ = versions_env
    family = next(f for f in client.get("/api/v1/catalog/training-contract").json()["families"] if f["id"] == "rfdetr.segment")
    assert family["task"] == "segment"
    assert family["licence"]["code"] == "Apache-2.0" and family["licence"]["weights"] == "Apache-2.0"


def test_a_segment_run_queues_the_masks_grant_and_no_image_size(env, tmp_path):  # noqa: F811
    client, container, runs = _seed(env, tmp_path)
    run_id = _start_run_and_wait_for_request(client, runs, model_id="rfdetr-seg-small")
    payload = asyncio.run(runs.read_request(_wait_queued(runs, run_id)))

    assert payload["family"] == "rfdetr.segment" and payload["task"] == "segment" and payload["modelId"] == "rfdetr-seg-small"
    assert payload["dataset_masks"] == "masks/"
    assert "imageSize" not in payload["parameters"]
    settings = container.services["training"]._runs[run_id]["settings"]
    assert settings["task"] == "segment" and "imageSize" not in settings["parameters"]


def test_an_image_size_for_a_segment_model_is_refused(env, tmp_path):  # noqa: F811
    client, _container, _runs = _seed(env, tmp_path)
    res = client.post("/training/start", json={"jobId": "job-1", "modelId": "rfdetr-seg-small", "imageSize": 960})
    assert res.status_code == 422, res.text


@pytest.mark.parametrize("model_id", ["rfdetr-seg-small", "rfdetr-seg-2xlarge"])
def test_starting_a_segment_run_on_another_users_job_is_a_404(env, model_id):  # noqa: F811
    from cvf_core.domain.models import TrackingJob, TrackingJobStatus
    from occiplab_api.auth.service import USER_ID_BASE
    from occiplab_api.storage import entities

    client, *_ = env
    other = TrackingJob(
        job_id="job-other", video_file="x.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00", user_id=USER_ID_BASE + 9,
    )
    client.app.state.container.job_repo.upsert(entities.job_to_entity(other))
    res = client.post("/training/start", json={"jobId": "job-other", "modelId": model_id})
    assert res.status_code == 404, res.text


def test_a_completed_segment_run_stores_the_apache_licence(env, tmp_path):  # noqa: F811
    _shim, _calls, training_service, _root, _runs = env
    client, container, runs = _seed(env, tmp_path)
    run_id = _start_run_and_wait_for_request(client, runs, model_id="rfdetr-seg-large")
    container_name = container.settings.blob.training_container
    container.blob_client.upload_bytes(b"PK\x03\x04weights", container_name, keys.training_key(run_id, "models/best.pt"))
    _worker_claim(runs, run_id)
    model_path = f"blob://{container_name}/{keys.training_key(run_id, 'models/best.pt')}"
    asyncio.run(runs.complete("job-1", run_id, "w1", {"modelPath": model_path}))
    assert _wait_status(training_service, run_id)["status"] == "COMPLETED"

    prefix = keys.training_key(run_id, "models/licence/")
    names = [b["name"] for b in container.blob_client.list_blobs(container_name, prefix)]
    assert names == [f"{prefix}Apache-2.0.txt", f"{prefix}licence.json"]
    text = container.blob_client.download_bytes(container_name, f"{prefix}Apache-2.0.txt").decode()
    assert "Apache License" in text
    record = json.loads(container.blob_client.download_bytes(container_name, f"{prefix}licence.json"))
    assert record["modelId"] == "rfdetr-seg-large" and record["family"] == "rfdetr.segment"
    assert record["licence"]["code"] == "Apache-2.0" and record["licence"]["weights"] == "Apache-2.0"
    assert record["licence"]["source"]


def test_the_package_input_size_comes_from_the_catalogue_when_the_run_has_none():
    from cvf_core.domain.catalog import load_catalog
    from occiplab_api.services.model_package import _image_size

    model = load_catalog().training_model("rfdetr-seg-2xlarge")
    assert model is not None and model.input_size
    settings = {"parameters": {}}
    assert _image_size(settings, model) == model.input_size
    assert _image_size({"parameters": {"imageSize": 512}}, model) == 512  # the run's own size still wins
    assert _image_size(settings) == 640  # no catalogue model: the old default
