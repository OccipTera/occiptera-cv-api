"""The RF-DETR family (#237): the catalogue and the contract serve it, a run starts with its own task and parameters, and its licence is stored."""

import asyncio
import json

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

RFDETR_MODELS = ["rfdetr-large", "rfdetr-medium", "rfdetr-nano", "rfdetr-small"]


def test_the_catalogue_serves_the_four_rfdetr_models(versions_env):  # noqa: F811
    client, _ = versions_env
    items = client.get("/api/v1/catalog/training-models").json()
    assert sorted(m["id"] for m in items if m.get("family") == "rfdetr.detect") == RFDETR_MODELS


def test_the_contract_serves_the_rfdetr_family_with_its_licence_and_artifact(versions_env):  # noqa: F811
    client, _ = versions_env
    family = next(f for f in client.get("/api/v1/catalog/training-contract").json()["families"] if f["id"] == "rfdetr.detect")
    assert family["maxRunMinutes"] == 720 and family["licence"]["code"] == "Apache-2.0" and family["licence"]["weights"] == "Apache-2.0"
    assert family["artifact"] == {"weightsFile": "best.pth", "format": "rfdetr-pth", "formatLabel": "PyTorch checkpoint (RF-DETR)"}


def test_an_rfdetr_run_queues_a_detect_request_with_no_masks_and_no_augmentation(env, tmp_path):  # noqa: F811
    client, container, runs = _seed(env, tmp_path)
    run_id = _start_run_and_wait_for_request(client, runs, model_id="rfdetr-small")
    payload = asyncio.run(runs.read_request(_wait_queued(runs, run_id)))

    assert payload["family"] == "rfdetr.detect" and payload["task"] == "detect" and payload["modelId"] == "rfdetr-small"
    assert "dataset_masks" not in payload
    assert "augmentation" not in payload["parameters"]
    settings = container.services["training"]._runs[run_id]["settings"]
    assert settings["task"] == "detect"  # the run record keeps the task; the family travels in the queued request, asserted above


def test_a_completed_rfdetr_run_stores_the_apache_licence(env, tmp_path):  # noqa: F811
    _shim, _calls, training_service, _root, _runs = env
    client, container, runs = _seed(env, tmp_path)
    run_id = _start_run_and_wait_for_request(client, runs, model_id="rfdetr-small")
    container_name = container.settings.blob.training_container
    container.blob_client.upload_bytes(b"PK\x03\x04weights", container_name, keys.training_key(run_id, "models/best.pt"))
    _worker_claim(runs, run_id)
    model_path = f"blob://{container_name}/{keys.training_key(run_id, 'models/best.pt')}"
    asyncio.run(runs.complete("job-1", run_id, "w1", {"modelPath": model_path}))
    assert _wait_status(training_service, run_id)["status"] == "COMPLETED"

    prefix = keys.training_key(run_id, "models/licence/")
    names = [b["name"] for b in container.blob_client.list_blobs(container_name, prefix)]
    assert names == [f"{prefix}Apache-2.0.txt", f"{prefix}licence.json"]
    record = json.loads(container.blob_client.download_bytes(container_name, f"{prefix}licence.json"))
    assert record["modelId"] == "rfdetr-small" and record["family"] == "rfdetr.detect"
    assert record["licence"]["code"] == "Apache-2.0" and record["licence"]["weights"] == "Apache-2.0"
