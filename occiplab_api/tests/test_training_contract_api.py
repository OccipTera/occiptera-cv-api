"""The training contract route and the preset/parameters fields on both start routes.

Covers ``GET /api/v1/catalog/training-contract``, the ``family`` field on the training-models
listing, the contract-checked start bodies on both start routes (the job-addressed one and the
dataset-addressed one), the queued request document and stored settings for a preset and for the
legacy fields, and the ``preset`` training default in the user preferences.
"""

from __future__ import annotations

import asyncio

import pytest

from cvf_core.domain.catalog import load_catalog
from cvf_core.domain.licences import effective_licence, effective_tier
from cvf_core.domain.training_contract import load_training_contract
from occiplab_api.tests.test_published_api import _ready
from occiplab_api.tests.test_training_routes import _seed, _wait_queued, env  # noqa: F401  (env is a fixture)
from occiplab_api.tests.test_versions_api import env as versions_env  # noqa: F401  (env is a fixture)

MODEL = "yolov8n"


# ---------------------------------------------------------------------------------------------
# a. The contract route and the family on the model listing
# ---------------------------------------------------------------------------------------------

def test_the_contract_route_serves_the_whole_contract(versions_env):
    client, _ = versions_env
    res = client.get("/api/v1/catalog/training-contract")
    assert res.status_code == 200, res.text
    body = res.json()
    for key in ("tasks", "families", "parameters", "presets", "metrics", "charts", "tiles", "documents"):
        assert key in body, key
    segment = next(f for f in body["families"] if f["id"] == "ultralytics.segment")
    assert segment["task"] == "segment"
    assert segment["layout"] == "yolo-polygons"


def test_the_training_models_listing_carries_the_display_names(versions_env):
    client, _ = versions_env
    items = {item["id"]: item for item in client.get("/api/v1/catalog/training-models").json()}
    assert items["timm-convnext-tiny"]["name"] == "ConvNeXt-Tiny (timm)"
    for model in load_catalog().training_models:
        assert items[model.id]["name"] == model.name


def test_the_training_models_listing_carries_the_hint_only_when_the_model_has_one(versions_env):
    client, _ = versions_env
    items = {item["id"]: item for item in client.get("/api/v1/catalog/training-models").json()}
    for model in load_catalog().training_models:
        if model.hint:
            assert items[model.id]["hint"] == model.hint
        else:
            assert "hint" not in items[model.id]
    assert any("hint" in item for item in items.values())


def test_the_training_models_listing_carries_the_family(versions_env):
    client, _ = versions_env
    items = client.get("/api/v1/catalog/training-models").json()
    assert items, "the catalog lists no training models"
    for item in items:
        assert item["family"] == load_catalog().training_model(item["id"]).family
    seg_ids = {item["id"] for item in items if item["family"] == "ultralytics.segment"}
    assert seg_ids == {"yolo26n-seg", "yolo26s-seg", "yolo26m-seg"}
    obb = [item for item in items if item["family"] == "ultralytics.obb"]
    assert {item["id"] for item in obb} == {"yolo26n-obb", "yolo26s-obb", "yolo26m-obb"}
    assert all(item["tier"] == "free" and item["licence"]["code"] == "AGPL-3.0-only" for item in obb)

    # The six classification models: three Ultralytics, three timm. Each carries a licence whose
    # served shape is the catalogue's effective licence (tier read from it, warning only when present).
    cls_ids = {item["id"] for item in items if item["family"] == "ultralytics.classify"}
    assert cls_ids == {"yolo26n-cls", "yolo26s-cls", "yolo26m-cls"}
    timm_ids = {item["id"] for item in items if item["family"] == "timm.classify"}
    assert timm_ids == {"timm-efficientnet-b0", "timm-convnext-tiny", "timm-vit-small"}
    by_id = {item["id"]: item for item in items}
    for model_id in cls_ids | timm_ids:
        item = by_id[model_id]
        assert item["tier"] == effective_tier(model_id)
        assert item["licence"] is not None, f"{model_id} has no licence"
        eff = effective_licence(model_id)
        assert eff is not None, f"{model_id} has no effective licence"
        assert item["licence"]["source"] == eff.source
        assert item["licence"]["code"] == eff.code
        if eff.warning is not None:
            assert item["licence"]["warning"] == eff.warning
        else:
            assert "warning" not in item["licence"]
    # Each timm model's licence source is a huggingface.co/timm URL.
    for model_id in timm_ids:
        assert by_id[model_id]["licence"]["source"].startswith("https://huggingface.co/timm/")


# ---------------------------------------------------------------------------------------------
# b. The contract refuses an out-of-range value on both start routes
# ---------------------------------------------------------------------------------------------

# Each of these is out of range per training_contract.yaml (epochs 1..1000, batchSize 1..256,
# imageSize 32..2048 step 32, learningRate 0.0001..0.1, patience 0..300, augmentation a choice,
# an unknown id is unknown, a preset is one of the three, and a parameter given twice differently).
# Each pair is (body, expected_id_in_detail).
BAD_BODIES = [
    pytest.param({"epochs": 0}, "epochs", id="epochs-0"),
    pytest.param({"epochs": 1001}, "epochs", id="epochs-1001"),
    pytest.param({"batchSize": 257}, "batchSize", id="batchSize-257"),
    pytest.param({"imageSize": 2049}, "imageSize", id="imageSize-2049"),
    pytest.param({"imageSize": 650}, "imageSize", id="imageSize-650-off-step"),
    pytest.param({"parameters": {"learningRate": 0.2}}, "learningRate", id="learningRate-0.2"),
    pytest.param({"parameters": {"patience": 301}}, "patience", id="patience-301"),
    pytest.param({"parameters": {"augmentation": "extreme"}}, "augmentation", id="augmentation-extreme"),
    pytest.param({"parameters": {"nope": 1}}, "nope", id="unknown-parameter"),
    pytest.param({"preset": "turbo"}, "preset", id="preset-turbo"),
    pytest.param({"epochs": 20, "parameters": {"epochs": 30}}, "epochs", id="epochs-given-twice"),
]


@pytest.mark.parametrize("extra,expected_id", BAD_BODIES)
def test_the_job_start_route_refuses_an_out_of_range_value(env, tmp_path, extra, expected_id):
    client, _container, _runs = _seed(env, tmp_path)
    res = client.post("/training/start", json={"jobId": "job-1", "modelId": MODEL, **extra})
    assert res.status_code == 422, res.text
    detail = str(res.json()["detail"])
    assert expected_id in detail, f"expected '{expected_id}' in detail: {detail}"


@pytest.mark.parametrize("extra,expected_id", BAD_BODIES)
def test_the_dataset_start_route_refuses_an_out_of_range_value(versions_env, extra, expected_id):
    client, _ = versions_env
    version = _ready(client)
    res = client.post(
        f"/api/v1/datasets/{version['datasetId']}/versions/{version['versionId']}/training-runs",
        json={"modelId": MODEL, **extra},
    )
    assert res.status_code == 422, res.text
    detail = str(res.json()["detail"])
    assert expected_id in detail, f"expected '{expected_id}' in detail: {detail}"


# ---------------------------------------------------------------------------------------------
# c. A preset fills the parameters; an override marks the preset changed
# ---------------------------------------------------------------------------------------------

def test_a_preset_queues_the_preset_values(env, tmp_path):
    client, container, runs = _seed(env, tmp_path)
    res = client.post("/training/start", json={"jobId": "job-1", "modelId": MODEL, "preset": "fast"})
    assert res.status_code == 202, res.text
    run_id = res.json()["runId"]
    request = asyncio.run(runs.read_request(_wait_queued(runs, run_id)))

    assert request["family"] == load_catalog().training_model(MODEL).family
    fast = load_training_contract().preset("fast")
    assert request["parameters"] == dict(fast.values)
    # The legacy keys are the copies of the resolved parameters.
    assert request["epochs"] == fast.values["epochs"]
    assert request["batchSize"] == fast.values["batchSize"]
    assert request["imgsz"] == fast.values["imageSize"]

    settings = container.services["training"]._runs[run_id]["settings"]
    assert settings["preset"] == "fast"
    assert settings["presetChanged"] is False


def test_an_override_of_a_preset_marks_it_changed(env, tmp_path):
    client, container, runs = _seed(env, tmp_path)
    res = client.post(
        "/training/start", json={"jobId": "job-1", "modelId": MODEL, "preset": "fast", "parameters": {"epochs": 25}}
    )
    assert res.status_code == 202, res.text
    run_id = res.json()["runId"]
    request = asyncio.run(runs.read_request(_wait_queued(runs, run_id)))

    assert request["parameters"]["epochs"] == 25
    assert request["epochs"] == 25
    settings = container.services["training"]._runs[run_id]["settings"]
    assert settings["preset"] == "fast"
    assert settings["presetChanged"] is True


# ---------------------------------------------------------------------------------------------
# d. The legacy fields alone queue today's keys and the contract defaults, with no preset
# ---------------------------------------------------------------------------------------------

def test_the_legacy_fields_queue_the_defaults_and_no_preset(env, tmp_path):
    client, container, runs = _seed(env, tmp_path)
    res = client.post("/training/start", json={"jobId": "job-1", "modelId": MODEL, "epochs": 7})
    assert res.status_code == 202, res.text
    run_id = res.json()["runId"]
    request = asyncio.run(runs.read_request(_wait_queued(runs, run_id)))

    contract = load_training_contract()
    # Only the non-advanced parameters the contract defaults; no advanced value sneaks in.
    assert set(request["parameters"]) == {"epochs", "batchSize", "imageSize"}
    assert request["parameters"]["epochs"] == 7
    assert request["parameters"]["batchSize"] == contract.parameter("batchSize").default
    assert request["parameters"]["imageSize"] == contract.parameter("imageSize").default
    assert request["epochs"] == 7
    assert request["batchSize"] == contract.parameter("batchSize").default
    assert request["imgsz"] == contract.parameter("imageSize").default

    settings = container.services["training"]._runs[run_id]["settings"]
    assert "preset" not in settings
    assert "presetChanged" not in settings


# ---------------------------------------------------------------------------------------------
# e. Booleans are never accepted as parameter values (strict union)
# ---------------------------------------------------------------------------------------------

def test_the_job_start_route_refuses_a_boolean_parameter(env, tmp_path):
    client, _container, _runs = _seed(env, tmp_path)
    res = client.post("/training/start", json={"jobId": "job-1", "modelId": MODEL, "parameters": {"epochs": True}})
    assert res.status_code == 422, res.text


def test_the_dataset_start_route_refuses_a_boolean_parameter(versions_env):
    client, _ = versions_env
    version = _ready(client)
    res = client.post(
        f"/api/v1/datasets/{version['datasetId']}/versions/{version['versionId']}/training-runs",
        json={"modelId": MODEL, "parameters": {"epochs": True}},
    )
    assert res.status_code == 422, res.text


def test_the_job_start_route_refuses_a_boolean_top_level_field(env, tmp_path):
    client, _container, _runs = _seed(env, tmp_path)
    res = client.post("/training/start", json={"jobId": "job-1", "modelId": MODEL, "epochs": True})
    assert res.status_code == 422, res.text


def test_the_dataset_start_route_refuses_a_boolean_top_level_field(versions_env):
    client, _ = versions_env
    version = _ready(client)
    res = client.post(
        f"/api/v1/datasets/{version['datasetId']}/versions/{version['versionId']}/training-runs",
        json={"modelId": MODEL, "epochs": True},
    )
    assert res.status_code == 422, res.text


# ---------------------------------------------------------------------------------------------
# f. The preset training default in the user preferences
# ---------------------------------------------------------------------------------------------

def test_the_preferences_accept_a_preset_default(versions_env):
    client, _ = versions_env
    patched = client.patch("/api/v1/me/preferences", json={"trainingDefaults": {"preset": "best"}})
    assert patched.status_code == 200, patched.text
    assert patched.json()["trainingDefaults"]["preset"] == "best"
    assert client.get("/api/v1/me/preferences").json()["trainingDefaults"]["preset"] == "best"
    assert client.patch("/api/v1/me/preferences", json={"trainingDefaults": {"preset": "turbo"}}).status_code == 422