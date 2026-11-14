"""The model catalog file is the one list of models (plan 09)."""

import pytest
from fastapi.testclient import TestClient

from foundry_api.catalog import load_catalog, parse_catalog

GOOD = """
version: 1
tracking_models:
  - {id: a, name: A, description: first, checkpoint: a.pt, config: a.yaml, default: true}
  - {id: b, name: B, checkpoint: b.pt, config: b.yaml}
training_models:
  - {id: y1, name: Y1}
"""


def test_the_shipped_catalog_is_valid_and_has_one_default():
    catalog = load_catalog()
    assert catalog.default_tracking_model.id == "base_plus"
    assert {m.id for m in catalog.tracking_models} >= {"base_plus", "large", "tiny"}
    assert "yolov8n" in catalog.training_model_ids


def test_an_unknown_or_missing_tracking_model_falls_back_to_the_default():
    catalog = parse_catalog(GOOD)
    assert catalog.tracking_model("b").id == "b"
    assert catalog.tracking_model("nope").id == "a"
    assert catalog.tracking_model(None).id == "a"


@pytest.mark.parametrize(
    "mutate,needle",
    [
        (lambda t: t.replace("version: 1", "version: 2"), "version: 1"),
        (lambda t: t.replace("default: true", "default: false"), "exactly one tracking model"),
        (lambda t: t.replace("{id: b,", "{id: a,"), "duplicate id"),
        (lambda t: t.replace("checkpoint: b.pt, ", ""), "'checkpoint'"),
        (lambda t: t.replace("{id: y1, name: Y1}", "{id: 'Bad Id', name: Y1}"), "lowercase letters"),
        (lambda t: t.replace("training_models:\n  - {id: y1, name: Y1}", "training_models: []"), "non-empty list"),
    ],
)
def test_mistakes_in_the_file_are_reported_with_where_they_are(mutate, needle):
    with pytest.raises(ValueError, match=needle):
        parse_catalog(mutate(GOOD))


def test_workers_and_api_read_the_same_list():
    from workers.common import MODEL_CONFIGS
    from foundry_api.services.training_service import ALLOWED_MODELS

    assert set(MODEL_CONFIGS) == {m.id for m in load_catalog().tracking_models}
    assert MODEL_CONFIGS["base_plus"]["checkpoint"].endswith("/checkpoints/sam2.1_hiera_base_plus.pt")
    assert ALLOWED_MODELS == load_catalog().training_model_ids


def test_catalog_endpoints_list_the_models(fake_container):
    from foundry_api.main import app

    with TestClient(app) as client:
        legacy = client.get("/models").json()
        v1 = client.get("/api/v1/catalog/tracking-models").json()
        training = client.get("/api/v1/catalog/training-models").json()
    assert [m["id"] for m in legacy] == [m["id"] for m in v1] == [m.id for m in load_catalog().tracking_models]
    assert [m for m in v1 if m["default"]] == [next(m for m in v1 if m["id"] == "base_plus")]
    assert [m["id"] for m in training] == list(load_catalog().training_model_ids)
