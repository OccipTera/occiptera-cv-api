"""The model catalog file is the one list of models."""

import pytest

from cvf_core.domain.catalog import load_catalog, parse_catalog

GOOD = """
version: 1
tracking_models:
  - {id: a, name: A, description: first, checkpoint: a.pt, config: a.yaml, default: true}
  - {id: b, name: B, checkpoint: b.pt, config: b.yaml}
training_models:
  - {id: y1, name: Y1, weights: {file: y1.pt, url: 'https://x.test/y1.pt', sha256: 'dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd'}}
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
        (lambda t: t.replace("{id: y1,", "{id: 'Bad Id',"), "lowercase letters"),
        (lambda t: t[: t.index("training_models:")] + "training_models: []\n", "non-empty list"),
    ],
)
def test_mistakes_in_the_file_are_reported_with_where_they_are(mutate, needle):
    with pytest.raises(ValueError, match=needle):
        parse_catalog(mutate(GOOD))


def test_the_api_trains_only_the_models_the_catalog_lists():
    from occiplab_api.services.training_service import ALLOWED_MODELS

    assert ALLOWED_MODELS == load_catalog().training_model_ids
