"""A finished training run stays unpublished until its owner publishes it (#482).

An unpublished model is left out of the Models library, the model detail, the dataset outputs, the evaluation candidates and
every start of an evaluation or an export; a run recorded before the rule has no flag and counts as published.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from cvf_core.blob import keys
from occiplab_api.auth.service import USER_ID_BASE
from occiplab_api.tests.test_model_evaluation import (  # noqa: F401  (ev_env and env are fixtures)
    RUN,
    _base,
    _post,
    _seed_run,
    _typed_blobs,
    env,
    ev_env,
)
from occiplab_api.services.model_export_service import NO_MODEL
from occiplab_api.tests.test_model_export import _seed_job
from occiplab_api.tests.test_versions_api import JOB


def _training(c):
    return c.services["training"]


def _unpublish(c):
    asyncio.run(_training(c)._update_run(RUN, published=False))


def _library_ids(client):
    return [m["runId"] for m in client.get("/api/v1/models").json()]


def _candidate_ids(client, version):
    return [m["runId"] for m in client.get(f"{_base(version)}/evaluations/candidates").json()["models"]]


def _outputs_model_run(client, version):
    items = client.get(f"/api/v1/jobs/{JOB}/versions/{version['versionId']}/outputs").json()["items"]
    return [o["result"]["modelRunId"] for o in items if o["tool"] == "train"]


def _export(client, run=RUN):
    return client.post(f"/api/v1/training-runs/{run}/exports", json={"format": "onnx"})


def test_a_run_with_no_flag_is_published(ev_env):
    client, c, version, _, _ = ev_env
    assert "published" not in _training(c)._runs[RUN]
    assert _library_ids(client) == [RUN]
    assert client.get(f"/api/v1/models/{RUN}").status_code == 200
    assert client.get(f"/api/v1/training-runs/{RUN}").json()["published"] is True


def test_an_unpublished_run_is_hidden_everywhere_and_refused(ev_env):
    client, c, version, line, _ = ev_env
    _unpublish(c)
    assert _library_ids(client) == []
    assert client.get(f"/api/v1/models/{RUN}").status_code == 404
    assert _candidate_ids(client, version) == []
    assert _outputs_model_run(client, version) == [None]
    assert _post(client, version).status_code in (404, 409)
    assert line.rows == []
    refused = _export(client)
    assert refused.status_code == 409 and refused.json()["detail"] == NO_MODEL
    assert client.get(f"/api/v1/training-runs/{RUN}/exports").status_code == 404


def test_the_owner_still_reaches_the_run_page_and_its_files(ev_env):
    client, c, version, _, _ = ev_env
    _unpublish(c)
    detail = client.get(f"/api/v1/training-runs/{RUN}")
    assert detail.status_code == 200 and detail.json()["published"] is False
    assert RUN in [r["runId"] for r in client.get("/api/v1/training-runs").json()]
    assert client.get(f"/api/v1/training-runs/{RUN}/package").status_code != 404


def test_publishing_shows_the_model_and_allows_evaluate_and_export(ev_env):
    client, c, version, line, _ = ev_env
    _unpublish(c)
    assert _post(client, version).status_code in (404, 409)
    res = client.post(f"/api/v1/training-runs/{RUN}/publish")
    assert res.status_code == 200, res.text
    assert res.json()["published"] is True and res.json()["status"] == "COMPLETED"
    assert _library_ids(client) == [RUN]
    assert client.get(f"/api/v1/models/{RUN}").status_code == 200
    assert _candidate_ids(client, version) == [RUN]
    assert _outputs_model_run(client, version) == [RUN]
    assert _post(client, version).status_code == 202
    # past the publish check: whatever the export says now, it is no longer "no trained model"
    assert _export(client).json().get("detail") != NO_MODEL
    assert client.get(f"/api/v1/training-runs/{RUN}/exports").status_code == 200


def test_publishing_twice_succeeds_and_changes_nothing(ev_env):
    client, c, *_ = ev_env
    _unpublish(c)
    first = client.post(f"/api/v1/training-runs/{RUN}/publish")
    second = client.post(f"/api/v1/training-runs/{RUN}/publish")
    assert first.status_code == second.status_code == 200
    assert first.json() == second.json()


def test_publishing_survives_a_reload_of_the_stored_row(ev_env):
    client, c, *_ = ev_env
    from occiplab_api.storage import entities

    _unpublish(c)
    stored = entities.training_run_from_entity(entities.training_run_to_entity(RUN, _training(c)._runs[RUN]))
    assert stored["published"] is False
    client.post(f"/api/v1/training-runs/{RUN}/publish")
    stored = entities.training_run_from_entity(entities.training_run_to_entity(RUN, _training(c)._runs[RUN]))
    assert stored["published"] is True
    legacy = {k: v for k, v in _training(c)._runs[RUN].items() if k != "published"}
    assert "published" not in entities.training_run_from_entity(entities.training_run_to_entity(RUN, legacy))


def test_a_run_that_is_not_completed_cannot_be_published(ev_env):
    client, c, *_ = ev_env
    for status in ("FAILED", "TRAINING", "PREPARING", "CANCELLED"):
        asyncio.run(_training(c)._update_run(RUN, status=status))
        res = client.post(f"/api/v1/training-runs/{RUN}/publish")
        assert res.status_code == 409, status
    assert "published" not in _training(c)._runs[RUN]


def test_another_users_run_and_a_missing_run_are_404(ev_env):
    client, c, version, *_ = ev_env
    _seed_job(c, "9999", USER_ID_BASE + 3)
    _seed_run(c, version["versionId"], run_id="train-" + "c" * 32, job_id="9999")
    asyncio.run(_training(c)._update_run("train-" + "c" * 32, published=False))
    assert client.post(f"/api/v1/training-runs/train-{'c' * 32}/publish").status_code == 404
    assert client.post("/api/v1/training-runs/missing/publish").status_code == 404
    assert _training(c)._runs["train-" + "c" * 32]["published"] is False


def test_a_completed_run_is_recorded_unpublished(ev_env):
    client, c, version, *_ = ev_env
    run_id = "train-" + "d" * 32
    asyncio.run(_training(c)._finalize_completed(run_id, JOB, None, {}))
    assert _training(c)._runs[run_id]["published"] is False


def test_a_machine_trained_run_gets_the_flag_too(ev_env):
    client, c, *_ = ev_env
    run_id = "train-" + "e" * 32
    asyncio.run(_training(c)._update_run(run_id, status="TRAINING", annotationJobId=JOB))
    run = SimpleNamespace(attempt_id=run_id, job_id=JOB, result={"modelPath": "blob://x/best.pt", "metrics_final": {}}, error=None)
    asyncio.run(_training(c)._on_run_completed(run))
    assert _training(c)._runs[run_id]["status"] == "COMPLETED" and _training(c)._runs[run_id]["published"] is False

def test_a_replayed_completion_keeps_a_published_run_published(ev_env):
    client, c, *_ = ev_env
    run_id = "train-" + "f" * 32
    asyncio.run(_training(c)._update_run(run_id, status="TRAINING", annotationJobId=JOB))
    asyncio.run(_training(c)._finalize_completed(run_id, JOB, None, {}))
    assert client.post(f"/api/v1/training-runs/{run_id}/publish").status_code == 200
    asyncio.run(_training(c)._finalize_completed(run_id, JOB, None, {}))
    assert _training(c)._runs[run_id]["published"] is True


def test_publishing_is_audited_once_and_a_failed_store_rolls_back(ev_env, monkeypatch, caplog):
    import logging

    client, c, *_ = ev_env
    _unpublish(c)
    with caplog.at_level(logging.INFO):
        client.post(f"/api/v1/training-runs/{RUN}/publish")
        client.post(f"/api/v1/training-runs/{RUN}/publish")
    assert len([r for r in caplog.records if getattr(r, "audit_event", "") == "model.published"]) == 1
    _unpublish(c)

    async def boom(run_id):
        raise RuntimeError("storage down")

    monkeypatch.setattr(_training(c), "_persist_run", boom)
    try:
        asyncio.run(_training(c).publish_run(RUN))
    except RuntimeError:
        pass
    assert _training(c)._runs[RUN]["published"] is False
