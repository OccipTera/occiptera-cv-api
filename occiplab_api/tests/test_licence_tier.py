"""Licence and tier: the catalogue serves them, a start refuses a tier the account lacks, and a completed run stores the licence files."""

import asyncio
import json

from cvf_core.blob import keys
from cvf_core.domain.catalog import load_catalog
from cvf_core.domain.state_machine import RunState
from cvf_core.queue.messages import JobKind
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.tests.test_training_routes import (  # noqa: F401  (env is a fixture)
    _seed,
    _start_run_and_wait_for_request,
    _wait_status,
    _worker_claim,
    env,
)
from occiplab_api.tests.test_versions_api import (  # noqa: F401  (env is a fixture)
    JOB as PUB_JOB,
)
from occiplab_api.tests.test_versions_api import (  # noqa: F401  (env is a fixture)
    env as versions_env,
)

# The keys every licence mapping carries (cvf_core.domain.licences.licence_json).
LICENCE_KEYS = {"code", "weights", "commercialHostedUse", "obligations", "texts", "source", "checkedOn"}
REFUSED = "This model needs a licence your account does not have."


def _licensed(monkeypatch, model_id="yolov8n"):
    """Make the catalogue say this one model needs a licence the account does not have."""
    monkeypatch.setattr(
        "occiplab_api.api.v1.training.effective_tier",
        lambda mid: "licensed" if mid == model_id else "free",
    )


def test_the_catalogue_serves_the_tier_and_the_licence_of_every_model(env):  # noqa: F811
    client, *_ = env
    items = client.get("/training/models").json()
    assert [m["id"] for m in items] == list(load_catalog().training_model_ids)
    for item in items:
        assert item["tier"] == "free"
        assert LICENCE_KEYS <= set(item["licence"])


def test_the_contract_serves_the_obligations_hosted_use_and_the_per_family_licence(versions_env):  # noqa: F811
    client, _ = versions_env
    body = client.get("/api/v1/catalog/training-contract").json()
    assert body["obligations"] and body["hostedUse"]
    for family in body["families"]:
        assert family["tier"] == "free"
        assert LICENCE_KEYS <= set(family["licence"])


def test_a_licensed_model_is_refused_on_the_job_route_before_anything_is_queued(env, tmp_path, monkeypatch):  # noqa: F811
    _shim, _calls, training_service, _upload_root, _runs = env
    client, container, runs = _seed(env, tmp_path)
    _licensed(monkeypatch)
    res = client.post("/training/start", json={"jobId": "job-1", "modelId": "yolov8n"})
    assert res.status_code == 403
    assert res.json()["detail"] == REFUSED
    # The refusal comes before placement, the limit check and the queue: no run row, nothing queued.
    assert training_service._runs == {}
    assert asyncio.run(runs.list_for_job("job-1")) == []


def test_a_licensed_model_is_refused_on_the_published_route(versions_env, monkeypatch):  # noqa: F811
    from occiplab_api.tests.test_published_api import _ready

    client, container = versions_env
    _licensed(monkeypatch)
    version = _ready(client)
    res = client.post(
        f"/api/v1/datasets/{version['datasetId']}/versions/{version['versionId']}/training-runs",
        json={"modelId": "yolov8n"},
    )
    assert res.status_code == 403
    assert res.json()["detail"] == REFUSED
    assert container.services["training"]._runs == {}
    # Publishing queued the version's health check; the refused training started nothing else.
    assert [r.kind.value for r in asyncio.run(container.services["runs"].list_for_job(PUB_JOB))] == ["dataset.health"]


def test_completion_stores_the_licence_files_and_a_second_completion_leaves_the_same(env, tmp_path, monkeypatch):  # noqa: F811
    _shim, _calls, training_service, _upload_root, _runs = env
    client, container, runs = _seed(env, tmp_path)
    run_id = _start_run_and_wait_for_request(client, runs)

    training_container = container.settings.blob.training_container
    # What a completed run keeps, plus a stale licence file and a neighbour prefix that must not be touched.
    container.blob_client.upload_bytes(b"weights", training_container, keys.training_key(run_id, "models/best.pt"))
    container.blob_client.upload_bytes(b"stale", training_container, keys.training_key(run_id, "models/licence/old.txt"))
    container.blob_client.upload_bytes(b"neighbour", training_container, keys.training_key(run_id, "models/licence-x/keep.txt"))
    container.blob_client.upload_bytes(b"series", training_container, keys.training_results_key(run_id, "metrics-series"))
    container.blob_client.upload_bytes(b"image", training_container, keys.training_prediction_key(run_id, 1))

    uploads: list[tuple[str, str | None]] = []
    original = container.blob_client.upload_bytes

    def spy(data, cont, key, content_type=None):
        uploads.append((key, content_type))
        return original(data, cont, key, content_type)

    monkeypatch.setattr(container.blob_client, "upload_bytes", spy)

    model_path = f"blob://{training_container}/{keys.training_key(run_id, 'models/best.pt')}"
    _worker_claim(runs, run_id)
    # The worker's result names another model; the stored run record must win.
    asyncio.run(runs.complete("job-1", run_id, "w1", {"modelPath": model_path, "modelId": "yolo26n-seg"}))
    status = _wait_status(training_service, run_id)
    assert status["status"] == "COMPLETED", status

    prefix = keys.training_key(run_id, "models/licence/")
    names = [b["name"] for b in container.blob_client.list_blobs(training_container, prefix)]
    assert names == [f"{prefix}AGPL-3.0-only.txt", f"{prefix}licence.json"]
    # The stale file is gone; everything else is untouched.
    assert container.blob_client.get_size(training_container, keys.training_key(run_id, "models/licence/old.txt")) is None
    assert container.blob_client.download_bytes(training_container, keys.training_key(run_id, "models/best.pt")) == b"weights"
    assert container.blob_client.download_bytes(training_container, keys.training_key(run_id, "models/licence-x/keep.txt")) == b"neighbour"
    assert container.blob_client.download_bytes(training_container, keys.training_results_key(run_id, "metrics-series")) == b"series"
    assert container.blob_client.download_bytes(training_container, keys.training_prediction_key(run_id, 1)) == b"image"
    # The content types: the record is JSON, the licence text is plain text.
    by_key = dict(uploads)
    assert by_key[f"{prefix}licence.json"] == "application/json"
    assert by_key[f"{prefix}AGPL-3.0-only.txt"] == "text/plain; charset=utf-8"
    # The record names the stored model, not the one the worker's result carried.
    record = json.loads(container.blob_client.download_bytes(training_container, f"{prefix}licence.json"))
    assert record["modelId"] == "yolov8n"
    assert record["tier"] == "free"
    assert record["licence"]["code"] == "AGPL-3.0-only"

    # A second completion leaves the same files.
    asyncio.run(training_service._on_run_completed(
        RunRecord(job_id="job-1", attempt_id=run_id, kind=JobKind.TRAINING_RUN, user_id=0,
                  state=RunState.COMPLETED, result={"modelPath": model_path})
    ))
    names2 = [b["name"] for b in container.blob_client.list_blobs(training_container, prefix)]
    assert names2 == names


def test_a_blob_error_still_completes_the_run_and_logs_only_the_class(env, tmp_path, monkeypatch, caplog):  # noqa: F811
    import occiplab_api.services.training_service as training_service_module

    _shim, _calls, training_service, _upload_root, _runs = env
    client, container, runs = _seed(env, tmp_path)
    run_id = _start_run_and_wait_for_request(client, runs)

    # The module logger does not propagate; let caplog see it for this test.
    monkeypatch.setattr(training_service_module.logger, "propagate", True)

    def raise_with_url(*_args, **_kwargs):
        raise RuntimeError("https://account.blob.core.windows.net/training/run/models/licence/licence.json")

    monkeypatch.setattr(container.blob_client, "upload_bytes", raise_with_url)

    model_path = f"blob://{container.settings.blob.training_container}/{keys.training_key(run_id, 'models/best.pt')}"
    _worker_claim(runs, run_id)
    asyncio.run(runs.complete("job-1", run_id, "w1", {"modelPath": model_path}))
    status = _wait_status(training_service, run_id)
    assert status["status"] == "COMPLETED", status
    # The end event is published even though the licence files are not there.
    assert any(ev.get("event") == "training.completed" for ev in training_service._fake_events.published
               if ev.get("attemptId") == run_id)
    lines = [r.getMessage() for r in caplog.records if r.name == "occiplab_api.services.training_service"]
    assert any("Licence files not stored" in line and "RuntimeError" in line for line in lines)
    assert not any("blob.core.windows.net" in line for line in lines)


def test_completion_stores_the_licence_files_on_a_fresh_service_instance(env, tmp_path):  # noqa: F811
    from occiplab_api.services.training_service import TrainingService

    _shim, _calls, _training_service, _upload_root, _runs = env
    client, container, runs = _seed(env, tmp_path)
    run_id = _start_run_and_wait_for_request(client, runs)

    # A fresh instance has an empty working set and never sees a progress event (the run service's
    # state machine forces a heartbeat before COMPLETE, so the completion hook is called directly,
    # as the second-completion test above does): the licence step must reload the run from the
    # table to find its model id.
    fresh = TrainingService(container)
    model_path = f"blob://{container.settings.blob.training_container}/{keys.training_key(run_id, 'models/best.pt')}"
    asyncio.run(fresh._on_run_completed(
        RunRecord(job_id="job-1", attempt_id=run_id, kind=JobKind.TRAINING_RUN, user_id=0,
                  state=RunState.COMPLETED, result={"modelPath": model_path})
    ))
    status = _wait_status(fresh, run_id)
    assert status["status"] == "COMPLETED", status

    training_container = container.settings.blob.training_container
    prefix = keys.training_key(run_id, "models/licence/")
    names = [b["name"] for b in container.blob_client.list_blobs(training_container, prefix)]
    assert names == [f"{prefix}AGPL-3.0-only.txt", f"{prefix}licence.json"]
    record = json.loads(container.blob_client.download_bytes(training_container, f"{prefix}licence.json"))
    assert record["modelId"] == "yolov8n"


def test_a_hung_licence_store_does_not_delay_completion(env, tmp_path, monkeypatch, caplog):  # noqa: F811
    import time

    import occiplab_api.services.training_service as training_service_module

    _shim, _calls, training_service, _upload_root, _runs = env
    client, container, runs = _seed(env, tmp_path)
    run_id = _start_run_and_wait_for_request(client, runs)

    # The module logger does not propagate; let caplog see it for this test.
    monkeypatch.setattr(training_service_module.logger, "propagate", True)
    monkeypatch.setattr(training_service_module, "LICENSE_STORAGE_TIMEOUT_SECONDS", 0.01)

    def slow(*_args, **_kwargs):
        time.sleep(0.25)
        return None

    monkeypatch.setattr(container.blob_client, "upload_bytes", slow)
    monkeypatch.setattr(container.blob_client, "delete_prefix", slow)

    model_path = f"blob://{container.settings.blob.training_container}/{keys.training_key(run_id, 'models/best.pt')}"
    _worker_claim(runs, run_id)
    asyncio.run(runs.complete("job-1", run_id, "w1", {"modelPath": model_path}))
    status = _wait_status(training_service, run_id)
    assert status["status"] == "COMPLETED", status
    # The end event is published even though the licence files are not there.
    assert any(ev.get("event") == "training.completed" for ev in training_service._fake_events.published
               if ev.get("attemptId") == run_id)
    lines = [r.getMessage() for r in caplog.records if r.name == "occiplab_api.services.training_service"]
    assert any("Licence files not stored" in line and "TimeoutError" in line for line in lines)


def test_an_unknown_model_clears_the_stale_licence_prefix_and_writes_nothing(env, tmp_path, monkeypatch, caplog):  # noqa: F811
    import occiplab_api.services.training_service as training_service_module
    from cvf_core.domain.catalog import Catalog

    _shim, _calls, training_service, _upload_root, _runs = env
    client, container, runs = _seed(env, tmp_path)
    run_id = _start_run_and_wait_for_request(client, runs)

    # The module logger does not propagate; let caplog see it for this test.
    monkeypatch.setattr(training_service_module.logger, "propagate", True)
    # The catalogue no longer knows the run's model: the licence step must clear the stale prefix.
    monkeypatch.setattr(training_service_module, "load_catalog", lambda: Catalog(tracking_models=(), training_models=()))

    training_container = container.settings.blob.training_container
    container.blob_client.upload_bytes(b"stale", training_container, keys.training_key(run_id, "models/licence/old.txt"))

    model_path = f"blob://{container.settings.blob.training_container}/{keys.training_key(run_id, 'models/best.pt')}"
    _worker_claim(runs, run_id)
    asyncio.run(runs.complete("job-1", run_id, "w1", {"modelPath": model_path}))
    status = _wait_status(training_service, run_id)
    assert status["status"] == "COMPLETED", status
    # The stale file is gone and nothing was written under the prefix.
    assert container.blob_client.get_size(training_container, keys.training_key(run_id, "models/licence/old.txt")) is None
    assert [b["name"] for b in container.blob_client.list_blobs(training_container, keys.training_key(run_id, "models/licence/"))] == []
    lines = [r.getMessage() for r in caplog.records if r.name == "occiplab_api.services.training_service"]
    assert any("Licence files not stored" in line and run_id in line for line in lines)
