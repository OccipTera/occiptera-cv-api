"""If a model can be tried, in the models list, and the evaluations of one model (#861)."""

from __future__ import annotations

import asyncio
import json

import pytest

from cvf_core.blob import keys
from occiplab_api import model_evaluations as store
from occiplab_api.tests.test_model_evaluation import (  # noqa: F401  (ev_env and env are fixtures)
    FOREIGN_RUN,
    JOB,
    OTHER_USER,
    RUN,
    _base,
    _dispatch,
    _publish,
    _seed_run,
    _typed_blobs,
    _wait_ready,
    env,
    ev_env,
)

try_env = ev_env


def _models(client):
    return {m["runId"]: m for m in client.get("/api/v1/models").json()}


def _evaluate(client, version, run=RUN, split="val"):
    res = client.post(f"{_base(version)}/evaluations", json={"modelRunId": run, "split": split})
    assert res.status_code == 202, res.text
    return res.json()["evaluationId"]


def _record(c, evaluation_id, job=JOB):
    return store.read_record(c.blob_client, c.settings.blob.training_container, job, evaluation_id)


def _list(client, run=RUN):
    return client.get(f"/api/v1/models/{run}/evaluations")


# -- try in the list -------------------------------------------------------------------------------------------------


def test_a_model_that_can_be_tried_says_so_and_one_that_cannot_says_why(try_env):
    client, c, version, _, state = try_env
    state.kinds = ["model.evaluate", "model.predict"]
    row = _models(client)[RUN]
    assert row["tools"] == ["evaluate", "try"] and row["tryReason"] is None and row["tryMessage"] is None
    state.machines = []
    row = _models(client)[RUN]
    assert row["tools"] == ["evaluate"] and row["tryReason"] == "no-machine"
    assert row["tryMessage"].startswith("None of your machines can run this model.")


@pytest.mark.parametrize("reason", ["licence", "family", "weights", "not-yet", "no-machine"])
def test_the_list_and_a_start_agree_for_each_family_and_reason(try_env, monkeypatch, reason):
    client, c, version, _, state = try_env
    state.kinds = ["model.predict"]
    c.services["video_uploads"].register_run_listener()
    if reason == "licence":
        from occiplab_api.services import prediction_service

        monkeypatch.setattr(prediction_service, "allows", lambda user, tier: False)
    elif reason == "family":
        _seed_run(c, version["versionId"], family="rfdetr.detect")
    elif reason == "weights":
        _seed_run(c, version["versionId"], dispatch=False)
        asyncio.run(c.services["training"]._update_run(RUN, modelPath=None))
    elif reason == "not-yet":
        _seed_run(c, version["versionId"], placement="cloud")
    else:
        state.machines = []
    listed = _models(client).get(RUN)
    start = client.post(f"/api/v1/training-runs/{RUN}/predictions", json={"jobId": JOB})
    if listed is None:  # a model without weights is not in the library at all, and a start refuses it
        assert start.status_code in (404, 409)
        return
    assert "try" not in listed["tools"] and listed["tryReason"] == reason
    assert start.status_code == 409 and start.json()["detail"] == listed["tryMessage"]
    # the same text the model's own predictions route gives
    assert client.get(f"/api/v1/training-runs/{RUN}/predictions").json()["message"] == listed["tryMessage"]


def test_a_tryable_model_is_tryable_at_start_too(try_env):
    client, c, version, _, state = try_env
    state.kinds = ["model.predict"]
    c.services["video_uploads"].register_run_listener()
    assert "try" in _models(client)[RUN]["tools"]
    assert client.post(f"/api/v1/training-runs/{RUN}/predictions", json={"jobId": JOB}).status_code in (200, 202)


def test_the_list_reads_nothing_more_per_model_for_try(try_env, monkeypatch):
    client, c, version, _, state = try_env
    state.kinds = ["model.evaluate", "model.predict"]
    for n in range(2, 101):
        _seed_run(c, version["versionId"], run_id="train-" + f"{n:032x}")
    calls = {"dispatch": 0, "facts": 0, "machines": 0}
    runs = c.services["runs"]
    real_get = runs.get

    async def get(job_id, attempt_id):
        calls["dispatch"] += 1
        return await real_get(job_id, attempt_id)

    monkeypatch.setattr(runs, "get", get)
    from occiplab_api.services.model_package import PackageService

    real_facts = PackageService.facts

    async def facts(self, run_id):
        calls["facts"] += 1
        return await real_facts(self, run_id)

    monkeypatch.setattr(PackageService, "facts", facts)
    compute = c.services["compute"]
    real_list = compute.list_machines

    async def list_machines(user_id):
        calls["machines"] += 1
        return await real_list(user_id)

    compute.list_machines = list_machines
    rows = client.get("/api/v1/models").json()
    assert len(rows) == 100 and all(r["tools"] == ["evaluate", "try"] for r in rows)
    # one dispatch row and one facts read for a model (shared by both tools), one machine listing for the whole list
    assert calls == {"dispatch": 100, "facts": 100, "machines": 1}


# -- the evaluations of one model ------------------------------------------------------------------------------------


def test_a_model_with_no_evaluation_has_an_empty_list_and_a_foreign_one_is_404(try_env):
    client, c, version, _, _ = try_env
    res = _list(client)
    assert res.status_code == 200 and res.json() == {"items": []} and res.headers["cache-control"] == "no-store"
    assert _list(client, "train-" + "f" * 32).status_code == 404
    assert _list(client, "not-a-run").status_code in (404, 422)
    _seed_run(c, "dsv_x", run_id=FOREIGN_RUN, job_id="job-victim")
    assert _list(client, FOREIGN_RUN).status_code == 404


def test_evaluations_of_a_model_are_listed_newest_first_with_same_version_and_same_video(try_env):
    client, c, version, _, _ = try_env
    first = _evaluate(client, version)
    other = _wait_ready(client, _publish(client).json()["versionId"])
    asyncio.run(c.services["runs"].request_cancel(JOB, first, force=True))
    second = _evaluate(client, other, split="all")
    items = _list(client).json()["items"]
    assert [i["evaluationId"] for i in items] == [second, first]
    assert items[0]["versionId"] == other["versionId"]
    assert (items[0]["sameVersion"], items[0]["sameVideo"]) == (False, True)
    assert (items[1]["sameVersion"], items[1]["sameVideo"]) == (True, False)
    assert items[0]["model"]["runId"] == RUN and items[0]["document"] is None


def test_an_evaluation_of_another_model_is_not_listed(try_env):
    client, c, version, _, _ = try_env
    second = "train-" + "d" * 32
    _seed_run(c, version["versionId"], run_id=second)
    mine = _evaluate(client, version)
    asyncio.run(c.services["runs"].request_cancel(JOB, mine, force=True))
    other = _evaluate(client, version, run=second)
    assert [i["evaluationId"] for i in _list(client).json()["items"]] == [mine]
    assert [i["evaluationId"] for i in _list(client, second).json()["items"]] == [other]


def test_neither_flag_is_sent_when_the_trained_on_version_is_not_known(try_env):
    client, c, version, _, _ = try_env
    _evaluate(client, version)
    from occiplab_api.services.evaluation_service import service_for

    index = {version["versionId"]: {"dataset": {"datasetId": version["datasetId"]}, "version": version}}
    (item,) = asyncio.run(service_for(c).list_for_model(RUN, index, "dsv_gone"))
    assert "sameVersion" not in item and "sameVideo" not in item
    (known,) = asyncio.run(service_for(c).list_for_model(RUN, index, version["versionId"]))
    assert known["sameVersion"] is True


def test_a_forged_model_run_id_in_another_users_dataset_is_not_returned(try_env):
    client, c, version, _, _ = try_env
    mine = _evaluate(client, version)
    record = _record(c, mine)
    container = c.settings.blob.training_container
    # a record that names this model, in another user's job and dataset
    from occiplab_api.tests.test_model_name_and_number import _foreign_model

    _foreign_model(c, version)
    forged = {**record, "evaluationId": "ev_" + "1" * 16, "jobId": "job-victim", "datasetId": "ds_victim", "versionId": "dsv_x",
              "createdAt": "2099-01-01T00:00:00+00:00"}
    store.write_record(c.blob_client, container, forged)
    # a record in the caller's own job that names a dataset of somebody else
    wrong_dataset = {**record, "evaluationId": "ev_" + "2" * 16, "datasetId": "ds_victim", "createdAt": "2098-01-01T00:00:00+00:00"}
    store.write_record(c.blob_client, container, wrong_dataset)
    # and one naming a version that is not in any of the caller's datasets
    wrong_version = {**record, "evaluationId": "ev_" + "3" * 16, "versionId": "dsv_x", "createdAt": "2097-01-01T00:00:00+00:00"}
    store.write_record(c.blob_client, container, wrong_version)
    assert [i["evaluationId"] for i in _list(client).json()["items"]] == [mine]
    # the foreign user's own model never shows the caller's evaluation either
    assert _list(client, FOREIGN_RUN).status_code == 404


def test_the_models_evaluations_route_checks_the_run_and_the_user():
    from occiplab_api.auth.access import require_run_access
    from occiplab_api.dependencies import get_current_user
    from occiplab_api.tests.test_route_authorisation import _calls, _v1_routes

    (route,) = [r for r in _v1_routes() if r.path == "/api/v1/models/{run_id}/evaluations"]
    calls = _calls(route.dependant)
    assert require_run_access in calls and get_current_user in calls
