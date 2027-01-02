"""A name and a number for every model (#860): numbers are per person, given once in start order, and never change."""

from __future__ import annotations

import asyncio

from occiplab_api.tests.test_model_evaluation import (  # noqa: F401  (ev_env and env are fixtures)
    FOREIGN_RUN,
    OTHER_USER,
    RUN,
    _base,
    _seed_run,
    _typed_blobs,
    env,
    ev_env,
)

SECOND = "train-" + "d" * 32
THIRD = "train-" + "e" * 32


def _training(c):
    return c.services["training"]


def _stored(c, run_id):
    return c.training_repo.get_run(run_id)


def _seed_more(c, version):
    from occiplab_api.tests.test_versions_api import JOB

    for run_id, started in ((THIRD, "2026-11-16T00:00:00+00:00"), (SECOND, "2026-11-15T00:00:00+00:00")):
        _seed_run(c, version["versionId"], run_id=run_id, job_id=JOB)
        asyncio.run(_training(c)._update_run(run_id, startedAt=started))


def _foreign_model(c, version):
    from cvf_core.domain.models import TrackingJob, TrackingJobStatus
    from occiplab_api.storage import entities

    c.job_repo.upsert(entities.job_to_entity(TrackingJob(
        job_id="job-victim", video_file="v.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00", user_id=OTHER_USER)))
    _seed_run(c, "dsv_x", run_id=FOREIGN_RUN, job_id="job-victim")


def test_existing_runs_are_numbered_in_start_order_when_models_are_listed(ev_env):
    client, c, version, _, _ = ev_env
    _seed_more(c, version)
    models = {m["runId"]: m for m in client.get("/api/v1/models").json()}
    assert [models[r]["runNumber"] for r in (RUN, SECOND, THIRD)] == [1, 2, 3]
    assert models[SECOND]["name"] == "yolo26n-2"
    assert _stored(c, THIRD)["runNumber"] == 3


def test_filling_twice_and_after_deleting_other_runs_never_changes_a_number(ev_env):
    client, c, version, _, _ = ev_env
    _seed_more(c, version)
    client.get("/api/v1/models")
    asyncio.run(_training(c).ensure_numbers(_user(c)))
    c.training_repo.delete_run(RUN)
    _training(c)._runs.pop(RUN)
    models = {m["runId"]: m["runNumber"] for m in client.get("/api/v1/models").json()}
    assert models == {SECOND: 2, THIRD: 3}


def _user(c):
    from occiplab_api.auth.service import USER_ID_BASE

    return USER_ID_BASE


def test_two_fills_at_once_give_each_run_one_number(ev_env):
    client, c, version, _, _ = ev_env
    _seed_more(c, version)
    user = _user(c)

    async def both():
        await asyncio.gather(_training(c).ensure_numbers(user), _training(c).ensure_numbers(user))

    asyncio.run(both())
    numbers = sorted(_stored(c, r)["runNumber"] for r in (RUN, SECOND, THIRD))
    assert numbers == [1, 2, 3]
    assert c.counter_repo.get(f"run-number-{user}") == 4


def test_a_number_already_in_the_table_is_adopted_not_replaced(ev_env):
    client, c, version, _, _ = ev_env
    c.training_repo.upsert_run({"PartitionKey": "runs", "RowKey": RUN, "runNumber": 9})
    # the working set is stale: it has no number, the table does
    asyncio.run(_training(c).ensure_numbers(_user(c)))
    assert _training(c)._runs[RUN]["runNumber"] == 9
    assert _stored(c, RUN)["runNumber"] == 9


def test_a_new_run_takes_the_next_number_after_older_runs_are_numbered(ev_env):
    client, c, version, _, _ = ev_env
    user = _user(c)
    asyncio.run(_training(c).ensure_numbers(user))  # RUN gets 1
    assert c.counter_repo.allocate(f"run-number-{user}", 1) == 2
    asyncio.run(_training(c).ensure_numbers(user))
    assert _training(c)._runs[RUN]["runNumber"] == 1


def test_the_default_name_is_the_base_model_and_the_number_and_a_rename_changes_it_everywhere(ev_env):
    client, c, version, _, _ = ev_env
    assert client.get(f"/api/v1/models/{RUN}").json()["name"] == "yolo26n-1"
    res = client.patch(f"/api/v1/models/{RUN}", json={"name": "  Forklifts, night  "})
    assert res.status_code == 200, res.text
    assert res.json()["name"] == "Forklifts, night" and res.json()["runNumber"] == 1
    assert client.get("/api/v1/models").json()[0]["name"] == "Forklifts, night"
    run = client.get(f"/api/v1/training-runs/{RUN}").json()
    assert run["name"] == "Forklifts, night" and run["runNumber"] == 1
    assert [r["name"] for r in client.get("/api/v1/training-runs").json()] == ["Forklifts, night"]
    assert _stored(c, RUN)["name"] == "Forklifts, night"
    candidate = client.get(f"{_base(version)}/evaluations/candidates").json()["models"][0]
    assert candidate["name"] == "Forklifts, night" and candidate["runNumber"] == 1


def test_an_empty_or_blank_name_goes_back_to_the_default_and_duplicates_are_allowed(ev_env):
    client, c, version, _, _ = ev_env
    _seed_more(c, version)
    for run in (RUN, SECOND):
        assert client.patch(f"/api/v1/models/{run}", json={"name": "Same"}).status_code == 200
    assert {m["name"] for m in client.get("/api/v1/models").json() if m["runId"] in (RUN, SECOND)} == {"Same"}
    assert client.patch(f"/api/v1/models/{SECOND}", json={"name": "   "}).json()["name"] == "yolo26n-2"
    assert client.patch(f"/api/v1/models/{RUN}", json={"name": ""}).json()["name"] == "yolo26n-1"
    assert _stored(c, RUN)["name"] == ""
    assert client.get(f"/api/v1/models/{RUN}").json()["name"] == "yolo26n-1"


def test_a_bad_name_is_a_422_and_changes_nothing(ev_env):
    client, c, version, _, _ = ev_env
    for bad in ("x" * 81, "a\x00b", "line\nbreak", "tab\there", "bell\x07", "a\u200bb", "a\u202eb", "a\u2066b", "a\u200fb", 5, None):
        assert client.patch(f"/api/v1/models/{RUN}", json={"name": bad}).status_code == 422, bad
    assert client.patch(f"/api/v1/models/{RUN}", json={"name": "x" * 80}).status_code == 200
    assert client.patch(f"/api/v1/models/{RUN}", json={"name": "ok", "other": 1}).status_code == 422
    assert client.get(f"/api/v1/models/{RUN}").json()["name"] == "x" * 80


def test_another_users_model_is_a_404_to_read_and_to_rename(ev_env):
    client, c, version, _, _ = ev_env
    _foreign_model(c, version)
    read = client.get(f"/api/v1/models/{FOREIGN_RUN}")
    renamed = client.patch(f"/api/v1/models/{FOREIGN_RUN}", json={"name": "mine now"})
    missing = client.patch("/api/v1/models/train-" + "f" * 32, json={"name": "x"})
    assert read.status_code == renamed.status_code == missing.status_code == 404
    assert "name" not in _stored(c, FOREIGN_RUN)
    assert FOREIGN_RUN not in [m["runId"] for m in client.get("/api/v1/models").json()]
    # the foreign run is not numbered for the caller
    assert "runNumber" not in _stored(c, FOREIGN_RUN)


def test_an_unpublished_model_cannot_be_renamed(ev_env):
    client, c, version, _, _ = ev_env
    asyncio.run(_training(c)._update_run(RUN, published=False))
    assert client.patch(f"/api/v1/models/{RUN}", json={"name": "x"}).status_code == 404
    assert "name" not in _stored(c, RUN)


def test_a_run_that_is_started_gets_the_next_number_and_older_runs_first(ev_env):
    client, c, version, _, _ = ev_env
    from occiplab_api.tests.test_versions_api import JOB

    async def start():
        return await _training(c).start_training(
            JOB, "yolo26n", "ultralytics.detect", {"epochs": 1, "batchSize": 1, "imageSize": 640}, None, False,
            version["versionId"],
        )

    try:
        new = asyncio.run(start())
    except Exception:  # noqa: BLE001 - dispatching may be unavailable in the fakes; the row is written before it
        new = next(r for r in _training(c)._runs if r not in (RUN,))
    assert _training(c)._runs[RUN]["runNumber"] == 1
    assert _training(c)._runs[new]["runNumber"] == 2
    assert _stored(c, new)["runNumber"] == 2


def test_evaluation_prediction_comparison_and_runs_carry_the_model_name(ev_env):
    client, c, version, _, _ = ev_env
    client.patch(f"/api/v1/models/{RUN}", json={"name": "Fork"})
    from types import SimpleNamespace

    from occiplab_api.api.v1.all_runs import _Lookups, _model_refs

    look = _Lookups(SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(container=c))), SimpleNamespace(user_id=_user(c)))
    from occiplab_api.tests.test_versions_api import JOB

    refs = asyncio.run(_model_refs(look, SimpleNamespace(job_id=JOB), RUN))
    assert refs == {"model_name": "Fork", "model_run_number": 1}
    row = asyncio.run(_training(c).run_row(RUN))
    from occiplab_api.services.training_service import effective_name, run_number

    assert effective_name(row) == "Fork" and run_number(row) == 1
    assert effective_name({"modelId": "yolo26n"}) == "yolo26n"
    assert effective_name({}) == "model"


def test_a_trailing_newline_is_trimmed_and_blank_with_newline_resets(ev_env):
    client, c, version, _, _ = ev_env
    assert client.patch(f"/api/v1/models/{RUN}", json={"name": "abc\n"}).json()["name"] == "abc"
    assert client.patch(f"/api/v1/models/{RUN}", json={"name": " \n\t "}).json()["name"] == "yolo26n-1"


def test_a_rename_is_audited(ev_env, monkeypatch):
    client, c, version, _, _ = ev_env
    seen = []
    import occiplab_api.api.v1.published as published

    monkeypatch.setattr(published, "audit", lambda event, **kw: seen.append((event, kw)))
    client.patch(f"/api/v1/models/{RUN}", json={"name": "x"})
    assert seen == [("model.renamed", {"user": _user(c), "run": RUN, "reset": False})]


def test_starting_a_run_first_numbers_runs_of_a_deleted_job_that_a_dataset_keeps(ev_env):
    client, c, version, _, _ = ev_env
    from occiplab_api.tests.test_versions_api import JOB

    gone = "train-" + "9" * 32
    _seed_run(c, version["versionId"], run_id=gone, job_id="job-deleted")
    asyncio.run(_training(c)._update_run(gone, startedAt="2026-01-01T00:00:00+00:00"))
    dataset = asyncio.run(c.services["datasets"].get(version["datasetId"]))
    asyncio.run(c.services["datasets"].save({**dataset, "sourceJobIds": [*dataset["sourceJobIds"], "job-deleted"]}))

    async def start():
        return await _training(c).start_training(
            JOB, "yolo26n", "ultralytics.detect", {"epochs": 1, "batchSize": 1, "imageSize": 640}, None, False,
            version["versionId"],
        )

    try:
        new = asyncio.run(start())
    except Exception:  # noqa: BLE001 - dispatch may be unavailable in the fakes; the row is written before it
        new = next(r for r in _training(c)._runs if r not in (RUN, gone))
    assert _training(c)._runs[gone]["runNumber"] == 1
    assert _training(c)._runs[RUN]["runNumber"] == 2
    assert _training(c)._runs[new]["runNumber"] == 3


def test_runs_nobody_can_number_do_not_defeat_the_fast_path(ev_env):
    client, c, version, _, _ = ev_env
    user = _user(c)
    orphan = "train-" + "8" * 32
    _seed_run(c, version["versionId"], run_id=orphan, job_id="job-nobody")
    asyncio.run(_training(c).ensure_numbers(user))
    assert "runNumber" not in _stored(c, orphan) and _training(c)._runs[RUN]["runNumber"] == 1
    calls = []
    original = _training(c)._resolve_run_tenant

    async def counting(run_id):
        calls.append(run_id)
        return await original(run_id)

    _training(c)._resolve_run_tenant = counting
    asyncio.run(_training(c).ensure_numbers(user))
    asyncio.run(_training(c).ensure_numbers(user))
    assert calls == []
