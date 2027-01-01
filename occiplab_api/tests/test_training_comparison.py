"""Q190: comparing finished training runs of one dataset version.

The route ``GET /api/v1/datasets/{dataset_id}/versions/{version_id}/training-comparison`` and its service:
the six checks in order, the answer's shape, the tier rules, and that no result document is read on a refusal.
"""

from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace

import pytest

from cvf_core.blob import keys
from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from cvf_core.domain.training_results import epoch_point, metrics_series_document
from cvf_core.queue.messages import JobKind
from occiplab_api.auth.service import USER_ID_BASE
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.services import training_comparison as comparison
from occiplab_api.storage import entities
from occiplab_api.tests.test_published_api import _ready
from occiplab_api.tests.test_versions_api import JOB, env  # noqa: F401  (env is a fixture)

EARLY = "2026-11-19T10:00:00+00:00"
LATE = "2026-11-19T11:00:00+00:00"


@pytest.fixture()
def training(fake_container):
    """A fresh TrainingService working set."""
    svc = fake_container.services["training"]
    svc._runs.clear()
    svc._loaded = False
    return svc


def _seed_run(service, run_id: str, **fields) -> None:
    """Seed a run into the service's working set and the fake table (the test_training_results_api pattern)."""
    run = {"status": "COMPLETED", "percent": 100.0, "modelPath": None, "error": None}
    run.update(fields)
    service._runs[run_id] = run
    service._training_repo.upsert_run(entities.training_run_to_entity(run_id, run))


def _store_document(container, run_id: str, doc_type: str, document: dict) -> None:
    """Store a result document in the fake blob client."""
    raw = json.dumps(document).encode("utf-8")
    container.blob_client.upload_bytes(
        raw, container.settings.blob.training_container, keys.training_results_key(run_id, doc_type)
    )


def _compare(client, dataset_id: str, version_id: str, run_ids: list[str]):
    return client.get(
        f"/api/v1/datasets/{dataset_id}/versions/{version_id}/training-comparison",
        params=[("run", run_id) for run_id in run_ids],
    )


def _own_run(service, run_id: str, started_at: str = EARLY, **fields) -> None:
    """A finished run of the caller's job on the published version, detect task."""
    base = {
        "annotationJobId": JOB, "versionId": None, "modelId": "yolov8n",
        "settings": {"family": "ultralytics.detect", "task": "detect"},
        "startedAt": started_at, "finishedAt": started_at,
    }
    base.update(fields)
    _seed_run(service, run_id, **base)


def _audit_lines(caplog, name: str) -> list[logging.LogRecord]:
    return [r for r in caplog.records if getattr(r, "audit_event", "") == name]


def test_the_comparison_answers_the_shape_oldest_first_and_drops_unknown_point_keys(env, training, fake_container):
    """200: exactly the documented fields, runs oldest first whatever order was asked, and an unknown key
    planted in a row point does not appear."""
    client, container = env
    version = _ready(client)
    ds, vid = version["datasetId"], version["versionId"]

    # Run A: a metrics-series document (bestEpoch) and an unknown key planted in its row points.
    _own_run(training, "train-a", started_at=EARLY, versionId=vid,
              metrics=[{"epoch": 1, "trainBoxLoss": 0.9, "map5095": 0.3, "planted": 1}],
              resultDocuments=["metrics-series"])
    points = [
        epoch_point(1, {"trainBoxLoss": 0.9, "valBoxLoss": 0.5, "map5095": 0.3}),
        epoch_point(2, {"trainBoxLoss": 0.8, "valBoxLoss": 0.4, "map5095": 0.4}),
    ]
    _store_document(container, "train-a", "metrics-series", metrics_series_document(points, {"map5095": 0.4}, best_epoch=2))

    # Run B: no document, so the row's points are the answer and bestEpoch is null.
    _own_run(training, "train-b", started_at=LATE, versionId=vid,
              metrics=[{"epoch": 1, "trainBoxLoss": 0.7, "map5095": 0.5, "planted": 2}])

    # The ids are asked newest first; the answer is oldest first.
    res = _compare(client, ds, vid, ["train-b", "train-a"])
    assert res.status_code == 200, res.text
    body = res.json()
    assert set(body) == {"datasetId", "versionId", "task", "runs"}
    assert body["datasetId"] == ds and body["versionId"] == vid and body["task"] == "detect"
    assert [r["runId"] for r in body["runs"]] == ["train-a", "train-b"]
    for run in body["runs"]:
        assert set(run) == {"runId", "name", "runNumber", "modelId", "family", "settings", "startedAt", "finishedAt", "bestEpoch", "epochs"}
        assert run["modelId"] == "yolov8n" and run["family"] == "ultralytics.detect"
        assert run["settings"] == {"family": "ultralytics.detect", "task": "detect"}
        for point in run["epochs"]:
            assert "planted" not in point  # _epoch_view keeps only the contract metric ids

    a, b = body["runs"]
    assert a["bestEpoch"] == 2 and len(a["epochs"]) == 2  # the document's epochs replace the row's
    assert b["bestEpoch"] is None and len(b["epochs"]) == 1  # the row's points, no best epoch
    assert a["startedAt"] == EARLY and a["finishedAt"] == EARLY
    assert b["startedAt"] == LATE


@pytest.mark.parametrize("run_ids", [
    ["train-a"],                                   # one id
    ["a", "b", "c", "d", "e", "f"],                 # six ids
    ["train-a", "train-a"],                          # a duplicate
    ["train a", "train-b"],                           # a bad character (space), beside a valid one
    ["train-a\n", "train-b"],                          # a trailing newline, beside a valid one
    ["x" * 65, "train-b"],                             # 65 characters, beside a valid one
])
def test_the_run_ids_must_be_two_to_five_distinct_well_formed_tokens(env, training, fake_container, run_ids):
    """422: one id, six ids, a duplicate, a bad character, a trailing newline and 65 characters are all refused.

    The format cases carry a valid second id, so the count passes and the format check is what refuses them.
    """
    client, container = env
    version = _ready(client)
    res = _compare(client, version["datasetId"], version["versionId"], run_ids)
    assert res.status_code == 422, res.text


def test_missing_foreign_and_not_entitled_runs_all_give_the_same_404(env, training, fake_container, monkeypatch):
    """404: missing, foreign live job, foreign deleted job and not entitled all answer one body (apart from the trace id)."""
    client, container = env
    version = _ready(client)
    ds, vid = version["datasetId"], version["versionId"]

    # A live job owned by another user, and a run of it.
    foreign = TrackingJob(
        job_id="job-foreign", video_file="v.mp4", output_dir="x", objects=[],
        status=TrackingJobStatus.COMPLETED, created_at=EARLY, updated_at=EARLY, user_id=USER_ID_BASE + 3,
    )
    container.job_repo.upsert(entities.job_to_entity(foreign))
    _own_run(training, "train-foreign", annotationJobId="job-foreign", versionId=vid)
    # A run of a job that is gone and that no dataset of the caller names.
    _own_run(training, "train-gone", annotationJobId="job-gone", versionId=vid)
    # A run of a model the account is not entitled to.
    _own_run(training, "train-licensed", versionId=vid)
    monkeypatch.setattr("occiplab_api.services.training_comparison.effective_tier", lambda mid: "licensed")

    bodies = []
    for run_ids in (
        ["train-missing", "train-a"],          # a missing run beside an own one
        ["train-foreign", "train-a"],          # a foreign live job beside an own one
        ["train-gone", "train-a"],             # a foreign deleted job beside an own one
        ["train-licensed", "train-a"],         # a not-entitled run beside an own one
    ):
        res = _compare(client, ds, vid, run_ids)
        assert res.status_code == 404, res.text
        body = res.json()
        assert body["status"] == 404 and body["code"] == "run.not_found"
        assert body["detail"] == "Training run not found."
        bodies.append({k: v for k, v in body.items() if k != "traceId"})
    assert all(body == bodies[0] for body in bodies)  # identical apart from the trace id


def test_a_foreign_run_gives_404_even_beside_an_own_run_that_would_give_409(env, training, fake_container):
    """404 wins over 409: a foreign run (unfinished or of another task) beside an own run that would 409, in both orders."""
    client, container = env
    version = _ready(client)
    ds, vid = version["datasetId"], version["versionId"]

    foreign = TrackingJob(
        job_id="job-foreign", video_file="v.mp4", output_dir="x", objects=[],
        status=TrackingJobStatus.COMPLETED, created_at=EARLY, updated_at=EARLY, user_id=USER_ID_BASE + 3,
    )
    container.job_repo.upsert(entities.job_to_entity(foreign))

    # An own run that would give 409 on its own: unfinished, and of another task.
    _own_run(training, "train-unfinished", versionId=vid, status="TRAINING")
    _own_run(training, "train-other-task", versionId=vid, settings={"family": "ultralytics.detect", "task": "segment"})
    # The foreign run, unfinished and of another task.
    _own_run(training, "train-foreign", annotationJobId="job-foreign", versionId=vid, status="TRAINING",
             settings={"family": "ultralytics.detect", "task": "segment"})

    for run_ids in (
        ["train-foreign", "train-unfinished"],
        ["train-unfinished", "train-foreign"],
        ["train-foreign", "train-other-task"],
        ["train-other-task", "train-foreign"],
    ):
        assert _compare(client, ds, vid, run_ids).status_code == 404


def test_a_foreign_dataset_and_a_version_of_another_dataset_are_404(env, training, fake_container):
    """404: a dataset of another user, and a version that belongs to another dataset."""
    client, container = env
    stolen = asyncio.run(container.services["datasets"].create(USER_ID_BASE + 7, "theirs", []))
    assert _compare(client, stolen["datasetId"], "dsv_x", ["train-a", "train-b"]).status_code == 404

    first = _ready(client)
    other = _ready(client, target={"newDataset": "other"})
    assert other["datasetId"] != first["datasetId"]
    assert _compare(client, first["datasetId"], other["versionId"], ["train-a", "train-b"]).status_code == 404


def test_the_409_cases(env, training, fake_container):
    """409: another version, another job, no version, unfinished and another task."""
    client, container = env
    version = _ready(client)
    ds, vid = version["datasetId"], version["versionId"]

    # A second job the caller owns, for the "another job" case.
    other_job = TrackingJob(
        job_id="job-other", video_file="v2.mp4", output_dir="x", objects=[],
        status=TrackingJobStatus.COMPLETED, created_at=EARLY, updated_at=EARLY, user_id=USER_ID_BASE,
    )
    container.job_repo.upsert(entities.job_to_entity(other_job))

    # The valid own run every case is paired with.
    _own_run(training, "train-ok", versionId=vid)

    cases = {
        "another version": {"versionId": "dsv_other"},
        "another job": {"annotationJobId": "job-other", "versionId": vid},
        "no version": {"versionId": None},
        "unfinished": {"status": "TRAINING"},
        "another task": {"settings": {"family": "ultralytics.detect", "task": "segment"}},
    }
    for name, fields in cases.items():
        run_id = f"train-bad-{name.replace(' ', '-')}"
        _own_run(training, run_id, **{"versionId": vid, **fields})
        res = _compare(client, ds, vid, ["train-ok", run_id])
        assert res.status_code == 409, f"{name}: {res.text}"


def test_a_deleted_job_is_200_for_the_owner_and_404_for_a_job_no_dataset_names(env, training, fake_container):
    """Job deleted, dataset kept: the owner gets 200; a run of a job no dataset of the caller names is a 404."""
    client, container = env
    version = _ready(client)
    ds, vid = version["datasetId"], version["versionId"]

    _own_run(training, "train-a", versionId=vid)
    _own_run(training, "train-b", started_at=LATE, versionId=vid)
    container.job_repo.delete(JOB)  # the job is gone; the caller's dataset still names it

    assert _compare(client, ds, vid, ["train-a", "train-b"]).status_code == 200

    # A run of a job that is gone and that no dataset of the caller names: 404.
    _own_run(training, "train-gone", annotationJobId="job-gone", versionId=vid)
    assert _compare(client, ds, vid, ["train-gone", "train-a"]).status_code == 404


def test_the_tier_rules(env, training, fake_container, monkeypatch):
    """A licensed model, a removed model without a family and a removed model with an unknown family are 404;
    a removed model with a free family is 200."""
    client, container = env
    version = _ready(client)
    ds, vid = version["datasetId"], version["versionId"]

    _own_run(training, "train-ok", versionId=vid)

    # A licensed model (the catalogue says so through the monkeypatched lookup) is a 404.
    monkeypatch.setattr("occiplab_api.services.training_comparison.effective_tier", lambda mid: "licensed")
    _own_run(training, "train-licensed", versionId=vid)
    assert _compare(client, ds, vid, ["train-ok", "train-licensed"]).status_code == 404
    monkeypatch.undo()

    # A removed model without settings.family counts as licensed: 404.
    _own_run(training, "train-nofamily", versionId=vid, modelId="removed-model", settings={})
    assert _compare(client, ds, vid, ["train-ok", "train-nofamily"]).status_code == 404

    # A removed model with an unknown family counts as licensed: 404.
    _own_run(training, "train-badfamily", versionId=vid, modelId="removed-model", settings={"family": "no-such-family"})
    assert _compare(client, ds, vid, ["train-ok", "train-badfamily"]).status_code == 404

    # A removed model with a free family is entitled: 200.
    _own_run(training, "train-freefamily", versionId=vid, modelId="removed-model", settings={"family": "ultralytics.detect"})
    assert _compare(client, ds, vid, ["train-ok", "train-freefamily"]).status_code == 200


def test_no_result_document_is_read_on_any_refusal(env, training, fake_container, monkeypatch):
    """A blob-read spy: no 404, 409 or 422 reads a result document; a 200 of a listed run does."""
    client, container = env
    version = _ready(client)
    ds, vid = version["datasetId"], version["versionId"]

    foreign = TrackingJob(
        job_id="job-foreign", video_file="v.mp4", output_dir="x", objects=[],
        status=TrackingJobStatus.COMPLETED, created_at=EARLY, updated_at=EARLY, user_id=USER_ID_BASE + 3,
    )
    container.job_repo.upsert(entities.job_to_entity(foreign))
    _own_run(training, "train-ok", versionId=vid, resultDocuments=["metrics-series"])
    _own_run(training, "train-ok2", started_at=LATE, versionId=vid)
    _own_run(training, "train-unfinished", versionId=vid, status="TRAINING")
    _own_run(training, "train-foreign", annotationJobId="job-foreign", versionId=vid)
    _own_run(training, "train-other-version", versionId="dsv_other")
    points = [epoch_point(1, {"trainBoxLoss": 0.9, "map5095": 0.3})]
    _store_document(container, "train-ok", "metrics-series", metrics_series_document(points, {}, best_epoch=1))

    reads: list[str] = []
    original_get_size = container.blob_client.get_size
    original_download = container.blob_client.download_bytes

    def spy_get_size(cont, key):
        reads.append(f"size:{key}")
        return original_get_size(cont, key)

    def spy_download(cont, key):
        reads.append(f"download:{key}")
        return original_download(cont, key)

    monkeypatch.setattr(container.blob_client, "get_size", spy_get_size)
    monkeypatch.setattr(container.blob_client, "download_bytes", spy_download)

    assert _compare(client, ds, vid, ["train-only-one"]).status_code == 422
    assert _compare(client, ds, vid, ["train-missing", "train-ok"]).status_code == 404
    assert _compare(client, ds, vid, ["train-foreign", "train-ok"]).status_code == 404
    assert _compare(client, ds, vid, ["train-unfinished", "train-ok"]).status_code == 409
    assert _compare(client, ds, vid, ["train-other-version", "train-ok"]).status_code == 409
    assert reads == []  # no refusal reads a document

    # The spy works: a 200 of a run that lists the document reads it.
    assert _compare(client, ds, vid, ["train-ok", "train-ok2"]).status_code == 200
    assert reads, "the successful comparison read the metrics-series document"


def test_the_opened_audit_is_once_per_selection_and_window(env, training, fake_container, caplog, monkeypatch):
    """The same selection in another order within the window writes one line; another selection writes another;
    after the window passes, a repeat writes one more."""
    client, container = env
    version = _ready(client)
    ds, vid = version["datasetId"], version["versionId"]
    _own_run(training, "train-a", versionId=vid)
    _own_run(training, "train-b", started_at=LATE, versionId=vid)
    _own_run(training, "train-c", started_at=LATE, versionId=vid)

    clock = [1000.0]
    monkeypatch.setattr(comparison, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    with caplog.at_level(logging.INFO, logger="occiplab.audit"):
        assert _compare(client, ds, vid, ["train-a", "train-b"]).status_code == 200
        assert _compare(client, ds, vid, ["train-b", "train-a"]).status_code == 200  # the same selection, another order
        assert len(_audit_lines(caplog, "training_comparison.opened")) == 1
        (line,) = _audit_lines(caplog, "training_comparison.opened")
        assert line.audit_fields == {"user": str(USER_ID_BASE), "dataset": ds, "version": vid, "task": "detect", "runs": 2}
        assert _compare(client, ds, vid, ["train-a", "train-b", "train-c"]).status_code == 200
        assert len(_audit_lines(caplog, "training_comparison.opened")) == 2  # another selection is another window key
        clock[0] += comparison.OPENED_AUDIT_WINDOW + 1  # the window has passed
        assert _compare(client, ds, vid, ["train-a", "train-b"]).status_code == 200
        assert len(_audit_lines(caplog, "training_comparison.opened")) == 3  # a new window audits again


def test_refusals_write_no_comparison_audit(env, training, fake_container, caplog):
    """422, 404 and 409 refusals write no ``training_comparison.opened`` line (a 404 may carry an access.denied)."""
    client, container = env
    version = _ready(client)
    ds, vid = version["datasetId"], version["versionId"]
    _own_run(training, "train-a", versionId=vid)
    _own_run(training, "train-b", started_at=LATE, versionId=vid, status="TRAINING")  # unfinished -> 409

    with caplog.at_level(logging.INFO, logger="occiplab.audit"):
        assert _compare(client, ds, vid, ["train-a"]).status_code == 422
        assert _compare(client, ds, vid, ["train-missing", "train-a"]).status_code == 404
        assert _compare(client, ds, vid, ["train-a", "train-b"]).status_code == 409
        assert not _audit_lines(caplog, "training_comparison.opened")


def test_a_replayed_completion_writes_exactly_one_completed_line(env, training, fake_container, caplog):
    """A run's completion is audited once: a replayed completion (the repair pass, the run listener) writes no second line."""
    _own_run(training, "train-a", status="TRAINING")
    record = RunRecord(job_id=JOB, attempt_id="train-a", kind=JobKind.TRAINING_RUN, user_id=USER_ID_BASE,
                       result={"metrics_final": {"map5095": 0.4}})
    with caplog.at_level(logging.INFO, logger="occiplab.audit"):
        asyncio.run(training._on_run_completed(record))
        asyncio.run(training._on_run_completed(record))  # a replay writes no second line
        completed = _audit_lines(caplog, "training_run.completed")
        assert len(completed) == 1
        assert completed[0].audit_fields["run"] == "train-a"
        assert completed[0].audit_fields["user"] == str(USER_ID_BASE)  # the run's owner, as the service resolves it
        assert completed[0].audit_fields["task"] == "detect"
        assert completed[0].audit_fields["family"] == "ultralytics.detect"


def test_a_replayed_completion_after_a_restart_writes_no_second_line(env, training, fake_container, caplog):
    """After an API restart the working set is empty: the stored COMPLETED status must still stop a second line."""
    _own_run(training, "train-a", status="COMPLETED")
    training._runs.clear()
    training._loaded = False
    record = RunRecord(job_id=JOB, attempt_id="train-a", kind=JobKind.TRAINING_RUN, user_id=USER_ID_BASE,
                       result={"metrics": [{"epoch": 1}], "metrics_final": {"map5095": 0.4}})
    with caplog.at_level(logging.INFO, logger="occiplab.audit"):
        asyncio.run(training._on_run_completed(record))
        assert _audit_lines(caplog, "training_run.completed") == []


def test_an_exploding_audit_does_not_fail_the_request_or_completion(env, training, fake_container, monkeypatch):
    """An audit that raises never fails the comparison request nor the run completion."""
    client, container = env
    version = _ready(client)
    ds, vid = version["datasetId"], version["versionId"]
    _own_run(training, "train-a", versionId=vid)
    _own_run(training, "train-b", started_at=LATE, versionId=vid)

    def boom(*args, **kwargs):
        raise RuntimeError("audit exploded")

    monkeypatch.setattr(comparison, "audit", boom)
    assert _compare(client, ds, vid, ["train-a", "train-b"]).status_code == 200

    monkeypatch.setattr("occiplab_api.services.training_service.audit", boom)
    record = RunRecord(job_id=JOB, attempt_id="train-audit", kind=JobKind.TRAINING_RUN, user_id=USER_ID_BASE,
                       result={"metrics_final": {"map5095": 0.4}})
    asyncio.run(training._on_run_completed(record))
    assert training._runs["train-audit"]["status"] == "COMPLETED"