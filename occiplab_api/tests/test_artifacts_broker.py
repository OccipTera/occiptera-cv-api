"""The artifact broker routes: what a run may read, write, list and delete, and the
signed links it is given.

The scope is the run's workload descriptor evaluated over its request document
(never the worker's call), so the tests drive it through the routes with real
machine runs: every offloadable kind gets links for the names its descriptor
allows and is refused everything else, hostile names are refused, and a changed
descriptor changes the answer with no code change in the broker.
"""

from __future__ import annotations

import asyncio
import dataclasses
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cvf_core.domain import workloads as core_workloads
from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from cvf_core.domain.workloads import parse_workloads
from cvf_core.queue.messages import JobKind
from occiplab_api.api.internal.artifacts import router as artifacts_router
from occiplab_api.api.internal.worker import router as worker_router
from occiplab_api.compute.placement import Placement
from occiplab_api.compute.run_token import mint_run_token
from occiplab_api.storage import entities
from occiplab_api.tests.test_connector_fixtures import SIGNING_KEY, build_env

ROOT = Path(__file__).resolve().parents[2]
POOL = "PL01TESTPOOL00000000000000000"
CONNECTOR = "AG01TESTCONNECTOR000000000000"
USER = 1000
JOB = "1001"
OTHER_JOB = "9001"
TRACKING_REQUEST = {"video_key": "1001/clip.mp4", "objects": [1, 2]}

JWT_SHAPE = re.compile(r"eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")


@pytest.fixture()
def env(tmp_path):
    app, container, fakes = build_env(tmp_path)
    app.include_router(worker_router)
    app.include_router(artifacts_router)
    with TestClient(app) as client:
        yield client, container, fakes


def _start(container, kind: JobKind, request: dict, job: str = JOB, pool: str = POOL):
    return asyncio.run(
        container.services["runs"].start_run(
            job, kind, USER, request, placement=Placement(type="machine", pool_id=pool, machine_id=""),
        )
    )


def _claim(container, run, connector_id: str = CONNECTOR):
    return asyncio.run(
        container.services["runs"].claim_for_connector(
            run.job_id, run.attempt_id, connector_id=connector_id, pool_id=run.pool_id,
        )
    )


def _token(run, connector_id: str = CONNECTOR, lifetime_seconds: int = 300) -> str:
    return mint_run_token(
        SIGNING_KEY, connector_id=connector_id, job_id=run.job_id, attempt_id=run.attempt_id,
        try_number=run.dequeue_count, kind=run.kind.value, lifetime_seconds=lifetime_seconds,
    )


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def _secret_headers(container) -> dict:
    secret = "s" * 40
    container.settings = dataclasses.replace(container.settings, worker_shared_secret=secret)
    return {"Authorization": f"Bearer {secret}"}


def _url(container, run, action: str) -> str:
    return f"/internal/v1/worker/jobs/{run.job_id}/attempts/{run.attempt_id}/artifacts:{action}"


def _add_job(container, job_id: str, user_id: int) -> None:
    container.job_repo.upsert(entities.job_to_entity(TrackingJob(
        job_id=job_id, video_file="clip.mp4", output_dir=f"blob://d/{job_id}/", objects=[],
        status=TrackingJobStatus.COMPLETED, created_at="2026-11-14T00:00:00+00:00",
        updated_at="2026-11-14T00:00:00+00:00", user_id=user_id,
    )))


def _seed(container, run, names: dict[str, list[str]]) -> None:
    """Upload blobs per logical container name (the run's own job's files)."""
    blob = container.blob_client
    settings = container.settings.blob
    mapping = {
        "videos": settings.video_container,
        "datasets": settings.dataset_container,
        "dataset-versions": settings.dataset_version_container,
        "training": settings.training_container,
        "requests": "job-requests",
    }
    for logical, keys in names.items():
        for key in keys:
            blob.upload_bytes(b"x", mapping[logical], key)


# -- scope: every offloadable kind, inside and outside its descriptor --------

def test_every_offloadable_kind_gets_links_for_its_descriptor_names_and_nothing_else(env):
    client, container, fakes = env
    blob = fakes["blob"]
    settings = container.settings.blob
    _add_job(container, JOB, USER)

    # tracking: reads its video and its job's dataset; writes its job's dataset.
    run = _start(container, JobKind.TRACKING_RUN, TRACKING_REQUEST)
    _claim(container, run)
    _seed(container, run, {
        "videos": ["1001/clip.mp4", "1001/other.mp4"],
        "datasets": ["1001/masks/000001_obj1.png", "1001/other.txt"],
    })
    token = _token(asyncio.run(container.services["runs"].get(JOB, run.attempt_id)))
    res = client.post(_url(container, run, "read"), json={"container": "videos", "names": ["1001/clip.mp4"]}, headers=_auth(token))
    assert res.status_code == 200, res.text
    links = res.json()["links"]
    assert set(links) == {"1001/clip.mp4"}
    # The link is rehosted onto the connector-facing blob address; the path names the real container and blob.
    from urllib.parse import urlsplit

    assert urlsplit(links["1001/clip.mp4"]).path == f"/{settings.video_container}/1001/clip.mp4"
    # A second video of the same job is outside the descriptor (only {video_key}).
    res = client.post(_url(container, run, "read"), json={"container": "videos", "names": ["1001/other.mp4"]}, headers=_auth(token))
    assert res.status_code == 403 and res.json()["code"] == "worker.artifact_scope"
    # The dataset prefix is fully readable and writable.
    res = client.post(_url(container, run, "read"), json={"container": "datasets", "names": ["1001/masks/000001_obj1.png", "1001/other.txt"]}, headers=_auth(token))
    assert res.status_code == 200
    res = client.post(_url(container, run, "write"), json={"container": "datasets", "names": ["1001/masks/000002_obj1.png"]}, headers=_auth(token))
    assert res.status_code == 200
    # A write into the videos container is refused (the descriptor grants no write there).
    res = client.post(_url(container, run, "write"), json={"container": "videos", "names": ["1001/clip.mp4"]}, headers=_auth(token))
    assert res.status_code == 403 and res.json()["code"] == "worker.artifact_scope"
    # A read into the training container is refused.
    res = client.post(_url(container, run, "read"), json={"container": "training", "names": ["1001/x.pt"]}, headers=_auth(token))
    assert res.status_code == 403

    # reanchor: works on dataset_job_id, not on its own job id.
    _add_job(container, "2002", USER)
    reanchor = _start(container, JobKind.REANCHOR_RUN, {"video_key": "1001/clip.mp4", "dataset_job_id": "1001"}, job="2002")
    _claim(container, reanchor)
    _seed(container, reanchor, {"videos": ["1001/clip.mp4"], "datasets": ["1001/masks/000001_obj1.png", "2002/masks/000001_obj1.png"]})
    token = _token(asyncio.run(container.services["runs"].get("2002", reanchor.attempt_id)))
    res = client.post(_url(container, reanchor, "read"), json={"container": "datasets", "names": ["1001/masks/000001_obj1.png"]}, headers=_auth(token))
    assert res.status_code == 200, res.text
    res = client.post(_url(container, reanchor, "read"), json={"container": "videos", "names": ["1001/clip.mp4"]}, headers=_auth(token))
    assert res.status_code == 200
    res = client.post(_url(container, reanchor, "write"), json={"container": "datasets", "names": ["1001/masks/000002_obj1.png"]}, headers=_auth(token))
    assert res.status_code == 200
    # Its own job's dataset (2002/) is not the re-anchor's: refused.
    res = client.post(_url(container, reanchor, "read"), json={"container": "datasets", "names": ["2002/masks/000001_obj1.png"]}, headers=_auth(token))
    assert res.status_code == 403

    # training with a published version: only objects.json, split.json and labels/ under the version prefix.
    version_prefix = "1001/dsv_00000000007a/"
    training = _start(container, JobKind.TRAINING_RUN, {
        "version_prefix": version_prefix, "dataset_job_id": "1001", "source_video": {"key": "1001/clip.mp4"},
    })
    _claim(container, training)
    _seed(container, training, {
        "dataset-versions": [f"{version_prefix}objects.json", f"{version_prefix}split.json",
                             f"{version_prefix}labels/000001_obj1.txt", f"{version_prefix}extra.bin"],
        "videos": ["1001/clip.mp4"],
    })
    token = _token(asyncio.run(container.services["runs"].get(JOB, training.attempt_id)))
    res = client.post(_url(container, training, "read"), json={
        "container": "dataset-versions",
        "names": [f"{version_prefix}objects.json", f"{version_prefix}split.json", f"{version_prefix}labels/000001_obj1.txt"],
    }, headers=_auth(token))
    assert res.status_code == 200, res.text
    # The draft is not readable while a version is named.
    res = client.post(_url(container, training, "read"), json={"container": "datasets", "names": ["1001/masks/000001_obj1.png"]}, headers=_auth(token))
    assert res.status_code == 403
    # A file outside the allowlist under the version prefix is refused.
    res = client.post(_url(container, training, "read"), json={"container": "dataset-versions", "names": [f"{version_prefix}extra.bin"]}, headers=_auth(token))
    assert res.status_code == 403
    # The source video is readable; the run writes only its own training folder.
    res = client.post(_url(container, training, "read"), json={"container": "videos", "names": ["1001/clip.mp4"]}, headers=_auth(token))
    assert res.status_code == 200
    res = client.post(_url(container, training, "write"), json={"container": "training", "names": [f"{training.attempt_id}/weights.pt"]}, headers=_auth(token))
    assert res.status_code == 200
    res = client.post(_url(container, training, "write"), json={"container": "training", "names": ["other-run/weights.pt"]}, headers=_auth(token))
    assert res.status_code == 403

    # training without a version: the draft dataset is readable instead.
    _add_job(container, "3003", USER)
    draft = _start(container, JobKind.TRAINING_RUN, {
        "dataset_job_id": "1001", "source_video": {"key": "1001/clip.mp4"},
    }, job="3003")
    _claim(container, draft)
    _seed(container, draft, {"datasets": ["1001/masks/000001_obj1.png"]})
    token = _token(asyncio.run(container.services["runs"].get("3003", draft.attempt_id)))
    res = client.post(_url(container, draft, "read"), json={"container": "datasets", "names": ["1001/masks/000001_obj1.png"]}, headers=_auth(token))
    assert res.status_code == 200, res.text
    res = client.post(_url(container, draft, "read"), json={"container": "dataset-versions", "names": ["1001/dsv_00000000007a/objects.json"]}, headers=_auth(token))
    assert res.status_code == 403

    # the canary: no reads at all, writes only under its own requests prefix.
    selftest = _start(container, JobKind.COMPUTE_SELFTEST, {})
    _claim(container, selftest)
    token = _token(asyncio.run(container.services["runs"].get(JOB, selftest.attempt_id)))
    res = client.post(_url(container, selftest, "write"), json={"container": "requests", "names": [f"selftest/{selftest.attempt_id}/out.json"]}, headers=_auth(token))
    assert res.status_code == 200, res.text
    res = client.post(_url(container, selftest, "read"), json={"container": "requests", "names": [f"selftest/{selftest.attempt_id}/out.json"]}, headers=_auth(token))
    assert res.status_code == 403
    res = client.post(_url(container, selftest, "write"), json={"container": "requests", "names": ["selftest/other-run/out.json"]}, headers=_auth(token))
    assert res.status_code == 403


def test_a_machine_training_run_writes_only_its_own_predictions_prefix(env):
    """The training write scope is the run's own {run_id}/ prefix: the sample prediction images
    land under it, and nothing else is writable (another run's prefix, the datasets container)."""
    client, container, _ = env
    _add_job(container, JOB, USER)
    run = _start(container, JobKind.TRAINING_RUN, {
        "version_prefix": "1001/dsv_00000000007a/", "dataset_job_id": "1001", "source_video": {"key": "1001/clip.mp4"},
    })
    _claim(container, run)
    token = _token(asyncio.run(container.services["runs"].get(JOB, run.attempt_id)))
    res = client.post(_url(container, run, "write"), json={
        "container": "training", "names": [f"{run.attempt_id}/results/predictions/1.jpg"],
    }, headers=_auth(token))
    assert res.status_code == 200, res.text
    res = client.post(_url(container, run, "write"), json={
        "container": "training", "names": ["other-run/results/predictions/1.jpg"],
    }, headers=_auth(token))
    assert res.status_code == 403 and res.json()["code"] == "worker.artifact_scope"
    res = client.post(_url(container, run, "write"), json={
        "container": "datasets", "names": [f"{run.attempt_id}/results/predictions/1.jpg"],
    }, headers=_auth(token))
    assert res.status_code == 403 and res.json()["code"] == "worker.artifact_scope"


# -- hostile names and bad requests ------------------------------------------

def test_hostile_names_and_bad_requests_are_refused_without_echoing_the_name(env, caplog):
    import logging

    client, container, _ = env
    run = _start(container, JobKind.TRACKING_RUN, TRACKING_REQUEST)
    _claim(container, run)
    _add_job(container, JOB, USER)
    _seed(container, run, {"datasets": ["1001/a.png"]})
    token = _token(asyncio.run(container.services["runs"].get(JOB, run.attempt_id)))

    hostile = [
        ["1001/../2002/a.png"],       # traversal
        ["/1001/a.png"],              # leading slash
        ["1001\\a.png"],              # backslash
        ["x" * 1025],                 # over the name limit
        ["1001/\x00a.png"],           # NUL
    ]
    for names in hostile:
        res = client.post(_url(container, run, "read"), json={"container": "datasets", "names": names}, headers=_auth(token))
        assert res.status_code == 403, (names, res.text)
        assert res.json()["code"] == "worker.artifact_scope"
        # The answer never names the blob the worker asked for.
        assert "x" * 1025 not in res.text
    # An empty list is a validation error, not a scope answer.
    res = client.post(_url(container, run, "read"), json={"container": "datasets", "names": []}, headers=_auth(token))
    assert res.status_code == 422
    # 501 names is a validation error (the body cap), not a scope answer.
    res = client.post(_url(container, run, "read"), json={"container": "datasets", "names": [f"1001/{i}.png" for i in range(501)]}, headers=_auth(token))
    assert res.status_code == 422
    # An unknown container is a scope refusal.
    res = client.post(_url(container, run, "read"), json={"container": "no-such-container", "names": ["1001/a.png"]}, headers=_auth(token))
    assert res.status_code == 403 and res.json()["code"] == "worker.artifact_scope"
    # An unknown field in the body is a validation error.
    res = client.post(_url(container, run, "read"), json={"container": "datasets", "names": ["1001/a.png"], "extra": 1}, headers=_auth(token))
    assert res.status_code == 422
    # A scope refusal logs nothing that names the blob (a write into videos is outside the tracking scope).
    with caplog.at_level(logging.DEBUG):
        res = client.post(_url(container, run, "write"), json={"container": "videos", "names": ["1001/secret-name.mp4"]}, headers=_auth(token))
    assert res.status_code == 403
    assert "secret-name.mp4" not in "\n".join(r.getMessage() for r in caplog.records)


def test_a_name_in_another_users_job_is_refused(env):
    client, container, _ = env
    run = _start(container, JobKind.TRACKING_RUN, TRACKING_REQUEST)
    _claim(container, run)
    _add_job(container, JOB, USER)
    _add_job(container, OTHER_JOB, 2000)  # another user's job
    _seed(container, run, {"datasets": [f"{OTHER_JOB}/a.png"]})
    token = _token(asyncio.run(container.services["runs"].get(JOB, run.attempt_id)))
    res = client.post(_url(container, run, "read"), json={"container": "datasets", "names": [f"{OTHER_JOB}/a.png"]}, headers=_auth(token))
    assert res.status_code == 403 and res.json()["code"] == "worker.artifact_scope"
    # The same for a re-anchor whose dataset_job_id points at another user's job.
    reanchor = _start(container, JobKind.REANCHOR_RUN, {"video_key": "1001/clip.mp4", "dataset_job_id": OTHER_JOB}, job="2002")
    _claim(container, reanchor)
    _add_job(container, "2002", USER)
    _seed(container, reanchor, {"datasets": [f"{OTHER_JOB}/a.png"]})
    token = _token(asyncio.run(container.services["runs"].get("2002", reanchor.attempt_id)))
    res = client.post(_url(container, reanchor, "read"), json={"container": "datasets", "names": [f"{OTHER_JOB}/a.png"]}, headers=_auth(token))
    assert res.status_code == 403 and res.json()["code"] == "worker.artifact_scope"


# -- run token rules on the broker routes ------------------------------------

def test_a_token_of_another_attempt_or_an_earlier_try_is_refused_and_an_expired_one_is_a_401(env):
    client, container, _ = env
    run_a = _start(container, JobKind.TRACKING_RUN, TRACKING_REQUEST, job="1001")
    run_b = _start(container, JobKind.TRACKING_RUN, TRACKING_REQUEST, job="1002")
    _add_job(container, "1002", USER)
    _claim(container, run_a)
    _claim(container, run_b)
    token_a = _token(asyncio.run(container.services["runs"].get("1001", run_a.attempt_id)))
    # Attempt A's token on attempt B's path: 403 run token scope.
    res = client.post(_url(container, run_b, "read"), json={"container": "videos", "names": ["1002/clip.mp4"]}, headers=_auth(token_a))
    assert res.status_code == 403 and res.json()["code"] == "worker.run_token_scope"
    # A token of an earlier try of the same attempt: 403.
    runs = container.services["runs"]
    stale = _token(asyncio.run(runs.get(JOB, run_a.attempt_id)))
    asyncio.run(runs.fail(JOB, run_a.attempt_id, f"connector:{CONNECTOR}", safe_message="crashed", retryable=True))
    asyncio.run(runs.reconcile())
    asyncio.run(runs.claim_for_connector(JOB, run_a.attempt_id, connector_id=CONNECTOR, pool_id=POOL))
    res = client.post(_url(container, run_a, "read"), json={"container": "videos", "names": ["1001/clip.mp4"]}, headers=_auth(stale))
    assert res.status_code == 403 and res.json()["code"] == "worker.run_token_scope"
    # An expired token: 401.
    expired = mint_run_token(
        SIGNING_KEY, connector_id=CONNECTOR, job_id=run_a.job_id, attempt_id=run_a.attempt_id,
        try_number=2, kind=run_a.kind.value, lifetime_seconds=-60,
    )
    res = client.post(_url(container, run_a, "read"), json={"container": "videos", "names": ["1001/clip.mp4"]}, headers=_auth(expired))
    assert res.status_code == 401


def test_the_shared_secret_path_reaches_the_broker_routes(env):
    client, container, _ = env
    run = _start(container, JobKind.TRACKING_RUN, TRACKING_REQUEST)
    _claim(container, run)
    _add_job(container, JOB, USER)
    _seed(container, run, {"videos": ["1001/clip.mp4"]})
    headers = _secret_headers(container)
    # No run token: the run must be in flight for the non-token caller.
    asyncio.run(container.services["runs"].heartbeat(JOB, run.attempt_id, f"connector:{CONNECTOR}"))
    res = client.post(_url(container, run, "read"), json={"container": "videos", "names": ["1001/clip.mp4"]}, headers=headers)
    assert res.status_code == 200, res.text
    assert set(res.json()["links"]) == {"1001/clip.mp4"}
    res = client.post(_url(container, run, "list"), json={"container": "videos", "prefix": "1001/"}, headers=headers)
    assert res.status_code == 200
    # A QUEUED run's request is not for a non-token caller (409).
    queued = _start(container, JobKind.TRACKING_RUN, TRACKING_REQUEST, job="1003")
    _add_job(container, "1003", USER)
    res = client.get(f"/internal/v1/worker/jobs/1003/attempts/{queued.attempt_id}/request", headers=headers)
    assert res.status_code == 409


# -- delete and list ----------------------------------------------------------

def test_delete_removes_only_names_the_run_may_write_and_list_never_returns_unreadable_names(env):
    client, container, fakes = env
    blob = fakes["blob"]
    run = _start(container, JobKind.TRACKING_RUN, TRACKING_REQUEST)
    _claim(container, run)
    _add_job(container, JOB, USER)
    _add_job(container, OTHER_JOB, 2000)
    _seed(container, run, {"datasets": ["1001/keep.png", "1001/gone.png", f"{OTHER_JOB}/theirs.png"]})
    token = _token(asyncio.run(container.services["runs"].get(JOB, run.attempt_id)))

    # A delete of a name the run may not write is refused whole (nothing is deleted).
    res = client.post(_url(container, run, "delete"), json={"container": "datasets", "names": [f"{OTHER_JOB}/theirs.png"]}, headers=_auth(token))
    assert res.status_code == 403 and res.json()["code"] == "worker.artifact_scope"
    assert blob.exists(container.settings.blob.dataset_container, f"{OTHER_JOB}/theirs.png")
    # A delete of its own names removes them; a missing blob is not an error.
    res = client.post(_url(container, run, "delete"), json={"container": "datasets", "names": ["1001/gone.png", "1001/never-existed.png"]}, headers=_auth(token))
    assert res.status_code == 200
    assert res.json() == {"deleted": 1}
    assert not blob.exists(container.settings.blob.dataset_container, "1001/gone.png")
    assert blob.exists(container.settings.blob.dataset_container, "1001/keep.png")

    # A listing returns only the names the run may read: the other user's job is invisible.
    res = client.post(_url(container, run, "list"), json={"container": "datasets", "prefix": "1001/"}, headers=_auth(token))
    assert res.status_code == 200, res.text
    body = res.json()
    assert [item["name"] for item in body["items"]] == ["1001/keep.png"]
    assert body["next"] is None
    for item in body["items"]:
        assert item["size"] >= 0 and item["lastModified"]
    # A listing under the other user's job prefix is refused outright.
    res = client.post(_url(container, run, "list"), json={"container": "datasets", "prefix": f"{OTHER_JOB}/"}, headers=_auth(token))
    assert res.status_code == 403 and res.json()["code"] == "worker.artifact_scope"


def test_list_pages_at_five_thousand_with_the_last_name_as_cursor(env):
    client, container, fakes = env
    blob = fakes["blob"]
    run = _start(container, JobKind.TRACKING_RUN, TRACKING_REQUEST)
    _claim(container, run)
    _add_job(container, JOB, USER)
    for i in range(5002):
        blob.upload_bytes(b"x", container.settings.blob.dataset_container, f"1001/f{i:05d}.png")
    token = _token(asyncio.run(container.services["runs"].get(JOB, run.attempt_id)))
    res = client.post(_url(container, run, "list"), json={"container": "datasets", "prefix": "1001/"}, headers=_auth(token))
    assert res.status_code == 200, res.text
    first = res.json()
    assert len(first["items"]) == 5000
    assert first["next"] == "1001/f04999.png"
    res = client.post(_url(container, run, "list"), json={"container": "datasets", "prefix": "1001/", "cursor": first["next"]}, headers=_auth(token))
    second = res.json()
    assert [item["name"] for item in second["items"]] == ["1001/f05000.png", "1001/f05001.png"]
    assert second["next"] is None


# -- the link cap, the run row and the logs -----------------------------------

def test_more_than_the_cap_of_links_for_one_run_is_a_429(env, monkeypatch):
    client, container, _ = env
    run = _start(container, JobKind.TRACKING_RUN, TRACKING_REQUEST)
    _claim(container, run)
    _add_job(container, JOB, USER)
    _seed(container, run, {"datasets": [f"1001/{i}.png" for i in range(6)]})
    token = _token(asyncio.run(container.services["runs"].get(JOB, run.attempt_id)))
    # A low cap so the test does not sign twenty thousand links.
    issuer = container.services["artifact_links"]
    monkeypatch.setattr(issuer, "_max", 5)
    res = client.post(_url(container, run, "write"), json={"container": "datasets", "names": [f"1001/{i}.png" for i in range(3)]}, headers=_auth(token))
    assert res.status_code == 200
    res = client.post(_url(container, run, "write"), json={"container": "datasets", "names": [f"1001/{i}.png" for i in range(3, 6)]}, headers=_auth(token))
    assert res.status_code == 429
    assert res.json()["detail"] == "Too many links for this run."
    assert res.json()["code"] == "limit.reached"


def test_links_expire_in_about_thirty_minutes_and_never_appear_in_logs(env, caplog):
    import logging
    from datetime import datetime, timezone

    client, container, _ = env
    run = _start(container, JobKind.TRACKING_RUN, TRACKING_REQUEST)
    _claim(container, run)
    _add_job(container, JOB, USER)
    _seed(container, run, {"videos": ["1001/clip.mp4"]})
    token = _token(asyncio.run(container.services["runs"].get(JOB, run.attempt_id)))
    with caplog.at_level(logging.DEBUG):
        res = client.post(_url(container, run, "read"), json={"container": "videos", "names": ["1001/clip.mp4"]}, headers=_auth(token))
    assert res.status_code == 200
    body = res.json()
    expires = datetime.fromisoformat(body["expiresAt"])
    delta = (expires - datetime.now(timezone.utc)).total_seconds()
    assert 30 * 60 - 60 < delta <= 30 * 60
    # No signed link (query string) in any log line.
    everything = "\n".join(r.getMessage() for r in caplog.records)
    assert "sig=" not in everything
    assert "fake://blob" not in everything


def test_signing_links_does_not_touch_the_run_row(env):
    client, container, fakes = env
    run = _start(container, JobKind.TRACKING_RUN, TRACKING_REQUEST)
    _claim(container, run)
    _add_job(container, JOB, USER)
    _seed(container, run, {"datasets": [f"1001/{i}.png" for i in range(10)]})
    token = _token(asyncio.run(container.services["runs"].get(JOB, run.attempt_id)))
    before = asyncio.run(container.services["runs"].get(JOB, run.attempt_id))
    for i in range(10):
        res = client.post(_url(container, run, "read"), json={"container": "datasets", "names": [f"1001/{i}.png"]}, headers=_auth(token))
        assert res.status_code == 200
    after = asyncio.run(container.services["runs"].get(JOB, run.attempt_id))
    assert after.etag == before.etag
    assert after.dequeue_count == before.dequeue_count
    assert after.state is before.state


# -- the request route ---------------------------------------------------------

def test_the_request_route_returns_the_request_without_changing_the_run(env):
    client, container, _ = env
    run = _start(container, JobKind.TRACKING_RUN, TRACKING_REQUEST)
    _claim(container, run)
    _add_job(container, JOB, USER)
    token = _token(asyncio.run(container.services["runs"].get(JOB, run.attempt_id)))
    before = asyncio.run(container.services["runs"].get(JOB, run.attempt_id))
    res = client.get(f"/internal/v1/worker/jobs/{JOB}/attempts/{run.attempt_id}/request", headers=_auth(token))
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["request"] == TRACKING_REQUEST
    assert body["run"]["state"] == "STARTING"
    assert body["leaseSeconds"] > 0 and body["heartbeatSeconds"] > 0
    # The answer carries no run token.
    assert "runToken" not in body and "run_token" not in body
    after = asyncio.run(container.services["runs"].get(JOB, run.attempt_id))
    assert after.etag == before.etag
    assert after.state is before.state
    assert after.dequeue_count == before.dequeue_count


def test_the_request_route_is_a_404_for_a_missing_run_and_a_409_for_a_terminal_one(env):
    client, container, _ = env
    headers = _secret_headers(container)
    res = client.get("/internal/v1/worker/jobs/4004/attempts/nope/request", headers=headers)
    assert res.status_code == 404
    run = _start(container, JobKind.TRACKING_RUN, TRACKING_REQUEST)
    _claim(container, run)
    runs = container.services["runs"]
    asyncio.run(runs.heartbeat(JOB, run.attempt_id, f"connector:{CONNECTOR}"))
    asyncio.run(runs.complete(JOB, run.attempt_id, f"connector:{CONNECTOR}", {}))
    res = client.get(f"/internal/v1/worker/jobs/{JOB}/attempts/{run.attempt_id}/request", headers=headers)
    assert res.status_code == 409


# -- the broker stays kind-generic ---------------------------------------------

def test_a_changed_descriptor_changes_the_scope_with_no_code_change(env, monkeypatch):
    client, container, _ = env
    # A made-up extra grant for an existing kind, parsed through core's validator.
    text = core_workloads.WORKLOADS_PATH.read_text(encoding="utf-8")
    patched = parse_workloads(text.replace(
        "        - { container: videos, blob: \"{video_key}\" }\n        - { container: datasets, prefix: \"{job_id}/\" }\n      write:",
        "        - { container: videos, blob: \"{video_key}\" }\n        - { container: datasets, prefix: \"{job_id}/\" }\n"
        "        - { container: training, prefix: \"open/\" }\n      write:",
    ))
    monkeypatch.setattr(core_workloads, "load_workloads", lambda: patched)
    run = _start(container, JobKind.TRACKING_RUN, TRACKING_REQUEST)
    _claim(container, run)
    _add_job(container, JOB, USER)
    _seed(container, run, {"training": ["open/notes.txt"]})
    token = _token(asyncio.run(container.services["runs"].get(JOB, run.attempt_id)))
    # The grant the declaration now carries works.
    res = client.post(_url(container, run, "read"), json={"container": "training", "names": ["open/notes.txt"]}, headers=_auth(token))
    assert res.status_code == 200, res.text
    # And the broker still refuses what the declaration does not carry.
    res = client.post(_url(container, run, "read"), json={"container": "training", "names": ["closed/notes.txt"]}, headers=_auth(token))
    assert res.status_code == 403


def test_no_artifacts_module_names_a_specific_kind():
    """The broker routes stay kind-generic: a new offloadable kind is a descriptor change, not a code change."""
    kind_strings = [kind.value for kind in JobKind]
    pattern = re.compile("|".join(re.escape(s) for s in kind_strings))
    offenders = []
    path = ROOT / "occiplab_api" / "api" / "internal" / "artifacts.py"
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if pattern.search(line):
            offenders.append(f"{path.relative_to(ROOT)}:{line_no}: {line.strip()}")
    assert not offenders, "\n".join(offenders)


def test_a_missing_dataset_repository_refuses_instead_of_failing(env):
    """The owner fallback for a deleted job must close, not 500, when the dataset repository is not configured."""
    import asyncio
    from types import SimpleNamespace

    from occiplab_api.compute.artifact_scope import ArtifactAccess

    class NoJobs:
        async def get_job(self, job_id):
            return None

    class BrokenDatasets:
        async def list_for_user(self, user):
            raise RuntimeError("dataset repository is not configured")

    access = ArtifactAccess(runs=None, jobs=NoJobs(), datasets=BrokenDatasets())
    entry = SimpleNamespace(owned_jobs={})
    run = SimpleNamespace(user_id=1000)
    assert asyncio.run(access._user_owns(run, entry, "9999")) is False
