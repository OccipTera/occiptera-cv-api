"""Two APIs on one set of tables (the deployed one and a developer's, with its own queue prefix) repair only their own runs."""

import asyncio
from datetime import timedelta

import pytest

from cvf_core.queue.job_queue import InMemoryJobQueue
from cvf_core.queue.messages import JobKind
from cvf_core.settings import tunables
from cvf_core.testing.blob import FakeBlobClient
from occiplab_api.dispatch.runs import RunRecord, utcnow
from occiplab_api.dispatch.service import RunService
from occiplab_api.tests.fakes.tables import FakeRunRepository

REQUEST = {"objects": [1], "modelId": "base_plus"}


def run(coro):
    return asyncio.run(coro)


@pytest.fixture()
def apis(tmp_path, monkeypatch):
    """One run table, two services; ``as_api(prefix)`` makes the process behave as the API with that queue prefix."""
    repo = FakeRunRepository()
    service = RunService(repo, InMemoryJobQueue(), FakeBlobClient(tmp_path), "job-requests")

    def as_api(prefix: str) -> RunService:
        monkeypatch.setenv("DISPATCH_QUEUE_PREFIX", prefix)
        tunables.reset_tunables_cache()
        return service

    yield as_api, repo
    monkeypatch.delenv("DISPATCH_QUEUE_PREFIX", raising=False)
    tunables.reset_tunables_cache()


def start(service, job="1001"):
    return run(service.start_run(job, JobKind.TRACKING_RUN, user_id=1000, request=REQUEST))


def test_a_run_records_the_prefix_of_the_api_that_created_it(apis):
    as_api, _ = apis
    assert start(as_api("alex-")).queue_prefix == "alex-"
    assert start(as_api(""), job="1002").queue_prefix == ""


def test_a_row_written_before_the_field_existed_belongs_to_the_unprefixed_api():
    entity = RunRecord(job_id="1", attempt_id="a", kind=JobKind.TRACKING_RUN, user_id=1).to_entity()
    entity.pop("queuePrefix")
    assert RunRecord.from_entity(entity).queue_prefix == ""


def test_a_reconciler_leaves_the_runs_of_another_prefix_alone(apis):
    as_api, _ = apis
    mine = start(as_api("alex-"), job="1001")
    theirs = start(as_api(""), job="1002")
    much_later = utcnow() + timedelta(hours=3)

    repaired = run(as_api("alex-").reconcile(now=much_later))
    assert {(a.job_id, a.attempt_id) for a in repaired} == {("1001", mine.attempt_id)}
    assert run(as_api("").get("1002", theirs.attempt_id)).state.value == "QUEUED"

    repaired = run(as_api("").reconcile(now=much_later))
    assert {(a.job_id, a.attempt_id) for a in repaired} == {("1002", theirs.attempt_id)}
