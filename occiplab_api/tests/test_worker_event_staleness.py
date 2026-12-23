"""A run's progress events are dropped as stale only when a newer run of the same kind replaced it (#266)."""

from __future__ import annotations

import asyncio

from cvf_core.queue.messages import JobKind
from occiplab_api.tests.test_realtime_api import JOB, SECRET, env  # noqa: F401  (env is a fixture)

HEADERS = {"Authorization": f"Bearer {SECRET}"}


def _progress(client, attempt_id: str, percent: int) -> dict:
    url = f"/internal/v1/worker/jobs/{JOB}/attempts/{attempt_id}/events:batch"
    body = {"workerId": "w1", "events": [
        {"type": "progress", "event": "tracking.progress", "scope": "tracking", "data": {"percent": percent}},
    ]}
    res = client.post(url, json=body, headers=HEADERS)
    assert res.status_code == 202
    return res.json()


def test_a_later_export_or_health_run_does_not_silence_a_running_tracking_run(env):
    client, container = env
    runs = container.services["runs"]
    tracking = asyncio.run(runs.start_run(JOB, JobKind.TRACKING_RUN, 1000, {}, attempt_id="01HAAAAAAAAAAAAAAAAAAAAAAA"))
    asyncio.run(runs.claim(JOB, tracking.attempt_id, "w1", 1))
    assert _progress(client, tracking.attempt_id, 10) == {"accepted": 1, "received": 1}

    # Their ids sort after the tracking run's ULID, which used to make it look replaced.
    asyncio.run(runs.start_run(JOB, JobKind.DATASET_EXPORT, 1000, {}, attempt_id="exp_aaaaaaaa"))
    asyncio.run(runs.start_run(JOB, JobKind.DATASET_HEALTH, 1000, {}, attempt_id="hc_aaaaaaaaaaaa_bbbbbb"))
    assert _progress(client, tracking.attempt_id, 20) == {"accepted": 1, "received": 1}


def test_a_newer_run_of_the_same_kind_still_makes_the_older_one_stale(env):
    from occiplab_api.dispatch.runs import RunRecord, utcnow

    client, container = env
    runs = container.services["runs"]
    old = asyncio.run(runs.start_run(JOB, JobKind.TRACKING_RUN, 1000, {}, attempt_id="01HAAAAAAAAAAAAAAAAAAAAAAA"))
    asyncio.run(runs.claim(JOB, old.attempt_id, "w1", 1))
    # A newer tracking run row (a retry that replaced it).
    newer = RunRecord(job_id=JOB, attempt_id="01HBBBBBBBBBBBBBBBBBBBBBBB", kind=JobKind.TRACKING_RUN, user_id=1000, queued_at=utcnow())
    container.run_repo.create(newer.to_entity())
    # The older run's progress is dropped, nothing reaches the stream.
    assert _progress(client, old.attempt_id, 30) == {"accepted": 0, "received": 1}


def test_staleness_follows_the_queue_time_not_the_attempt_id_order(env):
    """A health run's id has a random tail, so its id order says nothing about which attempt is newer."""
    from datetime import timedelta

    from occiplab_api.dispatch.runs import RunRecord, utcnow

    client, container = env
    runs = container.services["runs"]
    # The older run has the id that sorts last; the newer one sorts first.
    old = asyncio.run(runs.start_run(JOB, JobKind.DATASET_HEALTH, 1000, {}, attempt_id="hc_aaaaaaaaaaaa_ffffff"))
    asyncio.run(runs.claim(JOB, old.attempt_id, "w1", 1))
    newer = RunRecord(job_id=JOB, attempt_id="hc_aaaaaaaaaaaa_000000", kind=JobKind.DATASET_HEALTH, user_id=1000,
                      queued_at=utcnow() + timedelta(seconds=5))
    container.run_repo.create(newer.to_entity())
    assert _progress(client, old.attempt_id, 30) == {"accepted": 0, "received": 1}
