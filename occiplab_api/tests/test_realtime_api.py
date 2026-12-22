"""Endpoints: history, ownership, worker ingest and SSE through the app."""

import asyncio
import dataclasses
import json

import pytest
from fastapi.testclient import TestClient

from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from cvf_core.queue.job_queue import InMemoryJobQueue
from cvf_core.queue.messages import JobKind
from occiplab_api.dispatch.service import RunService
from occiplab_api.realtime.hub import RealtimeHub
from occiplab_api.realtime.publisher import EventPublisher
from occiplab_api.realtime.streams import InMemoryStreams
from occiplab_api.storage import entities

JOB = "1001"
SECRET = "w" * 40


def seed(container, job_id=JOB, user_id=None):
    from occiplab_api.auth.service import USER_ID_BASE

    job = TrackingJob(
        job_id=job_id, video_file="v.mp4", output_dir=f"blob://d/{job_id}/", objects=[],
        status=TrackingJobStatus.TRACKING, created_at="2026-11-14T00:00:00+00:00",
        updated_at="2026-11-14T00:00:00+00:00",
        user_id=user_id if user_id is not None else USER_ID_BASE,
    )
    container.job_repo.upsert(entities.job_to_entity(job))


@pytest.fixture()
def env(fake_container):
    from occiplab_api.main import app

    backend = InMemoryStreams()
    fake_container.settings = dataclasses.replace(fake_container.settings, worker_shared_secret=SECRET)
    fake_container.events = EventPublisher(backend)
    fake_container.realtime_hub = RealtimeHub(backend)
    queue = InMemoryJobQueue()
    fake_container.services["runs"] = RunService(fake_container.run_repo, queue, fake_container.blob_client, "job-requests")
    seed(fake_container)
    with TestClient(app) as client:
        yield client, fake_container


def publish(container, message, job=JOB, level="info", scope="tracking"):
    from occiplab_api.auth.service import USER_ID_BASE

    return asyncio.run(container.events.publish(
        USER_ID_BASE, {"jobId": job, "type": "log", "level": level, "scope": scope, "event": "x", "message": message}
    ))


def test_history_pages_oldest_first_with_cursors(env):
    client, container = env
    for i in range(10):
        publish(container, f"m{i}")
    newest = client.get(f"/api/v1/jobs/{JOB}/logs", params={"limit": 4}).json()
    assert [e["message"] for e in newest["items"]] == ["m6", "m7", "m8", "m9"]
    assert newest["hasOlder"] is True

    older = client.get(f"/api/v1/jobs/{JOB}/logs", params={"limit": 4, "before": newest["prevCursor"]}).json()
    assert [e["message"] for e in older["items"]] == ["m2", "m3", "m4", "m5"]

    newer = client.get(f"/api/v1/jobs/{JOB}/logs", params={"after": older["items"][-1]["id"]}).json()
    assert [e["message"] for e in newer["items"]] == ["m6", "m7", "m8", "m9"]


def test_history_filters_level_and_scope(env):
    client, container = env
    publish(container, "debug line", level="debug")
    publish(container, "info line")
    publish(container, "bad", level="error", scope="quality")
    default = client.get(f"/api/v1/jobs/{JOB}/logs").json()["items"]
    assert [e["message"] for e in default] == ["info line", "bad"]  # debug hidden by default
    assert [e["message"] for e in client.get(f"/api/v1/jobs/{JOB}/logs", params={"minLevel": "error"}).json()["items"]] == ["bad"]
    assert [e["message"] for e in client.get(f"/api/v1/jobs/{JOB}/logs", params={"scopes": "quality"}).json()["items"]] == ["bad"]


def test_another_users_job_is_404_for_logs_and_stream(env):
    from occiplab_api.auth.service import USER_ID_BASE

    client, container = env
    seed(container, "9999", USER_ID_BASE + 5)
    assert client.get("/api/v1/jobs/9999/logs").status_code == 404
    assert client.get("/api/v1/jobs/9999/events").status_code == 404


def test_disabled_realtime_answers_503(fake_container):
    from occiplab_api.main import app

    seed(fake_container)
    with TestClient(app) as client:
        assert client.get(f"/api/v1/jobs/{JOB}/logs").status_code == 503


def test_bad_event_ids_and_conflicting_cursors_are_400(env):
    client, _ = env
    assert client.get(f"/api/v1/jobs/{JOB}/logs", params={"after": "nonsense"}).status_code == 400
    assert client.get(f"/api/v1/jobs/{JOB}/logs", params={"after": "1-0", "before": "2-0"}).status_code == 400


def test_sse_resumes_after_last_event_id_with_only_missed_events(env):
    """Call the endpoint directly: TestClient cannot read an endless stream."""
    from starlette.requests import Request

    from cvf_core.domain.models import User
    from occiplab_api.api.v1.realtime import job_events
    from occiplab_api.auth.service import USER_ID_BASE
    from occiplab_api.main import app

    client, container = env
    ids = [publish(container, f"m{i}") for i in range(6)]
    request = Request({
        "type": "http", "method": "GET", "path": f"/api/v1/jobs/{JOB}/events", "app": app,
        "headers": [(b"last-event-id", ids[2].encode())], "query_string": b"",
    })
    user = User(user_id=USER_ID_BASE, display_name="u", email=None, status="active",
                created_at="", updated_at="", last_login_at="")

    async def read():
        response = await job_events(JOB, request, None, user)
        assert response.media_type == "text/event-stream"
        assert response.headers["x-accel-buffering"] == "no"
        messages = []
        async for frame in response.body_iterator:
            if frame.startswith("id:"):
                messages.append(json.loads(frame.split("data: ", 1)[1])["message"])
            if len(messages) == 3:
                await response.body_iterator.aclose()
        return messages

    assert asyncio.run(read()) == ["m3", "m4", "m5"]


def test_worker_events_batch_publishes_to_the_job_stream(env):
    client, container = env
    run = asyncio.run(container.services["runs"].start_run(JOB, JobKind.TRACKING_RUN, 1000, {}))
    asyncio.run(container.services["runs"].claim(JOB, run.attempt_id, "w1", 1))
    headers = {"Authorization": f"Bearer {SECRET}"}
    url = f"/internal/v1/worker/jobs/{JOB}/attempts/{run.attempt_id}/events:batch"

    body = {"workerId": "w1", "events": [
        {"jobId": "SOMEONE-ELSES", "type": "log", "level": "info", "event": "tracking.output", "message": "hello"},
        {"type": "progress", "event": "tracking.progress", "scope": "tracking", "data": {"percent": 5}},
    ]}
    res = client.post(url, json=body, headers=headers)
    assert res.status_code == 202 and res.json() == {"accepted": 2, "received": 2}
    items = client.get(f"/api/v1/jobs/{JOB}/logs", params={"minLevel": "debug"}).json()["items"]
    assert [e["jobId"] for e in items] == [JOB, JOB]          # the worker cannot choose the job
    assert items[0]["attemptId"] == run.attempt_id

    # Only the lease holder may write.
    stranger = {**body, "workerId": "intruder"}
    assert client.post(url, json=stranger, headers=headers).status_code == 409
    assert client.post(url, json=body, headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_a_workers_progress_event_carries_the_runs_overall_percent(env):
    """A bar fed by live events must be on the same scale as the run record: tracking's 0-100 is the 5-90 band."""
    client, container = env
    run = asyncio.run(container.services["runs"].start_run(JOB, JobKind.TRACKING_RUN, 1000, {}))
    asyncio.run(container.services["runs"].claim(JOB, run.attempt_id, "w1", 1))
    url = f"/internal/v1/worker/jobs/{JOB}/attempts/{run.attempt_id}/events:batch"
    body = {"workerId": "w1", "events": [
        {"type": "progress", "event": "tracking.progress", "scope": "tracking", "data": {"percent": 100}},
        {"type": "progress", "event": "tracking.progress", "scope": "tracking", "data": {"percent": 50, "currentFrame": 5}},
    ]}
    assert client.post(url, json=body, headers={"Authorization": f"Bearer {SECRET}"}).status_code == 202
    items = client.get(f"/api/v1/jobs/{JOB}/logs", params={"minLevel": "debug"}).json()["items"]
    percents = [e["data"]["percent"] for e in items]
    assert percents == [90.0]  # never the raw 100; the later 47.5 would send the bar back, so it is not published
    assert items[1]["data"]["currentFrame"] == 5  # the other fields are untouched


def _jwt_expiring_at(exp: float) -> str:
    import base64
    import time as _time  # noqa: F401

    def part(obj) -> str:
        return base64.urlsafe_b64encode(json.dumps(obj).encode()).decode().rstrip("=")

    return f"{part({'alg': 'RS256', 'typ': 'JWT'})}.{part({'exp': exp})}.sig"


def test_an_expired_token_gets_a_reauth_event_and_the_stream_ends(env):
    import time

    from starlette.requests import Request

    from occiplab_api.api.v1.realtime import job_events
    from occiplab_api.main import app

    client, container = env
    last = publish(container, "only")
    token = _jwt_expiring_at(time.time() - 5)
    request = Request({
        "type": "http", "method": "GET", "path": f"/api/v1/jobs/{JOB}/events", "app": app,
        "headers": [(b"authorization", f"Bearer {token}".encode()), (b"last-event-id", b"0-0")],
        "query_string": b"",
    })

    async def read():
        response = await job_events(JOB, request, None, None)
        return [frame async for frame in response.body_iterator]

    frames = asyncio.run(read())
    kinds = [f.split("\n", 1)[0] for f in frames if not f.startswith(":")]
    # The missed event is delivered, then the stream ends asking for a fresh sign-in.
    assert kinds[-1] == "event: reauth" and any(k.startswith("id: ") for k in kinds[:-1])
    assert json.loads(frames[-1].split("data: ", 1)[1])["lastEventId"] == last


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _stream_mechanics_only(monkeypatch):
    """These tests are about ids, cursors, resume and bounds, so their free-text lines pass the user-view gate untouched
    (the gate has its own tests in test_user_events.py)."""
    for module in ("occiplab_api.realtime.publisher", "occiplab_api.realtime.hub", "occiplab_api.api.v1.realtime"):
        monkeypatch.setattr(f"{module}.for_user", lambda event: dict(event))


def _post_events(client, run, events):
    url = f"/internal/v1/worker/jobs/{JOB}/attempts/{run.attempt_id}/events:batch"
    return client.post(url, json={"workerId": "w1", "events": events}, headers={"Authorization": f"Bearer {SECRET}"})


def test_history_collapses_repeated_lines_and_progress(env):
    client, container = env
    ready = {"type": "log", "level": "info", "scope": "tracking", "event": "tracking.model_loaded", "message": "Tracking model ready."}
    tick = {"type": "progress", "level": "info", "scope": "tracking", "event": "tracking.progress",
            "message": "Tracking: 34%", "data": {"percent": 34}}
    for event in (ready, tick, tick, ready, tick):
        publish_raw = {**event, "jobId": JOB}
        from occiplab_api.auth.service import USER_ID_BASE
        asyncio.run(container.events.publish(USER_ID_BASE, publish_raw))
    items = client.get(f"/api/v1/jobs/{JOB}/logs", params={"minLevel": "debug"}).json()["items"]
    assert [e["event"] for e in items].count("tracking.model_loaded") == 1
    assert [e["event"] for e in items].count("tracking.progress") <= 1


def test_events_batch_ignores_progress_of_a_replaced_attempt(env):
    client, container = env
    runs = container.services["runs"]
    old = asyncio.run(runs.start_run(JOB, JobKind.TRACKING_RUN, 1000, {}))
    asyncio.run(runs.claim(JOB, old.attempt_id, "w1", 1))
    progress = {"type": "progress", "event": "tracking.progress", "scope": "tracking", "data": {"percent": 50}}
    log = {"type": "log", "level": "info", "event": "tracking.output", "message": "hello"}
    assert _post_events(client, old, [progress, log]).json()["accepted"] == 2
    newer = dataclasses.replace(old, attempt_id=old.attempt_id + "z")   # a newer attempt for the same job

    async def attempts(job_id):
        return [old, newer]

    runs.list_for_job = attempts
    res = _post_events(client, old, [progress, log])
    assert res.status_code == 202 and res.json()["accepted"] == 1   # the old attempt's progress is dropped, its log kept
