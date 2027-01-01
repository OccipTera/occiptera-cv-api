"""The notification service, its endpoints and its producers.

A notification is a small per-user record: it is stored when it happens and pushed on the
user's live stream, so the panel never polls. The tests cover the service rules (validation,
dedupe, pruning, paging, read/delete/clear, isolation), the ``/me/notifications`` endpoints,
the two producers (every run that ends, and every publish that ends), the run observer, and a
legacy preference that must survive the switch to notifications.
"""

from __future__ import annotations

import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient

from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from cvf_core.domain.state_machine import RunState
from cvf_core.queue.messages import JobKind
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.realtime.publisher import EventPublisher, user_updates_key
from occiplab_api.realtime.streams import InMemoryStreams
from occiplab_api.storage import entities
from occiplab_api.tests.test_versions_api import JOB as PUB_JOB  # noqa: F401  (the publish tests use its job)
from occiplab_api.tests.test_versions_api import env  # noqa: F401  (a job with a publishable draft)

JOB = "job-ntf"
OTHER = 1005


@pytest.fixture()
def client(fake_container):
    from occiplab_api.main import app

    with TestClient(app) as test_client:
        yield test_client, fake_container


def _user_id(test_client) -> int:
    return int(test_client.get("/api/v1/me").json()["userId"])


def _job(container, job_id: str, user_id: int, name: str = "") -> None:
    job = TrackingJob(
        job_id=job_id, video_file="clip.mp4", output_dir="x", objects=[],
        status=TrackingJobStatus.COMPLETED, created_at="2026-11-14T00:00:00+00:00",
        updated_at="2026-11-14T00:00:00+00:00", user_id=user_id, name=name,
    )
    container.job_repo.upsert(entities.job_to_entity(job))


def _notify(container, user_id: int, **kwargs) -> dict | None:
    return asyncio.run(container.services["notifications"].notify(user_id, **kwargs))


def _stream_events(container, user_id: int) -> list[dict]:
    """The payloads pushed on the user's live stream, in order."""
    events = container.events
    rows = asyncio.run(events.backend.range_after(user_updates_key(events.key_prefix, user_id), "0-0", 1000))
    return [json.loads(r[1]["d"]) for r in rows]


def _run(kind: JobKind, *, job_id: str = JOB, user_id: int = 1, state: RunState = RunState.COMPLETED,
         attempt: str = "01HZZZZZZZZZZZZZZZZZZZZZAA", error: str | None = None) -> RunRecord:
    return RunRecord(job_id=job_id, attempt_id=attempt, kind=kind, user_id=user_id, state=state, error=error)


# -- the record and its rules -------------------------------------------------


def test_a_notification_is_stored_with_every_field_and_pushed(client):
    test_client, container = client
    uid = _user_id(test_client)
    container.events = EventPublisher(InMemoryStreams())
    note = _notify(container, uid, type="publish.completed", level="success", title="  Done  ",
                   body="  v1 is ready  ", source={"jobId": JOB, "datasetId": "ds_1", "versionId": "dsv_1",
                                                   "runId": "r1", "bogus": "dropped"}, dedupe_key="publish:dsv_1")
    assert note is not None
    assert note["type"] == "publish.completed" and note["level"] == "success"
    assert note["title"] == "Done" and note["body"] == "v1 is ready"  # trimmed
    assert note["readAt"] is None and note["dedupeKey"] == "publish:dsv_1"
    assert note["createdAt"]
    # The id sorts newest first as a row key.
    assert note["id"][:13].isdigit() and note["id"][13] == "_"
    # Only the four known source keys survive, as strings.
    assert note["source"] == {"jobId": JOB, "datasetId": "ds_1", "versionId": "dsv_1", "runId": "r1"}
    # It is stored (the panel can read it) and pushed on the live stream.
    assert [n["id"] for n in test_client.get("/api/v1/me/notifications").json()["items"]] == [note["id"]]
    pushed = _stream_events(container, uid)
    assert pushed == [{"kind": "notification", "notification": note}]


def test_notify_rejects_a_bad_type_or_level(client):
    test_client, container = client
    uid = _user_id(test_client)
    # A type is dotted lower-case words (area.outcome); anything else is refused.
    for bad_type in ("Publish", "publish", "1abc.done", "a..b", "a.b.", ".a.b", "a.b-c", "a.b.c.d.e.f.g.h.i.j k"):
        with pytest.raises(ValueError):
            _notify(container, uid, type=bad_type, title="t")
    for bad_level in ("ok", "SUCCESS", "warn", ""):
        with pytest.raises(ValueError):
            _notify(container, uid, type="publish.completed", level=bad_level, title="t")
    # Nothing was stored by the rejected calls.
    assert test_client.get("/api/v1/me/notifications").json()["items"] == []


def test_notify_returns_none_when_the_dedupe_key_is_already_among_the_newest_50(client):
    test_client, container = client
    uid = _user_id(test_client)
    first = _notify(container, uid, type="publish.completed", title="first", dedupe_key="dup:1")
    assert first is not None
    # The same dedupe key again is the same event: not stored, not pushed.
    assert _notify(container, uid, type="publish.completed", title="again", dedupe_key="dup:1") is None
    assert [n["title"] for n in test_client.get("/api/v1/me/notifications").json()["items"]] == ["first"]


def test_the_same_dedupe_key_outside_the_window_is_stored(client):
    """The dedupe window is the newest 50: an older duplicate is a different event and is kept."""
    test_client, container = client
    uid = _user_id(test_client)
    for i in range(50):  # 50 newer notifications push the original out of the window
        _notify(container, uid, type="info.note", title=f"filler {i}")
    assert _notify(container, uid, type="publish.completed", title="dup again", dedupe_key="dup:1") is not None


def test_notify_keeps_the_newest_100_and_drops_older(client):
    test_client, container = client
    uid = _user_id(test_client)
    for i in range(120):
        _notify(container, uid, type="info.note", title=f"n{i:03d}")
    items = test_client.get("/api/v1/me/notifications", params={"limit": 100}).json()["items"]
    # The 20 oldest are pruned; the newest 100 remain, newest first.
    assert len(items) == 100
    assert items[0]["title"] == "n119" and items[-1]["title"] == "n020"


def test_notify_drops_notifications_older_than_30_days(client):
    test_client, container = client
    uid = _user_id(test_client)
    from datetime import datetime, timedelta, timezone

    old = (datetime.now(timezone.utc) - timedelta(days=31)).isoformat()
    fresh = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    for stamp, title in ((old, "ancient"), (fresh, "recent")):
        container.notification_repo.upsert(entities.notification_to_entity(uid, {
            "id": f"{10**13 - 1:013d}_{title}", "type": "info.note", "level": "info", "title": title,
            "body": "", "createdAt": stamp, "readAt": None, "source": {}, "dedupeKey": None,
        }))
    # A new notification prunes the user's list: the 31-day-old one is dropped, the recent one stays.
    _notify(container, uid, type="info.note", title="new")
    titles = [n["title"] for n in test_client.get("/api/v1/me/notifications", params={"limit": 100}).json()["items"]]
    assert "ancient" not in titles and "recent" in titles and "new" in titles


def test_a_push_failure_does_not_fail_the_notification(client):
    """The record is stored first and pushed second: a dead stream costs a refresh, never the notification."""
    test_client, container = client

    class DeadStreams(InMemoryStreams):
        async def add(self, *args, **kwargs):
            raise ConnectionError("redis down")

    uid = _user_id(test_client)
    container.events = EventPublisher(DeadStreams())
    note = _notify(container, uid, type="publish.completed", title="still stored")
    assert note is not None
    assert [n["title"] for n in test_client.get("/api/v1/me/notifications").json()["items"]] == ["still stored"]


# -- reading, paging, read, delete, clear ------------------------------------


def test_list_pages_newest_first_with_limit_and_before(client):
    test_client, container = client
    uid = _user_id(test_client)
    for i in range(5):
        _notify(container, uid, type="info.note", title=f"n{i}")
    first = test_client.get("/api/v1/me/notifications", params={"limit": 2}).json()
    assert [n["title"] for n in first["items"]] == ["n4", "n3"]  # newest first
    assert first["nextCursor"] is not None
    second = test_client.get("/api/v1/me/notifications", params={"limit": 2, "before": first["nextCursor"]}).json()
    assert [n["title"] for n in second["items"]] == ["n2", "n1"]
    last = test_client.get("/api/v1/me/notifications", params={"limit": 2, "before": second["nextCursor"]}).json()
    assert [n["title"] for n in last["items"]] == ["n0"]
    assert last["nextCursor"] is None  # at the end


def test_unread_count_counts_every_unread_not_only_the_page(client):
    test_client, container = client
    uid = _user_id(test_client)
    for i in range(5):
        _notify(container, uid, type="info.note", title=f"n{i}")
    # Five unread in total, but a page of two reports the full count.
    body = test_client.get("/api/v1/me/notifications", params={"limit": 2}).json()
    assert body["unreadCount"] == 5 and len(body["items"]) == 2


def test_mark_read_by_ids_and_all_returns_the_unread_count(client):
    test_client, container = client
    uid = _user_id(test_client)
    for i in range(3):
        _notify(container, uid, type="info.note", title=f"n{i}")
    items = test_client.get("/api/v1/me/notifications", params={"limit": 10}).json()["items"]
    target = items[0]["id"]
    res = test_client.post("/api/v1/me/notifications/read", json={"ids": [target]})
    assert res.status_code == 200 and res.json()["unreadCount"] == 2
    # Marking the rest read leaves none.
    res = test_client.post("/api/v1/me/notifications/read", json={"all": True})
    assert res.json()["unreadCount"] == 0
    assert test_client.get("/api/v1/me/notifications").json()["unreadCount"] == 0


def test_delete_removes_one_and_404s_for_an_unknown_id(client):
    test_client, container = client
    uid = _user_id(test_client)
    _notify(container, uid, type="info.note", title="keep")
    gone = _notify(container, uid, type="info.note", title="gone")
    assert test_client.delete(f"/api/v1/me/notifications/{gone['id']}").status_code == 204
    assert [n["title"] for n in test_client.get("/api/v1/me/notifications").json()["items"]] == ["keep"]
    assert test_client.delete(f"/api/v1/me/notifications/{gone['id']}").status_code == 404  # unknown id
    assert test_client.delete("/api/v1/me/notifications/nope").status_code == 404


def test_clear_removes_all_of_one_users_notifications(client):
    test_client, container = client
    uid = _user_id(test_client)
    for i in range(3):
        _notify(container, uid, type="info.note", title=f"n{i}")
    assert test_client.delete("/api/v1/me/notifications").status_code == 204
    assert test_client.get("/api/v1/me/notifications").json()["items"] == []


def test_users_never_see_each_others_notifications(client):
    test_client, container = client
    uid = _user_id(test_client)
    _notify(container, uid, type="info.note", title="mine")
    _notify(container, OTHER, type="info.note", title="theirs")
    # This user sees only their own; the other user's is not mixed in.
    assert [n["title"] for n in test_client.get("/api/v1/me/notifications").json()["items"]] == ["mine"]
    # And clearing this user's leaves the other user's untouched.
    test_client.delete("/api/v1/me/notifications")
    assert [n["title"] for n in test_client.get("/api/v1/me/notifications").json()["items"]] == []
    assert [n["title"] for n in asyncio.run(container.services["notifications"].list(OTHER))["items"]] == ["theirs"]


# -- the run producer: every run that ends -----------------------------------


def test_a_completed_tracking_run_notifies_its_owner(client):
    test_client, container = client
    uid = _user_id(test_client)
    _job(container, JOB, uid, name="My clip")
    asyncio.run(container.services["notifications"].on_run_ended(_run(JobKind.TRACKING_RUN, user_id=uid)))
    items = test_client.get("/api/v1/me/notifications").json()["items"]
    assert len(items) == 1
    note = items[0]
    assert note["type"] == "tracking.completed" and note["level"] == "success"
    assert note["title"] == "Tracking finished: My clip" and note["body"] == ""
    # A tracking run has no dataset version, so the source carries only the job and the run.
    assert note["source"]["jobId"] == JOB and note["source"]["runId"] == "01HZZZZZZZZZZZZZZZZZZZZZAA"
    assert note["source"]["datasetId"] is None and note["source"]["versionId"] is None


def test_a_failed_run_notifies_with_the_error_as_body(client):
    test_client, container = client
    uid = _user_id(test_client)
    _job(container, JOB, uid, name="My clip")
    asyncio.run(container.services["notifications"].on_run_ended(
        _run(JobKind.REANCHOR_RUN, user_id=uid, state=RunState.FAILED, error="the model blew up")))
    note = test_client.get("/api/v1/me/notifications").json()["items"][0]
    assert note["type"] == "reanchor.failed" and note["level"] == "error"
    assert note["title"] == "Re-annotation failed: My clip"
    assert note["body"] == "the model blew up"


def test_every_notified_kind_uses_its_area_and_label(client):
    test_client, container = client
    uid = _user_id(test_client)
    _job(container, JOB, uid, name="My clip")
    cases = [
        (JobKind.QUALITY_RUN, "quality", "Quality check"),
        (JobKind.TRAINING_RUN, "training", "Training"),
        (JobKind.DATASET_EXPORT, "export", "Export"),
    ]
    for i, (kind, area, label) in enumerate(cases):
        asyncio.run(container.services["notifications"].on_run_ended(
            _run(kind, user_id=uid, attempt=f"01HZZZZZZZZZZZZZZZZZZZZZ{i:02d}")))
    items = test_client.get("/api/v1/me/notifications", params={"limit": 10}).json()["items"]
    # Newest first: the last run notified is at the top.
    assert [n["type"] for n in items] == [f"{area}.completed" for _, area, _ in reversed(cases)]
    assert all(n["title"] == f"{label} finished: My clip" for n, (_, _, label) in zip(items, reversed(cases)))


def test_a_cancelled_run_and_internal_kinds_notify_nobody(client):
    test_client, container = client
    uid = _user_id(test_client)
    _job(container, JOB, uid, name="My clip")
    # Cancelled: the person asked for it, so nobody is told.
    asyncio.run(container.services["notifications"].on_run_ended(
        _run(JobKind.TRACKING_RUN, user_id=uid, state=RunState.CANCELLED)))
    # Internal kinds (a video check, dataset preparation) are never user-visible work.
    asyncio.run(container.services["notifications"].on_run_ended(_run(JobKind.MEDIA_PROBE, user_id=uid)))
    asyncio.run(container.services["notifications"].on_run_ended(_run(JobKind.DATASET_PREPARE, user_id=uid)))
    assert test_client.get("/api/v1/me/notifications").json()["items"] == []


def test_the_same_run_twice_notifies_once(client):
    test_client, container = client
    uid = _user_id(test_client)
    _job(container, JOB, uid, name="My clip")
    run = _run(JobKind.TRACKING_RUN, user_id=uid)
    asyncio.run(container.services["notifications"].on_run_ended(run))
    asyncio.run(container.services["notifications"].on_run_ended(run))  # the same run, again
    assert len(test_client.get("/api/v1/me/notifications").json()["items"]) == 1


def test_a_training_run_links_its_dataset_version_in_the_source(client):
    test_client, container = client
    uid = _user_id(test_client)
    _job(container, JOB, uid, name="My clip")
    version = {"versionId": "dsv_t", "jobId": JOB, "number": 1, "name": "v1", "notes": "",
               "createdAt": "2026-11-14T00:00:00+00:00", "createdBy": uid, "source": "draft", "state": "ready",
               "split": {"seed": 42, "valShare": 0.2}, "videoEtag": "", "draftFingerprint": "", "datasetId": "ds_t"}
    container.version_repo.upsert(entities.version_to_entity(JOB, version))
    asyncio.run(container.services["training"]._update_run(
        "01HZZZZZZZZZZZZZZZZZZZZZAA", status="COMPLETED", annotationJobId=JOB, versionId="dsv_t",
        modelId="yolov8n", startedAt="2026-11-19T00:00:00+00:00"))
    asyncio.run(container.services["notifications"].on_run_ended(_run(JobKind.TRAINING_RUN, user_id=uid)))
    note = test_client.get("/api/v1/me/notifications").json()["items"][0]
    assert note["source"] == {"jobId": JOB, "runId": "01HZZZZZZZZZZZZZZZZZZZZZAA",
                              "versionId": "dsv_t", "datasetId": "ds_t", "evaluationId": None}


def test_an_export_run_links_its_dataset_version_in_the_source(client):
    test_client, container = client
    uid = _user_id(test_client)
    _job(container, JOB, uid, name="My clip")
    version = {"versionId": "dsv_e", "jobId": JOB, "number": 1, "name": "v1", "notes": "",
               "createdAt": "2026-11-14T00:00:00+00:00", "createdBy": uid, "source": "draft", "state": "ready",
               "split": {"seed": 42, "valShare": 0.2}, "videoEtag": "", "draftFingerprint": "", "datasetId": "ds_e"}
    container.version_repo.upsert(entities.version_to_entity(JOB, version))
    from occiplab_api import exports

    record = {"jobId": JOB, "exportId": "01HZZZZZZZZZZZZZZZZZZZZZAA", "versionId": "dsv_e", "format": "yolo"}
    container.blob_client.upload_bytes(json.dumps(record).encode(), container.settings.blob.training_container,
                                       exports.export_record_key(JOB, record["exportId"]), "application/json")
    asyncio.run(container.services["notifications"].on_run_ended(_run(JobKind.DATASET_EXPORT, user_id=uid)))
    note = test_client.get("/api/v1/me/notifications").json()["items"][0]
    assert note["source"] == {"jobId": JOB, "runId": "01HZZZZZZZZZZZZZZZZZZZZZAA",
                              "versionId": "dsv_e", "datasetId": "ds_e", "evaluationId": None}


# -- the run observer: every run that ends is told to the observers ----------


def test_every_observer_is_called_when_a_run_ends_and_a_raising_one_does_not_stop_the_rest(client):
    test_client, container = client
    runs = container.services["runs"]
    attempt = "01HZZZZZZZZZZZZZZZZZZZZZOB"
    seen: list[str] = []

    async def first(run):
        seen.append(f"first:{run.attempt_id}")

    async def boom(run):
        raise RuntimeError("observer bug")

    async def second(run):
        seen.append(f"second:{run.attempt_id}")

    runs.add_observer(first)
    runs.add_observer(boom)
    runs.add_observer(second)

    async def drive_to_done():
        run = _run(JobKind.TRACKING_RUN, user_id=1, state=RunState.QUEUED, attempt=attempt)
        container.run_repo.create(run.to_entity())
        await runs.claim(JOB, attempt, "worker-1", 1)
        await runs.heartbeat(JOB, attempt, "worker-1")
        await runs.complete(JOB, attempt, "worker-1", {})

    asyncio.run(drive_to_done())
    # The raising observer did not stop the others.
    assert seen == [f"first:{attempt}", f"second:{attempt}"]


# -- the publish producer: a publish that ends tells its user ----------------
# These use the versions ``env`` fixture (a job with a publishable draft), so the
# version id and dataset id come from the real publish flow.


def test_a_publish_that_ends_is_told_and_the_activity_changes(env):
    test_client, container = env
    from occiplab_api.tests.test_versions_api import _publish, _wait_ready

    uid = _user_id(test_client)
    container.events = EventPublisher(InMemoryStreams())
    version = _publish(test_client, name="first").json()
    _wait_ready(test_client, version["versionId"])
    note = test_client.get("/api/v1/me/notifications").json()["items"][0]
    assert note["type"] == "publish.completed" and note["level"] == "success"
    assert note["title"].endswith(" is published")
    assert note["source"]["versionId"] == version["versionId"] and note["source"]["jobId"] == PUB_JOB
    assert note["source"]["datasetId"]
    # The browser is told what is running changed (a publish queued, started and ended).
    kinds = [e["kind"] for e in _stream_events(container, uid)]
    assert "activity.changed" in kinds and "notification" in kinds


def test_a_failed_publish_is_told_with_the_error_as_body(env, monkeypatch):
    test_client, container = env
    from occiplab_api.services import version_service as vs
    from occiplab_api.tests.test_versions_api import _publish

    def failing_build(blob, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(vs, "build_version", failing_build)
    version = _publish(test_client, name="broken").json()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if test_client.get(f"/api/v1/jobs/{PUB_JOB}/versions/{version['versionId']}").json()["state"] == "failed":
            break
        time.sleep(0.05)
    else:
        raise AssertionError("the failing build never ended failed")
    note = test_client.get("/api/v1/me/notifications").json()["items"][0]
    assert note["type"] == "publish.failed" and note["level"] == "error"
    assert note["title"].endswith(" failed")
    assert note["body"] == "The version could not be built. Try publishing again."
    assert note["source"]["versionId"] == version["versionId"]


# -- a legacy preference survives the switch to notifications ----------------


def test_saving_preferences_with_a_legacy_activity_seen_at_still_works(client):
    test_client, container = client
    uid = _user_id(test_client)
    # A preference saved before notifications kept ``activitySeenAt``; it means nothing now.
    container.user_repo.update({"RowKey": str(uid), "preferences": json.dumps(
        {"activitySeenAt": "2026-01-01T00:00:00+00:00", "theme": "dark"})})
    got = test_client.get("/api/v1/me/preferences")
    assert got.status_code == 200
    assert got.json() == {"theme": "dark"}  # no activitySeenAt
    patched = test_client.patch("/api/v1/me/preferences", json={"theme": "light"})
    assert patched.status_code == 200
    assert patched.json() == {"theme": "light"}  # the legacy key is dropped, not returned


def test_ids_made_in_the_same_millisecond_still_sort_newest_first(monkeypatch):
    from datetime import datetime, timezone

    from occiplab_api.services import notification_service as service

    monkeypatch.setattr(service, "_now", lambda: datetime(2026, 1, 1, tzinfo=timezone.utc))
    ids = [service._new_id() for _ in range(50)]
    assert ids == sorted(ids, reverse=True)  # each later one is a smaller number, so it sorts first as a row key
    assert len(set(ids)) == 50
