"""#850: several fixes in one re-anchor run, new objects, and the check after it."""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from cvf_core.blob import keys
from cvf_core.domain.corrections import OVERRIDES_KEY
from cvf_core.domain.models import ObjectTrack, TrackingJob, TrackingJobStatus
from cvf_core.queue.messages import JobKind
from occiplab_api.auth.service import USER_ID_BASE
from occiplab_api.compute.placement import MACHINE, Placement
from occiplab_api.draft_state import TrackState, parse_state
from occiplab_api.services import tracking_service as ts
from occiplab_api.services.tracking_service import ReanchorRefused
from occiplab_api.storage import entities

BOX = {"x1": 1, "y1": 1, "x2": 20, "y2": 20}


def _object(object_id, state):
    obj = ObjectTrack.from_dict({
        "object_id": object_id, "class_id": 0, "class_name": "car", "start_frame": 0, "initial_bbox": BOX, "reanchors": [],
    })
    obj.track_state = state
    obj.tracked_at = "2026-11-14T00:00:00+00:00" if state == "tracked" else None
    return obj


def seed(c, job_id, user_id=USER_ID_BASE, states=(("1", "tracked"), ("2", "new"))):
    job = TrackingJob(
        job_id=job_id, video_file="v.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        draft=False, created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00", user_id=user_id,
    )
    c.job_repo.upsert(entities.job_to_entity(job))
    c.class_repo.upsert(entities.class_to_entity(job_id, {"id": "0", "name": "car", "color": "#fff"}))
    for oid, state in states:
        c.object_repo.upsert(entities.object_to_entity(job_id, _object(int(oid), state)))
    dataset = c.settings.blob.dataset_container
    c.blob_client.upload_bytes(json.dumps([{"object_id": 1}]).encode(), dataset, keys.dataset_key(job_id, "objects.json"))
    c.blob_client.upload_bytes(b"png", dataset, keys.dataset_key(job_id, "masks/000000_obj1.png"))


@pytest.fixture()
def env(fake_container):
    from occiplab_api.main import app

    c = fake_container
    seed(c, "1001")
    with TestClient(app) as client:
        yield client, c


def _item(object_id=2, **over):
    item = {"objectId": object_id, "startFrame": 0, "bbox": dict(BOX)}
    item.update(over)
    return item


def _state(c, job_id, object_id):
    row = c.object_repo.get(job_id, object_id)
    return parse_state(row["trackState"]), row.get("trackedAt")


def _items(object_id=2):
    return [{"object_id": object_id, "start_frame": 0, "bbox": dict(BOX)}]


def _run(c, job_id="1001"):
    return asyncio.run(c.services["runs"].list_for_job(job_id))[0]


# -- states when the run does not finish ------------------------------------------------


def test_a_started_run_holds_the_object_and_remembers_its_state(env):
    client, c = env
    res = client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(1), _item(2)]})
    assert res.status_code == 202, res.text
    assert _state(c, "1001", 1)[0] is TrackState.TRACKING
    assert _state(c, "1001", 2)[0] is TrackState.TRACKING
    assert c.object_repo.get("1001", 2)["priorTrackState"] == "new"
    assert c.object_repo.get("1001", 1)["priorTrackState"] == "tracked"


@pytest.mark.parametrize("hook", ["on_failed", "on_cancelled"])
def test_a_failed_or_cancelled_run_puts_every_object_back(env, hook):
    client, c = env
    assert client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(1), _item(2)]}).status_code == 202
    listener = ts._ReanchorRunListener(c.services["tracking"])
    asyncio.run(getattr(listener, hook)(_run(c)))
    state, _ = _state(c, "1001", 2)
    assert state is TrackState.NEW  # publish stays blocked
    state, at = _state(c, "1001", 1)
    assert state is TrackState.TRACKED and at == "2026-11-14T00:00:00+00:00"
    assert "priorTrackState" not in c.object_repo.get("1001", 2)


def test_a_refused_start_leaves_a_new_object_new(env, monkeypatch):
    client, c = env

    async def refuse(*a, **k):
        raise RuntimeError("no room")

    monkeypatch.setattr(c.services["runs"], "start_run", refuse)
    with pytest.raises(RuntimeError):
        asyncio.run(c.services["tracking"].start_reanchors("1001", _items(2)))
    assert _state(c, "1001", 2)[0] is TrackState.NEW


def test_a_refused_start_keeps_the_corrections(env, monkeypatch):
    client, c = env
    dataset = c.settings.blob.dataset_container
    overrides = {"000003": {"1": [1.0, 1.0, 5.0, 5.0]}}
    c.blob_client.upload_bytes(json.dumps(overrides).encode(), dataset, keys.dataset_key("1001", OVERRIDES_KEY))

    async def refuse(*a, **k):
        raise RuntimeError("no room")

    monkeypatch.setattr(c.services["runs"], "start_run", refuse)
    with pytest.raises(RuntimeError):
        asyncio.run(c.services["tracking"].start_reanchors("1001", _items(1)))
    kept = json.loads(c.blob_client.download_bytes(dataset, keys.dataset_key("1001", OVERRIDES_KEY)))
    assert kept == overrides
    assert _state(c, "1001", 1)[0] is TrackState.TRACKED


def test_corrections_go_once_the_run_is_accepted(env):
    client, c = env
    dataset = c.settings.blob.dataset_container
    c.blob_client.upload_bytes(
        json.dumps({"000003": {"1": [1.0, 1.0, 5.0, 5.0]}}).encode(), dataset, keys.dataset_key("1001", OVERRIDES_KEY),
    )
    res = client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(1)]})
    assert res.status_code == 202, res.text
    assert res.json()["droppedCorrections"] == 1


# -- which objects a finished run delivers ---------------------------------------------


def _finish(c, finished=True):
    asyncio.run(c.services["tracking"]._end_reanchor(_run(c), finished=finished))


def test_a_finished_run_without_the_object_in_objects_json_leaves_it_new(env):
    client, c = env
    assert client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(2)]}).status_code == 202
    c.blob_client.upload_bytes(b"png", c.settings.blob.dataset_container, keys.dataset_key("1001", "masks/000000_obj2.png"))
    _finish(c)  # a mask, but objects.json lists only object 1
    assert _state(c, "1001", 2)[0] is TrackState.NEW


def test_a_finished_run_without_a_mask_leaves_it_new(env):
    client, c = env
    assert client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(2)]}).status_code == 202
    c.blob_client.upload_bytes(
        json.dumps([{"object_id": 1}, {"object_id": 2}]).encode(), c.settings.blob.dataset_container,
        keys.dataset_key("1001", "objects.json"),
    )
    _finish(c)
    assert _state(c, "1001", 2)[0] is TrackState.NEW


def test_a_finished_run_with_the_object_listed_and_masked_tracks_it(env, monkeypatch):
    client, c = env
    spawned = []
    monkeypatch.setattr(ts, "spawn", lambda coro, name=None: spawned.append(coro))
    assert client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(1), _item(2)]}).status_code == 202
    dataset = c.settings.blob.dataset_container
    c.blob_client.upload_bytes(json.dumps([{"object_id": 1}, {"object_id": 2}]).encode(), dataset, keys.dataset_key("1001", "objects.json"))
    c.blob_client.upload_bytes(b"png", dataset, keys.dataset_key("1001", "masks/000004_obj2.png"))
    _finish(c)
    state, at = _state(c, "1001", 2)
    assert state is TrackState.TRACKED and at
    assert _state(c, "1001", 1)[0] is TrackState.TRACKED
    for coro in spawned:
        coro.close()


# -- the check after a finished re-anchor ---------------------------------------------


def test_a_finished_run_starts_one_quality_check(env, monkeypatch):
    client, c = env
    service = c.services["tracking"]
    spawned, checked = [], []
    monkeypatch.setattr(ts, "spawn", lambda coro, name=None: spawned.append(coro))

    async def check(job_id):
        checked.append(job_id)
        return {"status": "completed"}

    monkeypatch.setattr(service, "_run_auto_quality_check", check)
    assert client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(1)]}).status_code == 202
    _finish(c)
    assert len(spawned) == 1

    async def drive():
        await spawned[0]

    asyncio.run(drive())
    assert checked == ["1001"]


def test_a_failed_run_starts_no_check(env, monkeypatch):
    client, c = env
    spawned = []
    monkeypatch.setattr(ts, "spawn", lambda coro, name=None: spawned.append(coro))
    assert client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(1)]}).status_code == 202
    _finish(c, finished=False)
    assert spawned == []


def test_a_finished_run_that_delivered_nothing_starts_no_check(env, monkeypatch):
    client, c = env
    spawned = []
    monkeypatch.setattr(ts, "spawn", lambda coro, name=None: spawned.append(coro))
    assert client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(2)]}).status_code == 202
    _finish(c)
    assert spawned == []


# -- the answer ---------------------------------------------------------------------


def test_the_answer_names_the_model_and_the_place(env):
    client, c = env
    res = client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(1)]})
    body = res.json()
    assert body["model"] == "base_plus"
    assert body["place"] == {**body["place"], "type": "cloud"}
    # Reading the operation back later does not claim to know them.
    again = client.get(f"/api/v1/jobs/1001/reanchors/{body['operationId']}").json()
    assert again["model"] is None and again["place"] is None


def test_the_answer_uses_the_jobs_model(env):
    client, c = env
    row = c.job_repo.get("1001") if hasattr(c.job_repo, "get") else None
    assert row is not None
    row["modelId"] = "small"
    c.job_repo.upsert(row)
    res = client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(1)]})
    assert res.status_code == 202, res.text
    assert res.json()["model"] == "small"


# -- a new object and a machine -------------------------------------------------------


def _on_machine():
    return Placement(MACHINE, "pool-1", "AG1")


def test_a_new_object_is_refused_on_a_machine_before_the_bundle_has_the_change(env, monkeypatch):
    client, c = env
    monkeypatch.setattr(ts.workloads_view, "bundle_supports_new_object_reanchor", lambda: False)
    with pytest.raises(ReanchorRefused) as err:
        asyncio.run(c.services["tracking"].start_reanchors("1001", _items(2), placement=_on_machine()))
    assert err.value.reason == ReanchorRefused.MACHINE_NOT_READY
    assert "cloud" in str(err.value)
    assert _state(c, "1001", 2)[0] is TrackState.NEW
    assert asyncio.run(c.services["runs"].list_for_job("1001")) == []


def _record_starts(c, monkeypatch):
    placed = []
    real = c.services["runs"].start_run

    async def start(*args, placement=None, **kwargs):
        placed.append(placement)
        return await real(*args, **kwargs)  # the fake has no machine line: the run itself is placed in the cloud

    monkeypatch.setattr(c.services["runs"], "start_run", start)
    return placed


def test_a_tracked_object_still_goes_to_a_machine_on_an_older_bundle(env, monkeypatch):
    client, c = env
    monkeypatch.setattr(ts.workloads_view, "bundle_supports_new_object_reanchor", lambda: False)
    placed = _record_starts(c, monkeypatch)
    out = asyncio.run(c.services["tracking"].start_reanchors("1001", _items(1), placement=_on_machine()))
    assert out["status"] == "queued" and placed == [_on_machine()]


def test_a_new_object_goes_to_a_machine_once_the_bundle_has_the_change(env, monkeypatch):
    client, c = env
    monkeypatch.setattr(ts.workloads_view, "bundle_supports_new_object_reanchor", lambda: True)
    placed = _record_starts(c, monkeypatch)
    out = asyncio.run(c.services["tracking"].start_reanchors("1001", _items(2), placement=_on_machine()))
    assert out["status"] == "queued" and placed == [_on_machine()]


def test_a_new_object_goes_to_the_cloud_whatever_the_bundle(env, monkeypatch):
    client, c = env
    monkeypatch.setattr(ts.workloads_view, "bundle_supports_new_object_reanchor", lambda: False)
    assert client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(2)]}).status_code == 202


def test_the_bundle_gate_follows_the_published_tracking_bundle(monkeypatch):
    from occiplab_api.compute import workloads

    assert workloads.REANCHOR_NEW_OBJECT_MIN_TRACKING_BUNDLE == "0.3.3"
    monkeypatch.setattr(workloads, "bundle_for", lambda role: {"version": "0.3.2"})
    assert workloads.bundle_supports_new_object_reanchor() is False
    monkeypatch.setattr(workloads, "bundle_for", lambda role: {"version": "0.3.3"})
    assert workloads.bundle_supports_new_object_reanchor() is True
    monkeypatch.setattr(workloads, "bundle_for", lambda role: None)
    assert workloads.bundle_supports_new_object_reanchor() is False


def test_the_route_answers_409_with_a_reason(env, monkeypatch):
    client, c = env
    monkeypatch.setattr(ts.workloads_view, "bundle_supports_new_object_reanchor", lambda: False)

    async def machine(*a, **k):
        return _on_machine()

    from occiplab_api.api.v1 import reanchors

    monkeypatch.setattr(reanchors, "resolve_placement", machine)
    res = client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(2)]})
    assert res.status_code == 409, res.text
    assert res.json()["code"] == "reanchor.machine_not_ready"
    assert "cloud" in res.json()["detail"]


# -- input and ownership ---------------------------------------------------------------


def test_another_jobs_object_is_a_404(env):
    client, c = env
    seed(c, "2002", states=(("7", "tracked"),))
    res = client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(7)]})
    assert res.status_code == 404 and res.json()["code"] == "reanchor.object_not_found"


def test_another_users_job_is_a_404(env):
    client, c = env
    seed(c, "3003", user_id=USER_ID_BASE + 9)
    assert client.post("/api/v1/jobs/3003/reanchors", json={"items": [_item(1)]}).status_code == 404


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e30"])
def test_a_box_that_is_not_a_finite_number_is_refused(env, value):
    client, c = env
    body = '{"items":[{"objectId":1,"startFrame":0,"bbox":{"x1":1,"y1":1,"x2":%s,"y2":20}}]}' % value
    res = client.post("/api/v1/jobs/1001/reanchors", content=body, headers={"content-type": "application/json"})
    assert res.status_code == 422, res.text
    assert _state(c, "1001", 1)[0] is TrackState.TRACKED


@pytest.mark.parametrize("object_id", [-1, 100001, 2**62])
def test_an_object_id_out_of_range_is_refused(env, object_id):
    client, c = env
    assert client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(object_id)]}).status_code == 422


def test_the_service_refuses_what_the_route_would(env):
    client, c = env
    service = c.services["tracking"]
    for bad in (
        [{"object_id": 1, "start_frame": 0, "bbox": {**BOX, "x2": float("inf")}}],
        [{"object_id": 1, "start_frame": 0, "bbox": {**BOX, "y2": float("nan")}}],
        [{"object_id": 2**40, "start_frame": 0, "bbox": dict(BOX)}],
    ):
        with pytest.raises(ValueError):
            asyncio.run(service.start_reanchors("1001", bad))
    assert _state(c, "1001", 1)[0] is TrackState.TRACKED


# -- two runs at once, a failed drop, and decisions after the check ------------------------


def test_a_second_start_while_one_runs_is_refused_and_leaves_the_first_alone(env):
    client, c = env
    assert client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(1)]}).status_code == 202
    held = c.object_repo.get("1001", 1)["heldBy"]
    second = client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(2)]})
    assert second.status_code == 409, second.text
    assert _state(c, "1001", 1)[0] is TrackState.TRACKING and c.object_repo.get("1001", 1)["heldBy"] == held
    assert _state(c, "1001", 2)[0] is TrackState.NEW
    assert "heldBy" not in c.object_repo.get("1001", 2)


def test_a_refused_start_gives_back_only_its_own_objects(env, monkeypatch):
    client, c = env
    service = c.services["tracking"]
    # Object 1 is held by some other run; a start for object 2 that is refused must not touch it.
    asyncio.run(service._objects.begin_tracking("1001", [1], "other-run"))

    async def refuse(*a, **k):
        raise RuntimeError("no room")

    monkeypatch.setattr(c.services["runs"], "start_run", refuse)
    with pytest.raises(Exception):  # the held object also makes the start a conflict; either way object 1 is not touched
        asyncio.run(service.start_reanchors("1001", _items(2)))
    assert _state(c, "1001", 1)[0] is TrackState.TRACKING
    assert c.object_repo.get("1001", 1)["heldBy"] == "other-run"


def test_a_run_ending_does_not_touch_objects_another_run_holds(env):
    client, c = env
    service = c.services["tracking"]
    assert client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(1)]}).status_code == 202
    asyncio.run(service._objects.begin_tracking("1001", [2], "other-run"))
    _finish(c, finished=False)
    assert _state(c, "1001", 1)[0] is TrackState.TRACKED
    assert _state(c, "1001", 2)[0] is TrackState.TRACKING


def test_a_failed_drop_does_not_undo_an_accepted_run(env, monkeypatch):
    client, c = env

    def boom(*a, **k):
        raise OSError("storage down")

    monkeypatch.setattr(ts.corrections, "apply_drop", boom)
    res = client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(1)]})
    assert res.status_code == 202, res.text
    assert res.json()["droppedCorrections"] == 0
    assert _state(c, "1001", 1)[0] is TrackState.TRACKING


def test_decisions_on_other_objects_survive_the_check_after_a_finished_re_anchor(env, monkeypatch):
    from types import SimpleNamespace

    client, c = env
    quality = c.services["quality"]
    dataset = c.settings.blob.dataset_container
    # Object 1 keeps its (older) tracking time, object 2 is re-anchored and tracked now.
    old = [{
        "frameId": "000001", "status": "accepted", "warnings": [],
        "errors": ["obj1: mask is extremely small (10 px)"],
    }, {
        "frameId": "000002", "status": "accepted", "warnings": [],
        "errors": ["obj2: large center jump (0.50)"],
    }]
    asyncio.run(quality.persist_reannotation("1001", {"checkedAt": "2026-11-15T00:00:00+00:00", "flaggedFrames": 2}, old, run_id="q0"))
    row = c.object_repo.get("1001", 2)
    row["trackState"], row["trackedAt"] = "tracked", "2026-11-14T00:00:00+00:00"
    c.object_repo.upsert(row)
    spawned = []
    monkeypatch.setattr(ts, "spawn", lambda coro, name=None: spawned.append(coro))
    assert client.post("/api/v1/jobs/1001/reanchors", json={"items": [_item(2)]}).status_code == 202
    c.blob_client.upload_bytes(json.dumps([{"object_id": 1}, {"object_id": 2}]).encode(), dataset, keys.dataset_key("1001", "objects.json"))
    c.blob_client.upload_bytes(b"png", dataset, keys.dataset_key("1001", "masks/000001_obj2.png"))
    _finish(c)
    assert len(spawned) == 1
    spawned[0].close()
    # The check the finished run starts reports the same findings again.
    result = {"total": 3, "good": 1, "bad": 2, "results": {
        "1": {"errors": ["obj1: mask is extremely small (9 px)"], "warnings": [], "frame_name": "000001"},
        "2": {"errors": ["obj2: large center jump (0.60)"], "warnings": [], "frame_name": "000002"},
    }}
    key = "scratch/850-result.json"
    c.blob_client.upload_bytes(json.dumps(result).encode(), dataset, key, "application/json")
    run = SimpleNamespace(job_id="1001", attempt_id="q1", result={"resultKey": key}, state=SimpleNamespace(value="COMPLETED"))
    asyncio.run(quality._on_run_completed(run))
    entry = asyncio.run(quality.get_reannotation("1001"))
    status = {i["frameId"]: i["status"] for i in entry["issues"]}
    assert status == {"000001": "accepted", "000002": "pending"}  # the re-anchored object is decided again, the other is kept
