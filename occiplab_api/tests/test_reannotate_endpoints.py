"""Regression tests for the Re-annotate 404 endpoints (Issues 7 & 8).



These cover the two endpoints the Re-annotate page drives, using datasets
seeded into Blob Storage so the production data path is exercised:


Issue 7 — ``POST /quality-check/issues/{frame_id}/action``

  * ``ignored`` / ``not_visible`` on a flagged frame with a real dataset

    returns 200 and rewrites ``review/exclusions.json`` + removes masks/labels;

  * the two data-path 404s ("Issue not found", "Annotated dataset not found")

    are asserted so a regression that 404s a *valid* action is caught.



Issue 8 — ``POST /tracking/jobs/{id}/reanchor`` +

          ``GET /tracking/reanchors/{operation_id}``

  * a re-anchor on a completed job with a real dataset returns an operationId

    and writes the worker request file;

  * polling returns queued -> running -> completed (mocked worker result, no

    GPU);

  * the 404 paths (missing job, missing dataset, unknown object, unknown

    operation) are asserted.



The worker-control queue and temporary staged datasets remain in temporary
directories; Blob Storage is the sole durable source.
"""



import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

VALID_OBJECT = {

    "object_id": 1,

    "class_id": 0,

    "class_name": "player",

    "start_frame": 0,

    "start_time": 0.0,

    "initial_bbox": {"x1": 10, "y1": 10, "x2": 50, "y2": 60},

}





# ---------------------------------------------------------------------------

# Fixtures

# ---------------------------------------------------------------------------



@pytest.fixture()

def env(fake_container):

    """Yield (TestClient, container, upload_root, runs): ``runs`` is the in-memory run service."""

    from pathlib import Path

    from occiplab_api.main import app



    upload_root = Path(fake_container.settings.upload_dir)


    with TestClient(app) as client:

        yield client, fake_container, upload_root, fake_container.services["runs"]





def _make_mask(path, box, size=(64, 64)):

    """Write a small binary mask PNG with a solid rectangle at ``box``."""

    img = Image.new("L", size, 0)

    x1, y1, x2, y2 = box

    for y in range(max(0, y1), min(size[1], y2)):

        for x in range(max(0, x1), min(size[0], x2)):

            img.putpixel((x, y), 255)

    img.save(path)





def _build_dataset(dataset_dir, objects, frames, size=(64, 64)):

    """Write a realistic SAM2 dataset: masks/, labels/, objects.json, previews/.



    ``objects`` is a list of dicts (the objects.json manifest). ``frames`` is

    the list of frame indices that get a mask for object 1.

    """

    masks_dir = dataset_dir / "masks"

    labels_dir = dataset_dir / "labels"

    previews_dir = dataset_dir / "previews"

    for d in (masks_dir, labels_dir, previews_dir):

        d.mkdir(parents=True, exist_ok=True)



    # A 300x200 mask for object 1 on each frame (well above MIN_MASK_PIXELS).

    box = (10, 10, 40, 40)

    for frame in frames:

        frame_name = f"{frame:06d}"

        _make_mask(masks_dir / f"{frame_name}_obj1.png", box, size)

        # YOLO label: class 0, center + size normalized.

        # box (10,10)-(40,40) in a 64x64 frame:

        cx = (10 + 40 + 1) / 2 / 64

        cy = (10 + 40 + 1) / 2 / 64

        w = (40 - 10 + 1) / 64

        h = (40 - 10 + 1) / 64

        (labels_dir / f"{frame_name}.txt").write_text(

            f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n", encoding="utf-8"

        )

        # A preview so the quality worker can read the frame size.

        Image.new("RGB", (64, 64), (128, 128, 128)).save(

            previews_dir / f"{frame_name}.jpg"

        )



    (dataset_dir / "objects.json").write_text(

        json.dumps(objects, indent=2), encoding="utf-8"

    )





def _seed_completed_job(container, job_id, upload_root, objects):

    from cvf_core.domain.models import ObjectTrack, TrackingJob, TrackingJobStatus
    from occiplab_api.storage import entities



    dataset_dir = upload_root / "tracking" / job_id

    dataset_dir.mkdir(parents=True, exist_ok=True)

    _build_dataset(

        dataset_dir,

        objects,

        frames=[0, 1, 2],

    )

    job = TrackingJob(

        job_id=job_id,

        video_file="v.mp4",
        output_dir=f"blob://{container.settings.blob.dataset_container}/{job_id}/",
        status=TrackingJobStatus.COMPLETED,

        objects=[ObjectTrack.from_dict(o) for o in objects],

        model_id="base_plus",

        created_at="2026-01-01T00:00:00+00:00",

        updated_at="2026-01-01T00:00:00+00:00",

    )

    container.job_repo.upsert(entities.job_to_entity(job))

    for o in objects:
        tracked = ObjectTrack.from_dict(o)
        tracked.track_state = "tracked"  # the dataset was built by a finished run
        container.object_repo.upsert(entities.object_to_entity(job_id, tracked))
    container.staging.publish_directory(
        container.settings.blob.dataset_container,
        f"{job_id}/",
        dataset_dir,
    )
    return container.staging.stage_dataset(job_id)




# ---------------------------------------------------------------------------

# Issue 7 — quality-check action endpoint

# ---------------------------------------------------------------------------



OBJECTS = [

    {

        "object_id": 1,

        "class_id": 0,

        "class_name": "player",

        "start_frame": 0,

        "end_frame": 9,

        "initial_bbox": {"x1": 10, "y1": 10, "x2": 40, "y2": 40},

    }

]





def _flag_frame(client, job_id, dataset_dir, frame=0):

    """Run the real quality check so frame 0 is flagged, then return its frameId.



    We force a flag by making the mask on ``frame`` tiny (below

    MIN_MASK_PIXELS) so the check reports an error for that frame.

    """

    from PIL import Image as _Image



    # Shrink frame 0's mask to a 5x5 block -> "extremely small" error.

    tiny = _Image.new("L", (64, 64), 0)

    for y in range(10, 15):

        for x in range(10, 15):

            tiny.putpixel((x, y), 255)

    tiny.save(dataset_dir / "masks" / f"{frame:06d}_obj1.png")

    container = client.app.state.container
    container.staging.publish_directory(
        container.settings.blob.dataset_container,
        f"{job_id}/",
        dataset_dir,
    )

    started = client.post(f"/api/v1/jobs/{job_id}/quality-checks")
    assert started.status_code == 202, started.text
    import time

    deadline = time.time() + 15
    view = client.get(started.headers["location"]).json()
    while view["state"] not in ("COMPLETED", "FAILED", "CANCELLED") and time.time() < deadline:
        time.sleep(0.1)
        view = client.get(started.headers["location"]).json()
    assert view["state"] == "COMPLETED", view
    page = client.get(f"/api/v1/jobs/{job_id}/quality-issues").json()
    # The flagged frame's frameId is zero-padded to 6 digits.
    assert f"{frame:06d}" in [i["frameId"] for i in page["items"]]
    return f"{frame:06d}"





def _blob_has(container, job_id, relative):
    from cvf_core.blob import keys

    return (
        container.blob_client.get_size(
            container.settings.blob.dataset_container, keys.dataset_key(job_id, relative)
        )
        is not None
    )


def _ids(op_id):
    attempt, job_id = op_id.removeprefix("reanchor-").split("-", 1)
    return job_id, attempt


def _claim(runs, op_id):
    """A worker picks the re-anchor up (it is now running)."""
    import asyncio

    job_id, attempt = _ids(op_id)
    asyncio.run(runs.claim(job_id, attempt, "w1", 1))
    asyncio.run(runs.heartbeat(job_id, attempt, "w1", stage="tracking", progress=10.0))


def _finish(runs, op_id, ok):
    """The claimed worker reports success or failure."""
    import asyncio

    job_id, attempt = _ids(op_id)
    if ok:
        asyncio.run(runs.complete(job_id, attempt, "w1", {}))
    else:
        asyncio.run(runs.fail(job_id, attempt, "w1", safe_message="boom: CUDA OOM", retryable=False))


def test_read_mask_centroid_matches_argwhere_and_threshold_is_shared(tmp_path):
    """Centroid without the N x 2 array, same value as before."""
    import numpy as np
    from PIL import Image

    from occiplab_api.services.quality_service import _read_mask

    arr = np.zeros((40, 60), dtype=np.uint8)
    arr[10:20, 30:50] = 255
    path = tmp_path / "m.png"
    Image.fromarray(arr).save(path)

    stats = _read_mask(path)
    expected = tuple(float(v) for v in np.argwhere(arr > 0).mean(axis=0))
    assert stats["pixels"] == 200
    assert stats["center"] == pytest.approx(expected)

    Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(path)
    assert _read_mask(path)["center"] is None


def test_v1_reanchor_start_and_status(env):
    client, container, upload_root, runs = env
    _seed_completed_job(container, "job-v1", upload_root, OBJECTS)
    body = {"items": [{"objectId": 1, "startFrame": 5, "bbox": {"x1": 5, "y1": 5, "x2": 40, "y2": 40}}]}
    res = client.post("/api/v1/jobs/job-v1/reanchors", json=body)
    assert res.status_code == 202, res.text
    op = res.json()["operationId"]
    assert res.json()["status"] == "QUEUED"
    assert res.headers["location"] == f"/api/v1/jobs/job-v1/reanchors/{op}"
    _claim(runs, op)
    _finish(runs, op, True)
    assert client.get(res.headers["location"]).json()["status"] == "COMPLETED"
    # An operation id is only valid under its own job.
    assert client.get(f"/api/v1/jobs/other/reanchors/{op}").status_code == 404
    assert client.post("/api/v1/jobs/job-v1/reanchors", json={**body, "extra": 1}).status_code == 422


def test_v1_run_a_check_then_list_filter_and_page_the_flagged_frames(env):
    client, container, upload_root, _ = env
    dataset_dir = _seed_completed_job(container, "job-q1", upload_root, OBJECTS)
    frame_id = _flag_frame(client, "job-q1", dataset_dir, frame=1)

    started = client.post("/api/v1/jobs/job-q1/quality-checks")
    assert started.status_code == 202, started.text
    run_id = started.json()["runId"]
    assert started.headers["location"] == f"/api/v1/jobs/job-q1/quality-checks/{run_id}"

    # The media worker (an in-process one in tests) finishes the run.
    import time

    deadline = time.time() + 15
    view = client.get(started.headers["location"]).json()
    while view["state"] not in ("COMPLETED", "FAILED", "CANCELLED") and time.time() < deadline:
        time.sleep(0.1)
        view = client.get(started.headers["location"]).json()
    assert view["state"] == "COMPLETED", view
    assert view["issueCount"] >= 1 and "summary" in view
    # Another check can start once this one is done; an unknown id is a 404.
    assert client.get("/api/v1/jobs/job-q1/quality-checks/nope").status_code == 404

    page = client.get("/api/v1/jobs/job-q1/quality-issues").json()
    assert page["total"] >= 1 and any(i["frameId"] == frame_id for i in page["items"])
    assert page["nextCursor"] is None
    # Filtering by state, and an empty page for a state nothing is in.
    assert client.get("/api/v1/jobs/job-q1/quality-issues", params={"status": "ignored"}).json()["items"] == []
    assert client.get("/api/v1/jobs/job-q1/quality-issues", params={"status": "bogus"}).status_code == 422
    # Paging by one.
    first = client.get("/api/v1/jobs/job-q1/quality-issues", params={"limit": 1}).json()
    assert len(first["items"]) == 1
    if page["total"] > 1:
        assert first["nextCursor"]
        second = client.get("/api/v1/jobs/job-q1/quality-issues", params={"limit": 1, "cursor": first["nextCursor"]}).json()
        assert second["items"][0]["frameId"] != first["items"][0]["frameId"]


def test_v1_ignore_restore_and_reset_flagged_frames(env):
    client, container, upload_root, _ = env
    dataset_dir = _seed_completed_job(container, "job-q2", upload_root, OBJECTS)
    frame_id = _flag_frame(client, "job-q2", dataset_dir, frame=1)
    url = "/api/v1/jobs/job-q2/quality-issues"

    ignored = client.patch(url, json={"action": "ignore", "frameIds": [frame_id]})
    assert ignored.status_code == 200 and ignored.json()["applied"] == [frame_id]
    assert [i["frameId"] for i in client.get(url, params={"status": "ignored"}).json()["items"]] == [frame_id]

    restored = client.patch(url, json={"action": "restore", "frameIds": [frame_id]})
    assert restored.json()["applied"] == [frame_id]
    assert client.get(url, params={"status": "ignored"}).json()["items"] == []

    client.patch(url, json={"action": "accept", "frameIds": [frame_id]})
    assert [i["frameId"] for i in client.get(url, params={"status": "accepted"}).json()["items"]] == [frame_id]

    reset = client.patch(url, json={"action": "reset"})
    assert reset.status_code == 200 and frame_id in reset.json()["applied"]
    assert client.get(url, params={"status": "accepted"}).json()["items"] == []


def test_v1_quality_actions_validate_their_input(env):
    client, container, upload_root, _ = env
    dataset_dir = _seed_completed_job(container, "job-q3", upload_root, OBJECTS)
    frame_id = _flag_frame(client, "job-q3", dataset_dir, frame=1)
    url = "/api/v1/jobs/job-q3/quality-issues"
    assert client.patch(url, json={"action": "ignore", "frameIds": []}).status_code == 400
    assert client.patch(url, json={"action": "explode", "frameIds": [frame_id]}).status_code == 422
    assert client.patch(url, json={"action": "ignore", "frameIds": [frame_id], "extra": 1}).status_code == 422
    # Marking an object not visible needs to say which object.
    assert client.patch(url, json={"action": "mark-not-visible", "frameIds": [frame_id]}).status_code == 400
    ok = client.patch(url, json={"action": "mark-not-visible", "frameIds": [frame_id], "objectId": 1})
    assert ok.status_code == 200 and ok.json()["applied"] == [frame_id]


def test_v1_quality_endpoints_are_owner_only_and_empty_before_a_check(env):

    client, container, upload_root, _ = env
    _seed_completed_job(container, "job-q4", upload_root, OBJECTS)
    empty = client.get("/api/v1/jobs/job-q4/quality-issues").json()
    assert empty == {"summary": None, "items": [], "total": 0, "nextCursor": None}
    # Another user's job and an unknown job look the same.
    assert client.post("/api/v1/jobs/no-such-job/quality-checks").status_code == 404
    assert client.get("/api/v1/jobs/no-such-job/quality-issues").status_code == 404
    assert client.patch("/api/v1/jobs/no-such-job/quality-issues", json={"action": "reset"}).status_code == 404


TWO_OBJECTS = OBJECTS + [{
    "object_id": 2, "class_id": 1, "class_name": "ball", "start_frame": 0, "end_frame": 9,
    "initial_bbox": {"x1": 60, "y1": 20, "x2": 90, "y2": 50},
}]


def _item(object_id, frame=5):
    return {"objectId": object_id, "startFrame": frame, "bbox": {"x1": 5, "y1": 5, "x2": 40, "y2": 40}}


def test_v1_reanchoring_several_objects_is_one_queued_operation(env):
    import asyncio

    from cvf_core.queue.messages import JobKind

    client, container, upload_root, runs = env
    _seed_completed_job(container, "job-b1", upload_root, TWO_OBJECTS)

    res = client.post("/api/v1/jobs/job-b1/reanchors", json={"items": [_item(1), _item(2, 7)]})
    assert res.status_code == 202, res.text
    assert res.json()["status"] == "QUEUED"
    queued = [r for r in asyncio.run(runs.list_for_job("job-b1")) if r.kind is JobKind.REANCHOR_RUN]
    assert len(queued) == 1  # one operation, not one per object
    request = asyncio.run(runs.read_request(queued[0]))
    assert [(i["object_id"], i["start_frame"]) for i in request["items"]] == [(1, 5), (2, 7)]
    assert [i["class_id"] for i in request["items"]] == [0, 1]
    # The single-object fields still describe the first item, for older workers.
    assert request["object_id"] == 1 and request["start_frame"] == 5


def test_v1_reanchor_batch_rules(env):
    client, container, upload_root, _ = env
    _seed_completed_job(container, "job-b2", upload_root, TWO_OBJECTS)
    url = "/api/v1/jobs/job-b2/reanchors"
    assert client.post(url, json={"items": []}).status_code == 422
    assert client.post(url, json={"items": [_item(1)] * 51}).status_code == 422
    assert client.post(url, json={"items": [_item(1), _item(1, 6)]}).status_code == 422
    assert client.post(url, json={"items": [_item(99)]}).status_code == 404
    assert client.post(url, json={"items": [_item(1), _item(2)]}).status_code == 202
    # The objects of a running re-anchor are busy: nothing else may start on them until it ends.
    assert client.post(url, json={"items": [_item(1)]}).status_code == 409
    import asyncio

    from occiplab_api.draft_state import TrackState

    asyncio.run(container.services["objects"].set_states("job-b2", [1, 2], TrackState.TRACKED))  # the run ended
    bad_box = _item(1)
    bad_box["bbox"] = {"x1": 10, "y1": 10, "x2": 5, "y2": 5}
    assert client.post(url, json={"items": [bad_box]}).status_code == 400


def test_v1_quality_check_without_a_dataset_is_a_404_and_does_not_queue(env):
    client, container, upload_root, runs = env
    import asyncio

    _seed_completed_job(container, "job-q9", upload_root, OBJECTS)
    for blob in container.blob_client.list_blobs(container.settings.blob.dataset_container, "job-q9/"):
        container.blob_client.delete_prefix(container.settings.blob.dataset_container, blob["name"])
    res = client.post("/api/v1/jobs/job-q9/quality-checks")
    assert res.status_code == 404
    assert asyncio.run(runs.list_for_job("job-q9")) == []


def test_v1_a_reanchored_frame_leaves_the_to_check_list(env):
    client, container, upload_root, _ = env
    dataset_dir = _seed_completed_job(container, "job-q3", upload_root, OBJECTS)
    frame_id = _flag_frame(client, "job-q3", dataset_dir, frame=1)
    url = "/api/v1/jobs/job-q3/quality-issues"
    pending = lambda: [i["frameId"] for i in client.get(url, params={"status": "pending"}).json()["items"]]
    before = pending()
    assert frame_id in before

    done = client.patch(url, json={"action": "mark-reannotated", "frameIds": [frame_id]})
    assert done.status_code == 200 and done.json()["applied"] == [frame_id]
    assert pending() == [f for f in before if f != frame_id]
    assert [i["frameId"] for i in client.get(url, params={"status": "reannotated"}).json()["items"]] == [frame_id]


# ---------------------------------------------------------------------------
# What the reviewer actions do to the dataset (ported from the old per-route tests)
# ---------------------------------------------------------------------------

def _exclusions(dataset_dir):
    path = dataset_dir / "review" / "exclusions.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"ignoredFrames": [], "notVisible": {}}


def _patch(client, job, body):
    return client.patch(f"/api/v1/jobs/{job}/quality-issues", json=body)


def _run_check(client, job):
    import time

    started = client.post(f"/api/v1/jobs/{job}/quality-checks")
    assert started.status_code == 202, started.text
    deadline = time.time() + 15
    view = client.get(started.headers["location"]).json()
    while view["state"] not in ("COMPLETED", "FAILED", "CANCELLED") and time.time() < deadline:
        time.sleep(0.1)
        view = client.get(started.headers["location"]).json()
    assert view["state"] == "COMPLETED", view


def _status_of(client, job, frame_id):
    items = client.get(f"/api/v1/jobs/{job}/quality-issues", params={"limit": 200}).json()["items"]
    return next(i["status"] for i in items if i["frameId"] == frame_id)


def test_v1_ignoring_a_frame_only_flags_it_until_the_next_check(env):
    client, container, upload_root, _ = env
    dataset_dir = _seed_completed_job(container, "job-ig", upload_root, OBJECTS)
    frame_id = _flag_frame(client, "job-ig", dataset_dir, frame=1)
    mask, label = dataset_dir / "masks" / f"{frame_id}_obj1.png", dataset_dir / "labels" / f"{frame_id}.txt"

    res = _patch(client, "job-ig", {"action": "ignore", "frameIds": [frame_id]})
    assert res.status_code == 200 and res.json()["applied"] == [frame_id]
    assert int(frame_id) in _exclusions(dataset_dir)["ignoredFrames"]
    assert mask.exists() and label.exists()  # flag-only: the files go when the next check materialises it
    assert _status_of(client, "job-ig", frame_id) == "ignored"


def test_v1_not_visible_needs_a_known_object_and_records_it_on_the_frame(env):
    client, container, upload_root, _ = env
    dataset_dir = _seed_completed_job(container, "job-nv", upload_root, OBJECTS)
    frame_id = _flag_frame(client, "job-nv", dataset_dir, frame=2)

    assert _patch(client, "job-nv", {"action": "mark-not-visible", "frameIds": [frame_id]}).status_code == 400  # no object given
    ok = _patch(client, "job-nv", {"action": "mark-not-visible", "frameIds": [frame_id], "objectId": 1})
    assert ok.status_code == 200
    assert 1 in _exclusions(dataset_dir)["notVisible"][str(int(frame_id))]
    assert _status_of(client, "job-nv", frame_id) == "not_visible"


def test_v1_a_frame_that_was_never_flagged_can_still_be_ignored_from_review(env):
    client, container, upload_root, _ = env
    dataset_dir = _seed_completed_job(container, "job-any", upload_root, OBJECTS)
    _flag_frame(client, "job-any", dataset_dir, frame=1)
    res = _patch(client, "job-any", {"action": "ignore", "frameIds": ["000000"]})
    assert res.status_code == 200 and 0 in _exclusions(dataset_dir)["ignoredFrames"]
    assert _status_of(client, "job-any", "000000") == "ignored"


def test_v1_bulk_actions_apply_to_every_listed_frame_and_skip_unknown_ones_for_accept(env):
    client, container, upload_root, _ = env
    dataset_dir = _seed_completed_job(container, "job-bulk", upload_root, OBJECTS)
    frame_id = _flag_frame(client, "job-bulk", dataset_dir, frame=1)
    done = _patch(client, "job-bulk", {"action": "accept", "frameIds": [frame_id, "000099"]})
    assert done.status_code == 200
    assert done.json()["applied"] == [frame_id] and done.json()["skipped"] == ["000099"]
    assert _status_of(client, "job-bulk", frame_id) == "accepted"
    assert _patch(client, "job-bulk", {"action": "accept", "frameIds": ["000098"]}).status_code == 404  # nothing to apply


def test_v1_restoring_clears_the_exclusion_and_returns_the_frame_to_pending(env):
    client, container, upload_root, _ = env
    dataset_dir = _seed_completed_job(container, "job-rest", upload_root, OBJECTS)
    frame_id = _flag_frame(client, "job-rest", dataset_dir, frame=1)
    _patch(client, "job-rest", {"action": "ignore", "frameIds": [frame_id]})
    assert int(frame_id) in _exclusions(dataset_dir)["ignoredFrames"]
    res = _patch(client, "job-rest", {"action": "restore", "frameIds": [frame_id]})
    assert res.status_code == 200 and res.json()["applied"] == [frame_id]
    assert int(frame_id) not in _exclusions(dataset_dir)["ignoredFrames"]
    assert _status_of(client, "job-rest", frame_id) == "pending"
    assert _patch(client, "job-rest", {"action": "restore", "frameIds": ["000090"]}).status_code == 404


def test_v1_restoring_one_object_leaves_the_others_not_visible(env):
    client, container, upload_root, _ = env
    dataset_dir = _seed_completed_job(container, "job-obj", upload_root, TWO_OBJECTS)
    frame_id = _flag_frame(client, "job-obj", dataset_dir, frame=1)
    for object_id in (1, 2):
        _patch(client, "job-obj", {"action": "mark-not-visible", "frameIds": [frame_id], "objectId": object_id})
    assert sorted(_exclusions(dataset_dir)["notVisible"][str(int(frame_id))]) == [1, 2]
    _patch(client, "job-obj", {"action": "restore", "frameIds": [frame_id], "objectId": 1})
    assert _exclusions(dataset_dir)["notVisible"][str(int(frame_id))] == [2]


def test_v1_resetting_clears_every_exclusion_and_returns_issues_to_pending(env):
    client, container, upload_root, _ = env
    dataset_dir = _seed_completed_job(container, "job-reset", upload_root, OBJECTS)
    frame_id = _flag_frame(client, "job-reset", dataset_dir, frame=1)
    _patch(client, "job-reset", {"action": "ignore", "frameIds": [frame_id]})
    _patch(client, "job-reset", {"action": "mark-not-visible", "frameIds": ["000002"], "objectId": 1})
    res = _patch(client, "job-reset", {"action": "reset"})
    assert res.status_code == 200
    exclusions = _exclusions(dataset_dir)
    assert exclusions["ignoredFrames"] == [] and exclusions["notVisible"] == {}
    # The check itself is gone: the job is back to "quality check required", not "all frames pending".
    page = client.get("/api/v1/jobs/job-reset/quality-issues").json()
    assert page["summary"] is None and page["items"] == []


def test_the_quality_check_is_refused_until_tracking_has_finished(env):
    from cvf_core.domain.models import TrackingJobStatus

    client, container, upload_root, _ = env
    _seed_completed_job(container, "job-half", upload_root, OBJECTS)
    import asyncio

    service = container.services["job"]
    job = asyncio.run(service.get_job("job-half"))
    job.status = TrackingJobStatus.TRACKING  # a run that is still building the dataset
    asyncio.run(service.persist(job))
    res = client.post("/api/v1/jobs/job-half/quality-checks")
    assert res.status_code == 409 and res.json()["code"] == "quality.tracking_incomplete"


def test_the_quality_check_is_refused_when_no_object_has_results(env):
    import asyncio

    from occiplab_api.draft_state import TrackState

    client, container, upload_root, _ = env
    _seed_completed_job(container, "job-none", upload_root, OBJECTS)
    asyncio.run(container.services["objects"].set_states("job-none", [o["object_id"] for o in OBJECTS], TrackState.NEW))
    res = client.post("/api/v1/jobs/job-none/quality-checks")
    assert res.status_code == 409 and res.json()["code"] == "quality.tracking_incomplete"


def test_a_failed_run_leaves_the_other_objects_checkable(env):
    """A run that failed for some objects does not stop the check of the objects that still have results."""
    import asyncio

    from cvf_core.domain.models import TrackingJobStatus

    client, container, upload_root, _ = env
    _seed_completed_job(container, "job-fail", upload_root, OBJECTS)
    service = container.services["job"]
    job = asyncio.run(service.get_job("job-fail"))
    job.status = TrackingJobStatus.FAILED
    asyncio.run(service.persist(job))
    assert client.post("/api/v1/jobs/job-fail/quality-checks").status_code != 409


def test_stopping_or_failing_a_run_removes_its_partial_results(env):
    import asyncio

    client, container, upload_root, _ = env
    dataset_dir = _seed_completed_job(container, "job-stop", upload_root, OBJECTS)
    _flag_frame(client, "job-stop", dataset_dir, frame=1)
    assert client.get("/api/v1/jobs/job-stop/quality-issues").json()["summary"] is not None
    asyncio.run(container.services["tracking"].reset_results("job-stop"))
    assert client.get("/api/v1/jobs/job-stop/quality-issues").json()["summary"] is None
    assert container.blob_client.list_blobs(container.settings.blob.dataset_container, "job-stop/") == []


def test_v1_a_later_check_never_deletes_files_and_keeps_the_exclusions(env):
    """Checks are non-destructive: an ignored frame stays excluded (applied when training data is built) and its files stay put."""
    client, container, upload_root, _ = env
    dataset_dir = _seed_completed_job(container, "job-mat", upload_root, OBJECTS)
    frame_id = _flag_frame(client, "job-mat", dataset_dir, frame=1)
    _patch(client, "job-mat", {"action": "ignore", "frameIds": [frame_id]})
    _run_check(client, "job-mat")
    assert (dataset_dir / "labels" / f"{frame_id}.txt").exists()
    assert int(frame_id) in _exclusions(dataset_dir)["ignoredFrames"]


# ---------------------------------------------------------------------------
# Findings as data, and a decision for each one (#848)
# ---------------------------------------------------------------------------

def _findings(client, job, frame_id):
    items = client.get(f"/api/v1/jobs/{job}/quality-issues", params={"limit": 200}).json()["items"]
    return next(i for i in items if i["frameId"] == frame_id)


def _two_objects_on_one_frame(client, container, upload_root, job):
    """Object 1's mask is tiny and object 2 has no mask on frame 1: two objects flagged on one frame."""
    dataset_dir = _seed_completed_job(container, job, upload_root, TWO_OBJECTS)
    frame_id = _flag_frame(client, job, dataset_dir, frame=1)
    issue = _findings(client, job, frame_id)
    codes = {(f["objectId"], f["code"]) for f in issue["findings"]}
    assert {(1, "mask_too_small"), (2, "mask_missing")} <= codes
    return dataset_dir, frame_id, issue


def test_findings_come_with_an_id_object_code_severity_and_text(env):
    client, container, upload_root, _ = env
    _, frame_id, issue = _two_objects_on_one_frame(client, container, upload_root, "job-f1")
    first = issue["findings"][0]
    assert set(first) == {"id", "objectId", "code", "severity", "text", "status"}
    assert first["status"] == "pending" and first["severity"] == "error"
    assert len({f["id"] for f in issue["findings"]}) == len(issue["findings"])
    assert issue["errors"]  # the sentences stay as they were


def test_accepting_one_of_two_flagged_objects_leaves_the_frame_pending_and_publishing_blocked(env):
    client, container, upload_root, _ = env
    _, frame_id, issue = _two_objects_on_one_frame(client, container, upload_root, "job-f2")
    one = next(f for f in issue["findings"] if f["objectId"] == 1)
    two = next(f for f in issue["findings"] if f["objectId"] == 2)

    res = _patch(client, "job-f2", {"action": "accept", "findingIds": [one["id"]]})
    assert res.status_code == 200 and res.json()["applied"] == [one["id"]]
    after = _findings(client, "job-f2", frame_id)
    assert after["status"] == "pending"
    assert {f["id"]: f["status"] for f in after["findings"]}[one["id"]] == "accepted"
    assert {f["id"]: f["status"] for f in after["findings"]}[two["id"]] == "pending"
    check = client.get("/api/v1/jobs/job-f2/publish-check").json()
    assert check["ready"] is False and bool(check["blockers"])

    rest = [f["id"] for f in issue["findings"] if f["id"] != one["id"]]
    _patch(client, "job-f2", {"action": "accept", "findingIds": rest[:-1]})
    assert _findings(client, "job-f2", frame_id)["status"] == "pending"  # one is still undecided
    _patch(client, "job-f2", {"action": "accept", "findingIds": rest[-1:]})
    assert _findings(client, "job-f2", frame_id)["status"] == "accepted"
    # Taking one decision back reopens the frame.
    _patch(client, "job-f2", {"action": "restore", "findingIds": [two["id"]]})
    assert _findings(client, "job-f2", frame_id)["status"] == "pending"


def test_an_unknown_finding_id_is_a_404_and_writes_nothing(env):
    client, container, upload_root, _ = env
    dataset_dir, frame_id, issue = _two_objects_on_one_frame(client, container, upload_root, "job-f3")
    real = issue["findings"][0]["id"]
    before = client.get("/api/v1/jobs/job-f3/quality-issues", params={"limit": 200}).json()
    for action in ("accept", "ignore", "mark-not-visible", "restore"):
        body = {"action": action, "findingIds": [real, "000001.9.mask_missing"]}
        assert _patch(client, "job-f3", body).status_code == 404, action
    assert client.get("/api/v1/jobs/job-f3/quality-issues", params={"limit": 200}).json() == before
    assert not (dataset_dir / "review" / "exclusions.json").exists()


def test_a_finding_of_another_job_is_not_found_in_this_one(env):
    client, container, upload_root, _ = env
    _, _, issue_a = _two_objects_on_one_frame(client, container, upload_root, "job-f4a")
    _two_objects_on_one_frame(client, container, upload_root, "job-f4b")
    # Same frame, object and code make the same id, and it is looked up in this job only: a job without the check has none.
    _seed_completed_job(container, "job-f4c", upload_root, TWO_OBJECTS)
    res = _patch(client, "job-f4c", {"action": "accept", "findingIds": [issue_a["findings"][0]["id"]]})
    assert res.status_code == 404


def test_findings_and_frames_are_bounded(env):
    client, container, upload_root, _ = env
    _two_objects_on_one_frame(client, container, upload_root, "job-f5")
    assert _patch(client, "job-f5", {"action": "accept", "findingIds": ["a"] * 1001}).status_code == 422
    assert _patch(client, "job-f5", {"action": "accept", "frameIds": ["000001"] * 1001}).status_code == 422
    assert _patch(client, "job-f5", {"action": "accept", "findingIds": ["x" * 81]}).status_code == 422
    assert _patch(client, "job-f5", {"action": "accept", "findingIds": ["a b/../"]}).status_code == 422
    assert _patch(client, "job-f5", {"action": "accept", "frameIds": ["../etc"]}).status_code == 422
    assert _patch(client, "job-f5", {"action": "accept", "frameIds": ["1" * 13]}).status_code == 422
    assert _patch(client, "job-f5", {"action": "accept", "findingIds": []}).status_code == 400
    assert _patch(client, "job-f5", {"action": "accept", "findingIds": ["a"], "frameIds": ["000001"]}).status_code == 400


def test_ignoring_a_finding_leaves_out_the_whole_frame_and_so_does_its_undo(env):
    client, container, upload_root, _ = env
    dataset_dir, frame_id, issue = _two_objects_on_one_frame(client, container, upload_root, "job-f6")
    one = next(f for f in issue["findings"] if f["objectId"] == 1)
    two = next(f for f in issue["findings"] if f["objectId"] == 2)
    assert _patch(client, "job-f6", {"action": "ignore", "findingIds": [one["id"]]}).status_code == 200
    assert int(frame_id) in _exclusions(dataset_dir)["ignoredFrames"]
    assert _findings(client, "job-f6", frame_id)["status"] == "ignored"
    # Undoing it on the other finding brings the whole frame back.
    assert _patch(client, "job-f6", {"action": "restore", "findingIds": [two["id"]]}).status_code == 200
    assert int(frame_id) not in _exclusions(dataset_dir)["ignoredFrames"]
    assert _findings(client, "job-f6", frame_id)["status"] == "pending"


def test_marking_an_object_not_visible_does_not_bring_back_an_ignored_frame(env):
    client, container, upload_root, _ = env
    dataset_dir = _seed_completed_job(container, "job-f7", upload_root, OBJECTS)
    frame_id = _flag_frame(client, "job-f7", dataset_dir, frame=1)
    _patch(client, "job-f7", {"action": "ignore", "frameIds": [frame_id]})
    _patch(client, "job-f7", {"action": "mark-not-visible", "frameIds": [frame_id], "objectId": 1})
    exclusions = _exclusions(dataset_dir)
    assert int(frame_id) in exclusions["ignoredFrames"] and 1 in exclusions["notVisible"][str(int(frame_id))]
    assert _status_of(client, "job-f7", frame_id) == "ignored"


def test_apply_frame_actions_not_visible_keeps_an_ignored_frame_ignored(env):
    from occiplab_api.services.quality_service import QualityService

    _, container, upload_root, _ = env
    dataset_dir = upload_root / "tracking" / "job-f8"
    dataset_dir.mkdir(parents=True)
    service = QualityService(container)
    service.apply_frame_actions(dataset_dir, [("000003", "ignored", None)])
    service.apply_frame_actions(dataset_dir, [("000003", "not_visible", 1)])
    assert _exclusions(dataset_dir)["ignoredFrames"] == [3]


def test_an_old_client_that_sends_only_frame_ids_behaves_as_before(env):
    client, container, upload_root, _ = env
    dataset_dir, frame_id, issue = _two_objects_on_one_frame(client, container, upload_root, "job-f9")
    res = _patch(client, "job-f9", {"action": "accept", "frameIds": [frame_id]})
    assert res.status_code == 200 and res.json()["applied"] == [frame_id]
    done = _findings(client, "job-f9", frame_id)
    assert done["status"] == "accepted" and {f["status"] for f in done["findings"]} == {"accepted"}
    assert _patch(client, "job-f9", {"action": "restore", "frameIds": [frame_id]}).status_code == 200
    assert {f["status"] for f in _findings(client, "job-f9", frame_id)["findings"]} == {"pending"}


def test_two_decisions_at_the_same_time_are_both_kept(env):
    import concurrent.futures

    client, container, upload_root, _ = env
    _, frame_id, issue = _two_objects_on_one_frame(client, container, upload_root, "job-f10")
    ids = [f["id"] for f in issue["findings"][:2]]
    assert len(ids) == 2
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda fid: _patch(client, "job-f10", {"action": "accept", "findingIds": [fid]}), ids))
    assert [r.status_code for r in results] == [200, 200]
    statuses = {f["id"]: f["status"] for f in _findings(client, "job-f10", frame_id)["findings"]}
    assert all(statuses[fid] == "accepted" for fid in ids)


def test_an_old_record_takes_each_finding_status_from_its_frame():
    from occiplab_api.services.quality_findings import findings_of

    old = {"frameId": "000004", "errors": ["obj1: mask is extremely small (3 px)", "obj2: no mask found but object is expected to be visible"],
           "warnings": [], "status": "accepted"}
    assert [f["status"] for f in findings_of(old)] == ["accepted", "accepted"]
    assert [f["status"] for f in findings_of({**old, "status": "pending"})] == ["pending", "pending"]


def test_ignoring_or_hiding_on_an_unknown_frame_or_object_writes_nothing(env):
    client, container, upload_root, _ = env
    dataset_dir = _seed_completed_job(container, "job-g1", upload_root, OBJECTS)
    frame_id = _flag_frame(client, "job-g1", dataset_dir, frame=1)
    before = client.get("/api/v1/jobs/job-g1/quality-issues", params={"limit": 200}).json()
    assert _patch(client, "job-g1", {"action": "ignore", "frameIds": [frame_id, "000777"]}).status_code == 404
    assert _patch(client, "job-g1", {"action": "mark-not-visible", "frameIds": ["000777"], "objectId": 1}).status_code == 404
    assert _patch(client, "job-g1", {"action": "mark-not-visible", "frameIds": [frame_id], "objectId": 99}).status_code == 400
    assert _patch(client, "job-g1", {"action": "mark-not-visible", "frameIds": [frame_id], "objectId": 100001}).status_code == 422
    assert client.get("/api/v1/jobs/job-g1/quality-issues", params={"limit": 200}).json() == before
    assert not (dataset_dir / "review" / "exclusions.json").exists()


def test_reset_and_clear_run_under_the_job_lock(env):
    import asyncio

    from occiplab_api.application import job_lock
    from occiplab_api.services.quality_service import QualityService

    client, container, upload_root, _ = env
    dataset_dir = _seed_completed_job(container, "job-g2", upload_root, OBJECTS)
    _flag_frame(client, "job-g2", dataset_dir, frame=1)
    service = QualityService(container)
    held: list[bool] = []
    original = service._reannotation_repo.delete

    def spy(job_id):
        held.append(job_lock._local[job_id].locked())
        return original(job_id)

    service._c.reannotation_repo.delete = spy
    asyncio.run(service.clear_quality("job-g2"))
    asyncio.run(service.reset_quality_check("job-g2"))
    assert held == [True, True]


def test_a_finished_check_waits_for_a_busy_job_instead_of_failing(env):
    import asyncio
    import contextlib
    import json
    from types import SimpleNamespace

    from occiplab_api.application.job_lock import JobBusy
    from occiplab_api.services.quality_service import QualityService

    client, container, upload_root, _ = env
    _seed_completed_job(container, "job-g3", upload_root, OBJECTS)
    service = QualityService(container)
    key = "scratch/job-g3-result.json"
    result = {"total": 3, "good": 2, "bad": 1, "results": {"1": {"errors": ["obj1: mask is extremely small (3 px)"], "warnings": [], "frame_name": "000001"}}}
    container.blob_client.upload_bytes(json.dumps(result).encode(), container.settings.blob.dataset_container, key, "application/json")
    calls = {"n": 0}
    real = service._job_lock

    def flaky(job_id, wait_seconds=5.0):
        calls["n"] += 1
        if calls["n"] == 1:
            @contextlib.asynccontextmanager
            async def busy():
                raise JobBusy(job_id)
                yield
            return busy()
        return real(job_id, wait_seconds)

    service._job_lock = flaky
    run = SimpleNamespace(job_id="job-g3", attempt_id="run1", result={"resultKey": key}, state=SimpleNamespace(value="COMPLETED"))
    asyncio.run(service._on_run_completed(run))
    assert calls["n"] == 2
    assert not isinstance(service._outcomes["run1"], Exception)
    entry = asyncio.run(service.get_reannotation("job-g3"))
    assert entry["runId"] == "run1" and entry["issues"][0]["frameId"] == "000001"
