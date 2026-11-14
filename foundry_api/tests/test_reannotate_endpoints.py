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



    from foundry_api.main import app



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

    from foundry_api.models import ObjectTrack, TrackingJob, TrackingJobStatus

    from foundry_api.storage import entities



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
        container.object_repo.upsert(entities.object_to_entity(job_id, ObjectTrack.from_dict(o)))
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

    resp = client.post("/quality-check/run", json={"jobId": job_id})
    assert resp.status_code == 200, resp.text

    body = resp.json()

    assert body["issueCount"] >= 1

    # The flagged frame's frameId is zero-padded to 6 digits.

    frame_ids = [i["frameId"] for i in body["issues"]]

    assert f"{frame:06d}" in frame_ids

    return f"{frame:06d}"





def test_action_ignored_with_real_dataset(env):

    client, container, upload_root, _ = env

    dataset_dir = _seed_completed_job(container, "job-ig", upload_root, OBJECTS)

    frame_id = _flag_frame(client, "job-ig", dataset_dir, frame=1)



    mask_before = dataset_dir / "masks" / f"{frame_id}_obj1.png"

    label_before = dataset_dir / "labels" / f"{frame_id}.txt"

    assert mask_before.is_file()

    assert label_before.is_file()



    resp = client.post(

        f"/quality-check/issues/{frame_id}/action",

        json={"jobId": "job-ig", "action": "ignored"},

    )

    assert resp.status_code == 200, resp.text

    assert resp.json() == {"frameId": frame_id, "status": "ignored"}



    # exclusions.json written with the ignored frame.

    exclusions = json.loads(

        (dataset_dir / "review" / "exclusions.json").read_text(encoding="utf-8")

    )

    assert int(frame_id) in exclusions["ignoredFrames"]



    # Flag-only: the frame's mask + label are NOT deleted yet — the next

    # quality check materializes the exclusion (see test_check_materializes).

    assert mask_before.exists()

    assert label_before.exists()





def test_action_not_visible_with_real_dataset(env):

    client, container, upload_root, _ = env

    dataset_dir = _seed_completed_job(container, "job-nv", upload_root, OBJECTS)

    frame_id = _flag_frame(client, "job-nv", dataset_dir, frame=2)



    mask_obj1 = dataset_dir / "masks" / f"{frame_id}_obj1.png"

    assert mask_obj1.is_file()



    resp = client.post(

        f"/quality-check/issues/{frame_id}/action",

        json={"jobId": "job-nv", "action": "not_visible", "objectId": 1},

    )

    assert resp.status_code == 200, resp.text

    assert resp.json() == {"frameId": frame_id, "status": "not_visible"}



    exclusions = json.loads(

        (dataset_dir / "review" / "exclusions.json").read_text(encoding="utf-8")

    )

    # notVisible is keyed by the raw frame number (not the zero-padded frameId).

    assert exclusions["notVisible"].get(str(int(frame_id))) == [1]



    # Flag-only: obj1's mask is NOT removed yet — the next quality check

    # materializes the exclusion (deletes the mask + rebuilds the label).

    assert mask_obj1.exists()





def test_action_not_visible_requires_known_object(env):

    client, container, upload_root, _ = env

    dataset_dir = _seed_completed_job(container, "job-nv2", upload_root, OBJECTS)

    frame_id = _flag_frame(client, "job-nv2", dataset_dir, frame=0)



    # objectId 99 is not part of the dataset -> 400 (not a data-path 404).

    resp = client.post(

        f"/quality-check/issues/{frame_id}/action",

        json={"jobId": "job-nv2", "action": "not_visible", "objectId": 99},

    )

    assert resp.status_code == 400

    assert "not part of this dataset" in resp.json()["detail"]





def test_action_ignored_on_never_flagged_frame(env):

    """The Review step can exclude ANY frame, not just flagged ones.



    A clean quality pass records no issues at all, so excluding a frame from

    the Review page must still succeed: the endpoint synthesizes the issue

    entry and records the exclusion flag (flag-only, no file I/O).

    """

    client, container, upload_root, _ = env

    dataset_dir = _seed_completed_job(container, "job-miss", upload_root, OBJECTS)



    # Frame 1 was never flagged (no quality run recorded it) -> still 200.

    resp = client.post(

        "/quality-check/issues/000001/action",

        json={"jobId": "job-miss", "action": "ignored"},

    )

    assert resp.status_code == 200, resp.text

    assert resp.json() == {"frameId": "000001", "status": "ignored"}



    exclusions = json.loads(

        (dataset_dir / "review" / "exclusions.json").read_text(encoding="utf-8")

    )

    assert 1 in exclusions["ignoredFrames"]



    # The synthesized issue is persisted on the job's review state.

    state = client.get("/quality-check/issues", params={"jobId": "job-miss"})

    assert state.status_code == 200

    issue = next(i for i in state.json()["issues"] if i["frameId"] == "000001")

    assert issue["status"] == "ignored"





def test_action_404_when_dataset_missing(env):

    client, container, upload_root, _ = env

    from foundry_api.models import ObjectTrack, TrackingJob, TrackingJobStatus

    from foundry_api.storage import entities



    # Job exists in the table and has a flagged issue, but its output_dir

    # points at a directory that does not exist -> the data-path 404.

    dataset_dir = upload_root / "tracking" / "job-nodir"

    job = TrackingJob(

        job_id="job-nodir",

        video_file=str(upload_root / "v.mp4"),

        output_dir=str(dataset_dir),  # not created on disk

        status=TrackingJobStatus.COMPLETED,

        objects=[ObjectTrack.from_dict(OBJECTS[0])],

        created_at="2026-01-01T00:00:00+00:00",

        updated_at="2026-01-01T00:00:00+00:00",

    )

    container.job_repo.upsert(entities.job_to_entity(job))

    # Seed a flagged issue directly so the "Issue not found" branch is skipped.

    reannotation = {

        "summary": {"totalFrames": 1, "goodFrames": 0, "flaggedFrames": 1},

        "issues": [

            {

                "frameId": "000000",

                "fileName": "000000.jpg",

                "errors": ["obj1: mask is extremely small (25 px)"],

                "warnings": [],

                "status": "pending",

            }

        ],

    }

    container.reannotation_repo.upsert(entities.reannotation_to_entity("job-nodir", reannotation))



    resp = client.post(

        "/quality-check/issues/000000/action",

        json={"jobId": "job-nodir", "action": "ignored"},

    )

    assert resp.status_code == 404

    assert resp.json()["detail"] == "Annotated dataset not found for this job."





# ---------------------------------------------------------------------------

# Bulk action — POST /quality-check/issues/action/bulk

# ---------------------------------------------------------------------------



def test_bulk_ignored_multiple_frames(env):

    client, container, upload_root, _ = env

    dataset_dir = _seed_completed_job(container, "job-bulk-ig", upload_root, OBJECTS)

    # Flag two frames so both are in the issue list.

    frame_a = _flag_frame(client, "job-bulk-ig", dataset_dir, frame=1)

    frame_b = _flag_frame(client, "job-bulk-ig", dataset_dir, frame=2)



    mask_a = dataset_dir / "masks" / f"{frame_a}_obj1.png"

    mask_b = dataset_dir / "masks" / f"{frame_b}_obj1.png"

    label_a = dataset_dir / "labels" / f"{frame_a}.txt"

    label_b = dataset_dir / "labels" / f"{frame_b}.txt"

    assert mask_a.is_file() and mask_b.is_file()

    assert label_a.is_file() and label_b.is_file()



    resp = client.post(

        "/quality-check/issues/action/bulk",

        json={"jobId": "job-bulk-ig", "action": "ignored", "frameIds": [frame_a, frame_b]},

    )

    assert resp.status_code == 200, resp.text

    body = resp.json()

    assert body["status"] == "ignored"

    assert sorted(body["applied"]) == sorted([frame_a, frame_b])



    # Both frames are ignored in a single exclusions file.

    exclusions = json.loads(

        (dataset_dir / "review" / "exclusions.json").read_text(encoding="utf-8")

    )

    assert sorted(exclusions["ignoredFrames"]) == sorted([int(frame_a), int(frame_b)])



    # Flag-only: the masks + labels are NOT removed yet (the next quality

    # check materializes the exclusions).

    assert mask_a.exists()

    assert mask_b.exists()

    assert label_a.exists()

    assert label_b.exists()



    # Both issues are now "ignored" in the persisted state.

    state = client.get("/quality-check/issues", params={"jobId": "job-bulk-ig"}).json()

    for fid in (frame_a, frame_b):

        flagged = next(i for i in state["issues"] if i["frameId"] == fid)

        assert flagged["status"] == "ignored"





def test_bulk_not_visible_multiple_frames(env):

    client, container, upload_root, _ = env

    dataset_dir = _seed_completed_job(container, "job-bulk-nv", upload_root, OBJECTS)

    frame_a = _flag_frame(client, "job-bulk-nv", dataset_dir, frame=1)

    frame_b = _flag_frame(client, "job-bulk-nv", dataset_dir, frame=2)



    mask_a = dataset_dir / "masks" / f"{frame_a}_obj1.png"

    mask_b = dataset_dir / "masks" / f"{frame_b}_obj1.png"

    assert mask_a.is_file() and mask_b.is_file()



    resp = client.post(

        "/quality-check/issues/action/bulk",

        json={

            "jobId": "job-bulk-nv",

            "action": "not_visible",

            "frameIds": [frame_a, frame_b],

            "objectId": 1,

        },

    )

    assert resp.status_code == 200, resp.text

    body = resp.json()

    assert body["status"] == "not_visible"

    assert sorted(body["applied"]) == sorted([frame_a, frame_b])



    # Both frames record obj1 as not-visible in a single exclusions file.

    exclusions = json.loads(

        (dataset_dir / "review" / "exclusions.json").read_text(encoding="utf-8")

    )

    assert exclusions["notVisible"].get(str(int(frame_a))) == [1]

    assert exclusions["notVisible"].get(str(int(frame_b))) == [1]



    # Flag-only: obj1's masks are NOT removed yet (the next quality check

    # materializes the exclusions — deletes the masks + rebuilds the labels).

    assert mask_a.exists()

    assert mask_b.exists()





def test_bulk_requires_frame_ids(env):

    client, container, upload_root, _ = env

    _seed_completed_job(container, "job-bulk-empty", upload_root, OBJECTS)

    resp = client.post(

        "/quality-check/issues/action/bulk",

        json={"jobId": "job-bulk-empty", "action": "ignored", "frameIds": []},

    )

    assert resp.status_code == 400

    assert resp.json()["detail"] == "frameIds must not be empty."





def test_bulk_ignored_on_never_flagged_frames(env):

    """The Review step can exclude ANY frame, not just flagged ones (a clean

    quality pass has no issues at all). Bulk ignore synthesizes the missing

    issue entries instead of 404ing — same as the single-frame endpoint."""

    client, container, upload_root, _ = env

    dataset_dir = _seed_completed_job(container, "job-bulk-miss", upload_root, OBJECTS)

    # No frames flagged at all (clean pass).

    resp = client.post(

        "/quality-check/issues/action/bulk",

        json={"jobId": "job-bulk-miss", "action": "ignored", "frameIds": ["000099", "000100"]},

    )

    assert resp.status_code == 200, resp.text

    body = resp.json()

    assert body["status"] == "ignored"

    assert sorted(body["applied"]) == ["000099", "000100"]

    assert body["skipped"] == []



    exclusions = json.loads(

        (dataset_dir / "review" / "exclusions.json").read_text(encoding="utf-8")

    )

    assert sorted(exclusions["ignoredFrames"]) == [99, 100]



    state = client.get("/quality-check/issues", params={"jobId": "job-bulk-miss"}).json()

    for fid in ("000099", "000100"):

        issue = next(i for i in state["issues"] if i["frameId"] == fid)

        assert issue["status"] == "ignored"





def test_bulk_not_visible_on_never_flagged_frames(env):

    client, container, upload_root, _ = env

    dataset_dir = _seed_completed_job(container, "job-bulk-nv-miss", upload_root, OBJECTS)

    resp = client.post(

        "/quality-check/issues/action/bulk",

        json={

            "jobId": "job-bulk-nv-miss",

            "action": "not_visible",

            "frameIds": ["000099"],

            "objectId": 1,

        },

    )

    assert resp.status_code == 200, resp.text

    body = resp.json()

    assert body["applied"] == ["000099"]



    exclusions = json.loads(

        (dataset_dir / "review" / "exclusions.json").read_text(encoding="utf-8")

    )

    assert exclusions["notVisible"].get("99") == [1]





def test_bulk_404_when_issue_not_found(env):

    """Actions that require a real flagged issue (accepted/reannotated) still

    404 for frames absent from the issue list."""

    client, container, upload_root, _ = env

    dataset_dir = _seed_completed_job(container, "job-bulk-miss2", upload_root, OBJECTS)

    _flag_frame(client, "job-bulk-miss2", dataset_dir, frame=1)



    resp = client.post(

        "/quality-check/issues/action/bulk",

        json={"jobId": "job-bulk-miss2", "action": "accepted", "frameIds": ["000099"]},

    )

    assert resp.status_code == 404

    assert "000099" in resp.json()["detail"]





def test_bulk_partial_apply_skips_stale_frames(env):

    """A selection that mixes a still-flagged frame with a stale one applies

    the valid frame and reports the stale one in ``skipped`` (no 404)."""

    client, container, upload_root, _ = env

    dataset_dir = _seed_completed_job(container, "job-bulk-part", upload_root, OBJECTS)

    frame_a = _flag_frame(client, "job-bulk-part", dataset_dir, frame=1)

    stale = "000099"  # never flagged -> no longer in the issue list.



    resp = client.post(

        "/quality-check/issues/action/bulk",

        json={"jobId": "job-bulk-part", "action": "accepted", "frameIds": [frame_a, stale]},

    )

    assert resp.status_code == 200, resp.text

    body = resp.json()

    assert body["status"] == "accepted"

    assert body["applied"] == [frame_a]

    assert body["skipped"] == [stale]



    state = client.get("/quality-check/issues", params={"jobId": "job-bulk-part"}).json()

    flagged = next(i for i in state["issues"] if i["frameId"] == frame_a)

    assert flagged["status"] == "accepted"





# ---------------------------------------------------------------------------

# Restore — POST /quality-check/issues/action/restore  (Issue 6)

# ---------------------------------------------------------------------------



def test_restore_ignored_frame_clears_exclusion_and_status(env):

    client, container, upload_root, _ = env

    dataset_dir = _seed_completed_job(container, "job-rest-ig", upload_root, OBJECTS)

    frame_id = _flag_frame(client, "job-rest-ig", dataset_dir, frame=1)



    # Ignore the frame first (flag-only).

    resp = client.post(

        f"/quality-check/issues/{frame_id}/action",

        json={"jobId": "job-rest-ig", "action": "ignored"},

    )

    assert resp.status_code == 200, resp.text

    exclusions_path = dataset_dir / "review" / "exclusions.json"

    assert int(frame_id) in json.loads(exclusions_path.read_text(encoding="utf-8"))["ignoredFrames"]



    # Restore it: the exclusion is removed and the issue goes back to pending.

    resp = client.post(

        "/quality-check/issues/action/restore",

        json={"jobId": "job-rest-ig", "frameIds": [frame_id]},

    )

    assert resp.status_code == 200, resp.text

    body = resp.json()

    assert body["status"] == "pending"

    assert body["restored"] == [frame_id]



    exclusions = json.loads(exclusions_path.read_text(encoding="utf-8"))

    assert int(frame_id) not in exclusions["ignoredFrames"]



    state = client.get("/quality-check/issues", params={"jobId": "job-rest-ig"}).json()

    flagged = next(i for i in state["issues"] if i["frameId"] == frame_id)

    assert flagged["status"] == "pending"





def test_restore_not_visible_object_clears_only_that_object(env):

    client, container, upload_root, _ = env

    dataset_dir = _seed_completed_job(container, "job-rest-nv", upload_root, OBJECTS)

    frame_id = _flag_frame(client, "job-rest-nv", dataset_dir, frame=2)



    resp = client.post(

        f"/quality-check/issues/{frame_id}/action",

        json={"jobId": "job-rest-nv", "action": "not_visible", "objectId": 1},

    )

    assert resp.status_code == 200, resp.text

    exclusions_path = dataset_dir / "review" / "exclusions.json"

    assert json.loads(exclusions_path.read_text(encoding="utf-8"))["notVisible"].get(str(int(frame_id))) == [1]



    # Restore with the object id: only that object's flag is removed.

    resp = client.post(

        "/quality-check/issues/action/restore",

        json={"jobId": "job-rest-nv", "frameIds": [frame_id], "objectId": 1},

    )

    assert resp.status_code == 200, resp.text

    exclusions = json.loads(exclusions_path.read_text(encoding="utf-8"))

    # The frame no longer has obj1 as not-visible (the key is dropped entirely).

    assert str(int(frame_id)) not in exclusions["notVisible"]



    state = client.get("/quality-check/issues", params={"jobId": "job-rest-nv"}).json()

    flagged = next(i for i in state["issues"] if i["frameId"] == frame_id)

    assert flagged["status"] == "pending"





def test_restore_404_when_issue_not_found(env):

    client, container, upload_root, _ = env

    dataset_dir = _seed_completed_job(container, "job-rest-miss", upload_root, OBJECTS)

    _flag_frame(client, "job-rest-miss", dataset_dir, frame=1)



    resp = client.post(

        "/quality-check/issues/action/restore",

        json={"jobId": "job-rest-miss", "frameIds": ["000099"]},

    )

    assert resp.status_code == 404

    assert "000099" in resp.json()["detail"]





def test_restore_partial_skips_stale_frames(env):

    """Restoring a mix of a flagged frame and a stale one restores the valid

    frame and reports the stale one in ``skipped`` (no 404)."""

    client, container, upload_root, _ = env

    dataset_dir = _seed_completed_job(container, "job-rest-part", upload_root, OBJECTS)

    frame_a = _flag_frame(client, "job-rest-part", dataset_dir, frame=1)

    stale = "000099"  # never flagged.



    # Ignore the valid frame first so there is an exclusion to restore.

    client.post(

        f"/quality-check/issues/{frame_a}/action",

        json={"jobId": "job-rest-part", "action": "ignored"},

    )



    resp = client.post(

        "/quality-check/issues/action/restore",

        json={"jobId": "job-rest-part", "frameIds": [frame_a, stale]},

    )

    assert resp.status_code == 200, resp.text

    body = resp.json()

    assert body["status"] == "pending"

    assert body["restored"] == [frame_a]

    assert body["skipped"] == [stale]



    exclusions = json.loads(

        (dataset_dir / "review" / "exclusions.json").read_text(encoding="utf-8")

    )

    assert int(frame_a) not in exclusions["ignoredFrames"]



    state = client.get("/quality-check/issues", params={"jobId": "job-rest-part"}).json()

    flagged = next(i for i in state["issues"] if i["frameId"] == frame_a)

    assert flagged["status"] == "pending"





# ---------------------------------------------------------------------------

# Toggle — ignored <-> not-visible  (Issue 7)

# ---------------------------------------------------------------------------



def test_toggle_ignored_to_not_visible_clears_ignore_flag(env):

    client, container, upload_root, _ = env

    dataset_dir = _seed_completed_job(container, "job-tog", upload_root, OBJECTS)

    frame_id = _flag_frame(client, "job-tog", dataset_dir, frame=1)



    # Ignore the frame first.

    resp = client.post(

        f"/quality-check/issues/{frame_id}/action",

        json={"jobId": "job-tog", "action": "ignored"},

    )

    assert resp.status_code == 200, resp.text

    exclusions_path = dataset_dir / "review" / "exclusions.json"

    assert int(frame_id) in json.loads(exclusions_path.read_text(encoding="utf-8"))["ignoredFrames"]



    # Toggle to not-visible: the frame-level ignore is replaced by the object flag.

    resp = client.post(

        f"/quality-check/issues/{frame_id}/action",

        json={"jobId": "job-tog", "action": "not_visible", "objectId": 1},

    )

    assert resp.status_code == 200, resp.text

    exclusions = json.loads(exclusions_path.read_text(encoding="utf-8"))

    # No longer ignored ...

    assert int(frame_id) not in exclusions["ignoredFrames"]

    # ... but the object is now not-visible on that frame.

    assert exclusions["notVisible"].get(str(int(frame_id))) == [1]



    state = client.get("/quality-check/issues", params={"jobId": "job-tog"}).json()

    flagged = next(i for i in state["issues"] if i["frameId"] == frame_id)

    assert flagged["status"] == "not_visible"





# ---------------------------------------------------------------------------

# Quality check materializes pending exclusions  (Issue 6)

# ---------------------------------------------------------------------------



def _blob_has(container, job_id, relative):
    from foundry_api.blob import keys

    return (
        container.blob_client.get_size(
            container.settings.blob.dataset_container, keys.dataset_key(job_id, relative)
        )
        is not None
    )


def test_check_does_not_delete_ignored_frame_data(env):
    """D1: a quality check never deletes masks/labels (locally or in blob);
    the ignore flag is applied when training exports labels instead."""
    client, container, upload_root, _ = env
    dataset_dir = _seed_completed_job(container, "job-mat-ig", upload_root, OBJECTS)
    frame_id = _flag_frame(client, "job-mat-ig", dataset_dir, frame=1)
    mask = dataset_dir / "masks" / f"{frame_id}_obj1.png"
    label = dataset_dir / "labels" / f"{frame_id}.txt"
    assert mask.is_file() and label.is_file()
    resp = client.post(
        f"/quality-check/issues/{frame_id}/action",
        json={"jobId": "job-mat-ig", "action": "ignored"},
    )
    assert resp.status_code == 200, resp.text
    resp = client.post("/quality-check/run", json={"jobId": "job-mat-ig"})
    assert resp.status_code == 200, resp.text
    assert mask.exists() and label.exists()
    assert _blob_has(container, "job-mat-ig", f"masks/{frame_id}_obj1.png")
    assert _blob_has(container, "job-mat-ig", f"labels/{frame_id}.txt")
    assert _blob_has(container, "job-mat-ig", "review/exclusions.json")

    # ...and training still honours the exclusion.
    from foundry_api import training_prep

    out = upload_root / "export-ig"
    written, kept = training_prep.copy_dataset_labels(dataset_dir, out)
    assert int(frame_id) not in kept
    assert not (out / "labels" / f"{frame_id}.txt").exists()


def test_check_does_not_delete_not_visible_object_data(env):
    """D1: a not-visible object's mask survives the check; training drops it."""
    client, container, upload_root, _ = env
    dataset_dir = _seed_completed_job(container, "job-mat-nv", upload_root, OBJECTS)
    frame_id = _flag_frame(client, "job-mat-nv", dataset_dir, frame=2)
    mask = dataset_dir / "masks" / f"{frame_id}_obj1.png"
    label = dataset_dir / "labels" / f"{frame_id}.txt"
    # _flag_frame shrinks the mask to a 5x5 box; make the label agree with it
    # (as the worker would have written it) so the object is identifiable.
    from foundry_api.overrides import _yolo_line

    label.write_text(_yolo_line(0, (10, 10, 15, 15), 64, 64) + "\n", encoding="utf-8")
    original_label = label.read_text(encoding="utf-8")
    assert mask.is_file() and original_label.strip()
    resp = client.post(
        f"/quality-check/issues/{frame_id}/action",
        json={"jobId": "job-mat-nv", "action": "not_visible", "objectId": 1},
    )
    assert resp.status_code == 200, resp.text
    resp = client.post("/quality-check/run", json={"jobId": "job-mat-nv"})
    assert resp.status_code == 200, resp.text
    assert mask.exists()
    assert label.read_text(encoding="utf-8") == original_label  # source untouched
    assert _blob_has(container, "job-mat-nv", f"masks/{frame_id}_obj1.png")

    from foundry_api import training_prep

    out = upload_root / "export-nv"
    _written, kept = training_prep.copy_dataset_labels(dataset_dir, out)
    exported = out / "labels" / f"{frame_id}.txt"
    # The only object on that frame is hidden -> the frame contributes nothing.
    assert int(frame_id) not in kept and not exported.exists()


def test_reset_removes_remote_exclusions_without_pruning_dataset(env):
    client, container, upload_root, _ = env
    dataset_dir = _seed_completed_job(container, "job-reset", upload_root, OBJECTS)
    frame_id = _flag_frame(client, "job-reset", dataset_dir, frame=1)
    client.post(
        f"/quality-check/issues/{frame_id}/action",
        json={"jobId": "job-reset", "action": "ignored"},
    )
    assert _blob_has(container, "job-reset", "review/exclusions.json")
    resp = client.post("/quality-check/reset", json={"jobId": "job-reset"})
    assert resp.status_code == 200, resp.text
    assert not _blob_has(container, "job-reset", "review/exclusions.json")
    assert _blob_has(container, "job-reset", f"masks/{frame_id}_obj1.png")





# ---------------------------------------------------------------------------

# Reset — POST /quality-check/reset

# ---------------------------------------------------------------------------



def test_reset_clears_exclusions_and_resets_status(env):

    client, container, upload_root, _ = env

    dataset_dir = _seed_completed_job(container, "job-reset", upload_root, OBJECTS)

    frame_id = _flag_frame(client, "job-reset", dataset_dir, frame=1)



    # Apply an action so an exclusion is recorded and the issue is no longer pending.

    resp = client.post(

        f"/quality-check/issues/{frame_id}/action",

        json={"jobId": "job-reset", "action": "ignored"},

    )

    assert resp.status_code == 200, resp.text

    exclusions_path = dataset_dir / "review" / "exclusions.json"

    assert exclusions_path.is_file()

    assert int(frame_id) in json.loads(exclusions_path.read_text(encoding="utf-8"))["ignoredFrames"]



    # The issue is now "ignored" in the persisted state.

    state = client.get("/quality-check/issues", params={"jobId": "job-reset"}).json()

    flagged = next(i for i in state["issues"] if i["frameId"] == frame_id)

    assert flagged["status"] == "ignored"



    # Reset: clears the exclusions and returns every issue to "pending".

    resp = client.post("/quality-check/reset", json={"jobId": "job-reset"})

    assert resp.status_code == 200, resp.text

    assert resp.json() == {"jobId": "job-reset", "reset": True}



    # The reviewer's exclusions are removed. (The quality-check worker also

    # writes suspicious_frames.txt / review_frames.txt into the same review dir,

    # so the dir itself is only pruned when it is fully empty — here it is not,

    # which is fine: only exclusions.json is reviewer state that must be reset.)

    assert not exclusions_path.exists()



    # Every issue's status is back to "pending".

    state = client.get("/quality-check/issues", params={"jobId": "job-reset"}).json()

    assert all(i["status"] == "pending" for i in state["issues"])

    flagged = next(i for i in state["issues"] if i["frameId"] == frame_id)

    assert flagged["status"] == "pending"





def test_reset_resets_not_visible_status(env):

    client, container, upload_root, _ = env

    dataset_dir = _seed_completed_job(container, "job-reset-nv", upload_root, OBJECTS)

    frame_id = _flag_frame(client, "job-reset-nv", dataset_dir, frame=2)



    resp = client.post(

        f"/quality-check/issues/{frame_id}/action",

        json={"jobId": "job-reset-nv", "action": "not_visible", "objectId": 1},

    )

    assert resp.status_code == 200, resp.text

    exclusions_path = dataset_dir / "review" / "exclusions.json"

    assert exclusions_path.is_file()



    resp = client.post("/quality-check/reset", json={"jobId": "job-reset-nv"})

    assert resp.status_code == 200, resp.text

    assert not exclusions_path.exists()



    state = client.get("/quality-check/issues", params={"jobId": "job-reset-nv"}).json()

    flagged = next(i for i in state["issues"] if i["frameId"] == frame_id)

    assert flagged["status"] == "pending"





def test_reset_404_when_dataset_missing(env):

    client, container, upload_root, _ = env

    from foundry_api.models import ObjectTrack, TrackingJob, TrackingJobStatus

    from foundry_api.storage import entities



    # Job in the table but its output_dir does not exist on disk -> data-path 404.

    job = TrackingJob(

        job_id="job-reset-nodir",

        video_file=str(upload_root / "v.mp4"),

        output_dir=str(upload_root / "tracking" / "job-reset-nodir"),  # not created

        status=TrackingJobStatus.COMPLETED,

        objects=[ObjectTrack.from_dict(OBJECTS[0])],

        created_at="2026-01-01T00:00:00+00:00",

        updated_at="2026-01-01T00:00:00+00:00",

    )

    container.job_repo.upsert(entities.job_to_entity(job))

    resp = client.post("/quality-check/reset", json={"jobId": "job-reset-nodir"})

    assert resp.status_code == 404

    assert resp.json()["detail"] == "Annotated dataset not found for this job."





def test_reset_requires_job_id(env):

    client, container, upload_root, _ = env

    resp = client.post("/quality-check/reset", json={"jobId": "   "})

    assert resp.status_code == 400

    assert resp.json()["detail"] == "jobId is required."





# ---------------------------------------------------------------------------

# Issue 8 — reanchor start + status endpoints

# ---------------------------------------------------------------------------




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


def test_reanchor_happy_path_and_status_polling(env):
    client, container, upload_root, runs = env
    _seed_completed_job(container, "job-ra", upload_root, OBJECTS)

    resp = client.post(
        "/tracking/jobs/job-ra/reanchor",
        json={"objectId": 1, "startFrame": 5, "bbox": {"x1": 5, "y1": 5, "x2": 40, "y2": 40}},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    op_id = body["operationId"]
    assert body["status"] == "queued"
    assert op_id.startswith("reanchor-")

    # The queued request carries the right data.
    import asyncio

    queued = asyncio.run(runs.list_for_job("job-ra"))[0]
    req = asyncio.run(runs.read_request(queued))
    assert req["type"] == "reanchor" and req["object_id"] == 1 and req["start_frame"] == 5
    assert req["modelId"] == "base_plus"

    assert client.get(f"/tracking/reanchors/{op_id}").json() == {"status": "queued"}
    _claim(runs, op_id)
    assert client.get(f"/tracking/reanchors/{op_id}").json() == {"status": "running"}
    _finish(runs, op_id, True)
    status = client.get(f"/tracking/reanchors/{op_id}").json()
    assert status["status"] == "completed" and status["error"] is None


def test_reanchor_failed_result_reports_error(env):
    client, container, upload_root, runs = env
    _seed_completed_job(container, "job-ra2", upload_root, OBJECTS)
    resp = client.post(
        "/tracking/jobs/job-ra2/reanchor",
        json={"objectId": 1, "startFrame": 0, "bbox": {"x1": 1, "y1": 1, "x2": 20, "y2": 20}},
    )
    op_id = resp.json()["operationId"]
    _claim(runs, op_id)
    _finish(runs, op_id, False)
    status = client.get(f"/tracking/reanchors/{op_id}").json()
    assert status["status"] == "failed"
    # The worker's raw message stays in server logs; the client gets a safe one.
    assert "boom" not in status["error"] and "CUDA" not in status["error"]
    assert status["error"]


def test_reanchor_404_missing_job(env):

    client, container, upload_root, _ = env

    resp = client.post(

        "/tracking/jobs/does-not-exist/reanchor",

        json={"objectId": 1, "startFrame": 0, "bbox": {"x1": 1, "y1": 1, "x2": 20, "y2": 20}},

    )

    assert resp.status_code == 404

    # The ownership gate answers first: a missing job is indistinguishable
    # from a foreign one.
    assert resp.json()["detail"] == "Job not found"





def test_reanchor_404_missing_dataset(env):

    client, container, upload_root, _ = env

    from foundry_api.models import ObjectTrack, TrackingJob, TrackingJobStatus

    from foundry_api.storage import entities



    # Job in the table but output_dir does not exist on disk.

    job = TrackingJob(

        job_id="job-nodir",

        video_file=str(upload_root / "v.mp4"),

        output_dir=str(upload_root / "tracking" / "job-nodir"),  # not created

        status=TrackingJobStatus.COMPLETED,

        objects=[ObjectTrack.from_dict(OBJECTS[0])],

        created_at="2026-01-01T00:00:00+00:00",

        updated_at="2026-01-01T00:00:00+00:00",

    )

    container.job_repo.upsert(entities.job_to_entity(job))

    resp = client.post(

        "/tracking/jobs/job-nodir/reanchor",

        json={"objectId": 1, "startFrame": 0, "bbox": {"x1": 1, "y1": 1, "x2": 20, "y2": 20}},

    )

    assert resp.status_code == 404

    assert resp.json()["detail"] == "Tracking video or annotated dataset not found."





def test_reanchor_404_unknown_object(env):

    client, container, upload_root, _ = env

    _seed_completed_job(container, "job-ra3", upload_root, OBJECTS)

    resp = client.post(

        "/tracking/jobs/job-ra3/reanchor",

        json={"objectId": 42, "startFrame": 0, "bbox": {"x1": 1, "y1": 1, "x2": 20, "y2": 20}},

    )

    assert resp.status_code == 404

    assert "not part of this tracking job" in resp.json()["detail"]





def test_reanchor_status_404_unknown_operation(env):

    client, container, upload_root, _ = env

    resp = client.get("/tracking/reanchors/reanchor-" + "0" * 32)

    assert resp.status_code == 404

    assert resp.json()["detail"] == "Re-anchor operation not found."





def test_read_mask_centroid_matches_argwhere_and_threshold_is_shared(tmp_path):
    """Plan 06: centroid without the N x 2 array, same value as before."""
    import numpy as np
    from PIL import Image

    from foundry_api.services.quality_service import _read_mask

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


def test_quality_check_and_exclusions_never_delete_dataset_files(env):
    """D1: a quality check, and excluding a flagged frame, leave every mask and
    label in blob storage; exclusions are metadata applied at export time."""
    client, container, upload_root, _ = env
    dataset_dir = _seed_completed_job(container, "job-d1", upload_root, OBJECTS)
    frame_id = _flag_frame(client, "job-d1", dataset_dir, frame=1)

    def stored():
        names = container.blob_client.list_blobs(container.settings.blob.dataset_container, "job-d1/")
        return sorted(b["name"] for b in names if "/masks/" in b["name"] or "/labels/" in b["name"])

    before = stored()
    assert before
    resp = client.post(
        f"/quality-check/issues/{frame_id}/action", json={"jobId": "job-d1", "action": "ignored"}
    )
    assert resp.status_code == 200, resp.text
    client.post("/quality-check/run", json={"jobId": "job-d1"})
    assert stored() == before


# ---------------------------------------------------------------------------
# /api/v1 quality checks and issues
# ---------------------------------------------------------------------------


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

    from foundry_api.dispatch.messages import JobKind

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
