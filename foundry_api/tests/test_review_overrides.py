"""Tests for the in-app Review step.

Covers:
- the pure helpers in ``foundry_api.overrides`` (load/save box overrides, the
  mask-anchored ``apply_frame_overrides`` with its byte-identical guarantee);
- the ``/review`` routes (box-override write + validation, hydration,
  review-complete step recording).
"""

import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image


# ---------------------------------------------------------------------------
# Pure helpers: load_box_overrides / save_box_override
# ---------------------------------------------------------------------------

def test_load_box_overrides_missing_file_returns_empty(tmp_path):
    from foundry_api.overrides import load_box_overrides

    assert load_box_overrides(tmp_path) == {}


def test_load_box_overrides_malformed_returns_empty(tmp_path):
    from foundry_api.overrides import load_box_overrides

    (tmp_path / "review").mkdir()
    (tmp_path / "review" / "box_overrides.json").write_text("{not json", encoding="utf-8")
    assert load_box_overrides(tmp_path) == {}


def test_load_box_overrides_non_dict_returns_empty(tmp_path):
    from foundry_api.overrides import load_box_overrides

    (tmp_path / "review").mkdir()
    (tmp_path / "review" / "box_overrides.json").write_text("[1, 2]", encoding="utf-8")
    assert load_box_overrides(tmp_path) == {}


def test_save_box_override_writes_and_round_trips(tmp_path):
    from foundry_api.overrides import load_box_overrides, save_box_override

    save_box_override(tmp_path, 7, 1, [10.0, 20.0, 30.0, 40.0])
    data = load_box_overrides(tmp_path)
    assert data == {"000007": {"1": [10.0, 20.0, 30.0, 40.0]}}


def test_save_box_override_merges_frames_and_objects(tmp_path):
    from foundry_api.overrides import load_box_overrides, save_box_override

    save_box_override(tmp_path, 1, 1, [0, 0, 5, 5])
    save_box_override(tmp_path, 1, 2, [6, 6, 7, 7])
    save_box_override(tmp_path, 2, 1, [1, 1, 2, 2])
    data = load_box_overrides(tmp_path)
    assert data == {
        "000001": {"1": [0.0, 0.0, 5.0, 5.0], "2": [6.0, 6.0, 7.0, 7.0]},
        "000002": {"1": [1.0, 1.0, 2.0, 2.0]},
    }


def test_save_box_override_null_deletes_and_drops_empty_frame(tmp_path):
    from foundry_api.overrides import load_box_overrides, save_box_override

    save_box_override(tmp_path, 3, 1, [0, 0, 5, 5])
    save_box_override(tmp_path, 3, 2, [1, 1, 2, 2])
    save_box_override(tmp_path, 3, 1, None)
    assert load_box_overrides(tmp_path) == {"000003": {"2": [1.0, 1.0, 2.0, 2.0]}}

    # Deleting the last object on a frame drops the frame key entirely.
    save_box_override(tmp_path, 3, 2, None)
    assert load_box_overrides(tmp_path) == {}


def test_save_box_override_is_atomic(tmp_path, monkeypatch):
    """A crash mid-write must leave the previous file intact (no temp file
    left behind, no partial JSON)."""
    from foundry_api.overrides import load_box_overrides, save_box_override

    save_box_override(tmp_path, 1, 1, [0, 0, 5, 5])
    before = load_box_overrides(tmp_path)

    def boom(*args, **kwargs):
        raise OSError("disk on fire")

    # Fail the json.dump write so the temp file is never completed.
    monkeypatch.setattr("json.dump", boom)
    with pytest.raises(OSError):
        save_box_override(tmp_path, 1, 2, [1, 1, 2, 2])

    assert load_box_overrides(tmp_path) == before
    leftovers = list((tmp_path / "review").glob(".*.tmp"))
    assert leftovers == []


# ---------------------------------------------------------------------------
# Pure helper: apply_frame_overrides (mask-anchored)
# ---------------------------------------------------------------------------

VIDEO_W, VIDEO_H = 320, 240


def _write_mask(path, x1, y1, x2, y2, size=(VIDEO_W, VIDEO_H)):
    """A mask PNG whose filled rectangle spans [x1, x2) x [y1, y2)."""
    image = Image.new("L", size, 0)
    image.putdata(
        [255 if x1 <= x < x2 and y1 <= y < y2 else 0 for y in range(size[1]) for x in range(size[0])]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def _yolo(class_id, x1, y1, x2, y2):
    cx = ((x1 + x2) / 2) / VIDEO_W
    cy = ((y1 + y2) / 2) / VIDEO_H
    bw = (x2 - x1) / VIDEO_W
    bh = (y2 - y1) / VIDEO_H
    return f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


@pytest.fixture()
def dataset_dir(tmp_path):
    """A two-object, two-frame dataset: obj1 (class 0) on frames 0-1,
    obj2 (class 1) on frame 0 only. Labels were written by the worker from
    the mask boxes (no trailing newline)."""
    root = tmp_path / "ds"
    (root / "masks").mkdir(parents=True)
    (root / "labels").mkdir()
    (root / "previews").mkdir()

    # obj1: box (10, 20, 30, 40) on both frames.
    _write_mask(root / "masks" / "000000_obj1.png", 10, 20, 30, 40)
    _write_mask(root / "masks" / "000001_obj1.png", 10, 20, 30, 40)
    # obj2: box (100, 50, 150, 80) on frame 0 only.
    _write_mask(root / "masks" / "000000_obj2.png", 100, 50, 150, 80)

    (root / "labels" / "000000.txt").write_text(
        _yolo(0, 10, 20, 30, 40) + "\n" + _yolo(1, 100, 50, 150, 80), encoding="utf-8"
    )
    (root / "labels" / "000001.txt").write_text(_yolo(0, 10, 20, 30, 40), encoding="utf-8")

    (root / "objects.json").write_text(
        json.dumps(
            [
                {"object_id": 1, "class_id": 0, "start_frame": 0, "end_frame": 1},
                {"object_id": 2, "class_id": 1, "start_frame": 0, "end_frame": 0},
            ]
        ),
        encoding="utf-8",
    )
    # A real preview so the route bounds check has a size to check against.
    Image.new("RGB", (VIDEO_W, VIDEO_H), "black").save(root / "previews" / "000000.jpg")
    Image.new("RGB", (VIDEO_W, VIDEO_H), "black").save(root / "previews" / "000001.jpg")
    return root


def test_apply_frame_overrides_empty_is_byte_identical(dataset_dir):
    from foundry_api.overrides import apply_frame_overrides

    for frame in (0, 1):
        original = (dataset_dir / "labels" / f"{frame:06d}.txt").read_text(encoding="utf-8")
        rebuilt = apply_frame_overrides(dataset_dir, frame, {}, VIDEO_W, VIDEO_H)
        assert rebuilt == original


def test_apply_frame_overrides_move(dataset_dir):
    from foundry_api.overrides import apply_frame_overrides

    # Move obj1's box on frame 0.
    rebuilt = apply_frame_overrides(dataset_dir, 0, {"1": [50, 60, 30, 40]}, VIDEO_W, VIDEO_H)
    lines = rebuilt.splitlines()
    assert lines[0] == _yolo(0, 50, 60, 80, 100)
    # obj2's line is untouched.
    assert lines[1] == _yolo(1, 100, 50, 150, 80)


def test_apply_frame_overrides_resize(dataset_dir):
    from foundry_api.overrides import apply_frame_overrides

    # Resize obj1 on frame 1 (same origin, bigger box).
    rebuilt = apply_frame_overrides(dataset_dir, 1, {"1": [10, 20, 60, 80]}, VIDEO_W, VIDEO_H)
    assert rebuilt == _yolo(0, 10, 20, 70, 100)


def test_apply_frame_overrides_delete(dataset_dir):
    from foundry_api.overrides import apply_frame_overrides

    # Delete obj2 on frame 0: its line disappears, obj1's remains.
    rebuilt = apply_frame_overrides(dataset_dir, 0, {"2": None}, VIDEO_W, VIDEO_H)
    assert rebuilt == _yolo(0, 10, 20, 30, 40)

    # Deleting every object on a frame yields an empty label.
    rebuilt = apply_frame_overrides(
        dataset_dir, 1, {"1": None}, VIDEO_W, VIDEO_H
    )
    assert rebuilt == ""


def test_apply_frame_overrides_missing_label_returns_empty(dataset_dir):
    from foundry_api.overrides import apply_frame_overrides

    assert apply_frame_overrides(dataset_dir, 99, {}, VIDEO_W, VIDEO_H) == ""


def test_apply_frame_overrides_preserves_trailing_newline(tmp_path):
    """Quality-check rebuilds end with a trailing newline; the helper must
    preserve the file's exact line endings."""
    from foundry_api.overrides import apply_frame_overrides

    root = tmp_path / "ds2"
    (root / "masks").mkdir(parents=True)
    (root / "labels").mkdir()
    _write_mask(root / "masks" / "000000_obj1.png", 10, 20, 30, 40)
    (root / "labels" / "000000.txt").write_text(_yolo(0, 10, 20, 30, 40) + "\n", encoding="utf-8")
    (root / "objects.json").write_text(
        json.dumps([{"object_id": 1, "class_id": 0}]), encoding="utf-8"
    )

    rebuilt = apply_frame_overrides(root, 0, {}, VIDEO_W, VIDEO_H)
    assert rebuilt == _yolo(0, 10, 20, 30, 40) + "\n"


# ---------------------------------------------------------------------------
# Routes: /review/*
# ---------------------------------------------------------------------------

@pytest.fixture()
def review_client(dataset_dir, fake_container, tmp_path):
    """A TestClient wired to a temp uploads tree containing the dataset."""
    import shutil

    upload_root = tmp_path / "uploads"
    tracking = upload_root / "tracking"
    tracking.mkdir(parents=True, exist_ok=True)
    source_dir = tracking / "job-a"
    shutil.copytree(dataset_dir, source_dir)
    fake_container.staging.publish_directory(
        fake_container.settings.blob.dataset_container, "job-a/", source_dir
    )

    from foundry_api.models import TrackingJob, TrackingJobStatus
    from foundry_api.storage import entities

    job = TrackingJob(
        job_id="job-a",
        video_file="video.mp4",
        output_dir="blob://tracking-datasets/job-a/",
        objects=[],
        status=TrackingJobStatus.COMPLETED,
        created_at="2026-10-21T00:00:00+00:00",
        updated_at="2026-10-21T00:00:00+00:00",
    )
    fake_container.job_repo.upsert(entities.job_to_entity(job))

    from foundry_api.main import app

    with TestClient(app) as client:
        yield client, fake_container


def test_put_box_override_writes(review_client):
    client, _ = review_client
    res = client.put(
        "/review/box-override",
        json={"jobId": "job-a", "frame": 0, "objectId": 1, "bbox": [50, 60, 30, 40]},
    )
    # 204 No Content (Issue 10E): the single-override write no longer returns
    # an ack body — the override is verified via the GET map below.
    assert res.status_code == 204

    get = client.get("/review/box-overrides", params={"jobId": "job-a"})
    assert get.status_code == 200
    assert get.json() == {"000000": {"1": [50.0, 60.0, 30.0, 40.0]}}


def test_put_box_override_null_deletes(review_client):
    client, _ = review_client
    client.put(
        "/review/box-override",
        json={"jobId": "job-a", "frame": 0, "objectId": 1, "bbox": [50, 60, 30, 40]},
    )
    res = client.put(
        "/review/box-override",
        json={"jobId": "job-a", "frame": 0, "objectId": 1, "bbox": None},
    )
    assert res.status_code == 204  # Issue 10E: no ack body
    assert client.get("/review/box-overrides", params={"jobId": "job-a"}).json() == {}


def test_put_box_override_unknown_job_404(review_client):
    client, _ = review_client
    res = client.put(
        "/review/box-override",
        json={"jobId": "nope", "frame": 0, "objectId": 1, "bbox": [0, 0, 1, 1]},
    )
    assert res.status_code == 404


def test_put_box_override_out_of_range_frame_400(review_client):
    client, _ = review_client
    for frame in (-1, 2):  # dataset has frames 0 and 1
        res = client.put(
            "/review/box-override",
            json={"jobId": "job-a", "frame": frame, "objectId": 1, "bbox": [0, 0, 1, 1]},
        )
        assert res.status_code == 400


def test_put_box_override_unknown_object_400(review_client):
    client, _ = review_client
    res = client.put(
        "/review/box-override",
        json={"jobId": "job-a", "frame": 0, "objectId": 99, "bbox": [0, 0, 1, 1]},
    )
    assert res.status_code == 400


def test_put_box_override_invalid_bbox_400(review_client):
    client, _ = review_client
    bad_bboxes = [
        [0, 0, 0, 10],        # w <= 0
        [0, 0, 10, 0],        # h <= 0
        [-1, 0, 10, 10],      # negative x
        [0, -1, 10, 10],      # negative y
        [0, 0, 99999, 10],    # beyond video width
        [0, 0, 10, 99999],    # beyond video height
        [0, 0, 10],           # wrong length
    ]
    for bbox in bad_bboxes:
        res = client.put(
            "/review/box-override",
            json={"jobId": "job-a", "frame": 0, "objectId": 1, "bbox": bbox},
        )
        assert res.status_code == 400, f"bbox {bbox} should be rejected"

    # Non-numeric values are rejected at the request-model level (422).
    res = client.put(
        "/review/box-override",
        json={"jobId": "job-a", "frame": 0, "objectId": 1, "bbox": [0, 0, 10, "x"]},
    )
    assert res.status_code == 422


def test_get_box_overrides_empty_map(review_client):
    client, _ = review_client
    res = client.get("/review/box-overrides", params={"jobId": "job-a"})
    assert res.status_code == 200
    assert res.json() == {}


def test_get_box_overrides_unknown_job_404(review_client):
    client, _ = review_client
    assert client.get("/review/box-overrides", params={"jobId": "nope"}).status_code == 404


def test_post_review_complete_sets_review_and_records_step(review_client):
    client, container = review_client
    res = client.post(
        "/review/complete",
        json={"jobId": "job-a", "framesReviewed": 2, "totalFrames": 2},
    )
    assert res.status_code == 200

    # The review state is in the jobreview table.
    review_entity = container.review_repo.get("job-a")
    assert review_entity is not None
    from foundry_api.storage import entities
    review = entities.review_from_entity(review_entity)
    assert review["completed"] is True
    assert review["framesReviewed"] == 2
    assert review["totalFrames"] == 2

    # The review step was recorded in the JobSteps table.
    steps_entity = container.steps_repo.get("job-a")
    assert steps_entity is not None
    steps = entities.steps_from_entity(steps_entity)
    assert "review" in steps["completed"]
    assert steps["status"]["review"] == "completed"
    assert steps["maxReached"] == 3


def test_post_review_complete_unknown_job_404(review_client):
    client, _ = review_client
    res = client.post(
        "/review/complete",
        json={"jobId": "nope", "framesReviewed": 1, "totalFrames": 1},
    )
    assert res.status_code == 404


def test_put_box_overrides_sync_writes_multiple_frames(review_client):
    """Issue 10D: one bulk request applies every changed frame in one write."""
    client, _ = review_client
    res = client.put(
        "/review/box-overrides/sync",
        json={
            "jobId": "job-a",
            "frames": {
                "000000": {"1": [50, 60, 30, 40]},
                "000001": {"1": [10, 20, 60, 80], "2": None},
            },
        },
    )
    assert res.status_code == 200
    assert res.json() == {"status": "ok", "updated": 2, "deleted": 1}

    get = client.get("/review/box-overrides", params={"jobId": "job-a"})
    assert get.json() == {
        "000000": {"1": [50.0, 60.0, 30.0, 40.0]},
        "000001": {"1": [10.0, 20.0, 60.0, 80.0]},
    }


def test_put_box_overrides_sync_merges_with_existing(review_client):
    """A bulk sync merges with previously persisted overrides (per-object)."""
    client, _ = review_client
    client.put(
        "/review/box-override",
        json={"jobId": "job-a", "frame": 0, "objectId": 2, "bbox": [5, 5, 5, 5]},
    )
    res = client.put(
        "/review/box-overrides/sync",
        json={"jobId": "job-a", "frames": {"000000": {"1": [50, 60, 30, 40]}}},
    )
    assert res.status_code == 200
    get = client.get("/review/box-overrides", params={"jobId": "job-a"})
    assert get.json() == {
        "000000": {"2": [5.0, 5.0, 5.0, 5.0], "1": [50.0, 60.0, 30.0, 40.0]},
    }


def test_put_box_overrides_sync_invalid_entry_rejects_all(review_client):
    """All-or-nothing: one invalid entry rejects the whole sync, file untouched."""
    client, _ = review_client
    res = client.put(
        "/review/box-overrides/sync",
        json={
            "jobId": "job-a",
            "frames": {
                "000000": {"1": [50, 60, 30, 40]},
                "000001": {"99": [10, 10, 10, 10]},  # unknown object
            },
        },
    )
    assert res.status_code == 400
    # Nothing was written — the valid frame's override is absent.
    get = client.get("/review/box-overrides", params={"jobId": "job-a"})
    assert get.json() == {}


def test_put_box_overrides_sync_empty_frames_400(review_client):
    client, _ = review_client
    res = client.put(
        "/review/box-overrides/sync",
        json={"jobId": "job-a", "frames": {}},
    )
    assert res.status_code == 400


def test_put_box_overrides_sync_unknown_job_404(review_client):
    client, _ = review_client
    res = client.put(
        "/review/box-overrides/sync",
        json={"jobId": "nope", "frames": {"000000": {"1": [0, 0, 1, 1]}}},
    )
    assert res.status_code == 404


def test_get_review_frame_returns_boxes_and_overrides(review_client):
    """Issue 10C: GET /review/frame combines base boxes + that frame's
    overrides in one response (replaces the two-call pattern)."""
    client, _ = review_client

    # No overrides yet: boxes present, overrides empty.
    res = client.get("/review/frame", params={"jobId": "job-a", "frame": 0})
    assert res.status_code == 200
    body = res.json()
    assert "boxes" in body and "overrides" in body
    # Frame 0 has two objects (obj1 class 0, obj2 class 1).
    assert len(body["boxes"]) == 2
    assert body["overrides"] == {}

    # Write an override for obj1 on frame 0, then re-fetch.
    client.put(
        "/review/box-override",
        json={"jobId": "job-a", "frame": 0, "objectId": 1, "bbox": [50, 60, 30, 40]},
    )
    res = client.get("/review/frame", params={"jobId": "job-a", "frame": 0})
    assert res.status_code == 200
    body = res.json()
    assert body["overrides"] == {"1": [50.0, 60.0, 30.0, 40.0]}
    # Base boxes are still present (overrides are separate).
    assert len(body["boxes"]) == 2


def test_get_review_frame_frame_1_has_no_obj2(review_client):
    """Frame 1 only has obj1 (obj2 ended on frame 0)."""
    client, _ = review_client
    res = client.get("/review/frame", params={"jobId": "job-a", "frame": 1})
    assert res.status_code == 200
    body = res.json()
    assert len(body["boxes"]) == 1
    assert body["boxes"][0]["objectId"] == 1
    assert body["overrides"] == {}


def test_get_review_frame_unknown_job_404(review_client):
    client, _ = review_client
    res = client.get("/review/frame", params={"jobId": "nope", "frame": 0})
    assert res.status_code == 404


def test_get_review_frame_out_of_range_400(review_client):
    client, _ = review_client
    for frame in (-1, 2):
        res = client.get("/review/frame", params={"jobId": "job-a", "frame": frame})
        assert res.status_code == 400


# ---------------------------------------------------------------------------
# /api/v1/jobs/{jobId}/review
# ---------------------------------------------------------------------------

V1 = "/api/v1/jobs/job-a/review"


def test_v1_frame_has_boxes_overrides_and_an_image_link(review_client):
    client, _ = review_client
    body = client.get(f"{V1}/frames/0").json()
    assert body["frame"] == 0 and len(body["boxes"]) == 2 and body["overrides"] == {}
    assert body["imageUrl"].endswith("job-a/previews/000000.jpg")
    assert client.get(f"{V1}/frames/999").status_code == 400
    assert client.get(f"{V1}/frames/-1").status_code == 422


def test_v1_save_overrides_then_read_them_back_by_frame_and_overall(review_client):
    client, _ = review_client
    saved = client.put(f"{V1}/overrides", json={"frames": {
        "000000": {"1": [50, 60, 30, 40]},
        "000001": {"1": [10, 20, 60, 80], "2": None},
    }})
    assert saved.status_code == 200 and saved.json() == {"status": "ok", "updated": 2, "deleted": 1}
    assert client.get(f"{V1}/overrides").json() == {
        "000000": {"1": [50.0, 60.0, 30.0, 40.0]},
        "000001": {"1": [10.0, 20.0, 60.0, 80.0]},
    }
    assert client.get(f"{V1}/frames/0").json()["overrides"] == {"1": [50.0, 60.0, 30.0, 40.0]}


def test_v1_a_bad_save_changes_nothing_and_unknown_fields_are_refused(review_client):
    client, _ = review_client
    bad = client.put(f"{V1}/overrides", json={"frames": {"000000": {"1": [50, 60, 30, 40]}, "not-a-frame": {"1": [1, 2, 3, 4]}}})
    assert bad.status_code == 400
    assert client.get(f"{V1}/overrides").json() == {}
    assert client.put(f"{V1}/overrides", json={"frames": {}, "extra": 1}).status_code == 422


def test_v1_completing_the_review_records_it(review_client):
    client, _ = review_client
    done = client.post(f"{V1}/completion", json={"framesReviewed": 2, "totalFrames": 2})
    assert done.status_code == 201 and done.json()["review"]["completed"] is True
    assert client.post(f"{V1}/completion", json={"framesReviewed": -1, "totalFrames": 2}).status_code == 422


def test_v1_review_is_owner_only(review_client):
    client, _ = review_client
    assert client.get("/api/v1/jobs/nope/review/frames/0").status_code == 404
    assert client.put("/api/v1/jobs/nope/review/overrides", json={"frames": {}}).status_code == 404
    assert client.post("/api/v1/jobs/nope/review/completion", json={"framesReviewed": 1, "totalFrames": 1}).status_code == 404
