"""Tests for the in-app Review step.

Covers:
- the pure helpers in ``cvf_core.domain.overrides`` (load/save box overrides, the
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
    from cvf_core.domain.overrides import load_box_overrides

    assert load_box_overrides(tmp_path) == {}


def test_load_box_overrides_malformed_returns_empty(tmp_path):
    from cvf_core.domain.overrides import load_box_overrides

    (tmp_path / "review").mkdir()
    (tmp_path / "review" / "box_overrides.json").write_text("{not json", encoding="utf-8")
    assert load_box_overrides(tmp_path) == {}


def test_load_box_overrides_non_dict_returns_empty(tmp_path):
    from cvf_core.domain.overrides import load_box_overrides

    (tmp_path / "review").mkdir()
    (tmp_path / "review" / "box_overrides.json").write_text("[1, 2]", encoding="utf-8")
    assert load_box_overrides(tmp_path) == {}


def test_save_box_override_writes_and_round_trips(tmp_path):
    from cvf_core.domain.overrides import load_box_overrides, save_box_override

    save_box_override(tmp_path, 7, 1, [10.0, 20.0, 30.0, 40.0])
    data = load_box_overrides(tmp_path)
    assert data == {"000007": {"1": [10.0, 20.0, 30.0, 40.0]}}


def test_save_box_override_merges_frames_and_objects(tmp_path):
    from cvf_core.domain.overrides import load_box_overrides, save_box_override

    save_box_override(tmp_path, 1, 1, [0, 0, 5, 5])
    save_box_override(tmp_path, 1, 2, [6, 6, 7, 7])
    save_box_override(tmp_path, 2, 1, [1, 1, 2, 2])
    data = load_box_overrides(tmp_path)
    assert data == {
        "000001": {"1": [0.0, 0.0, 5.0, 5.0], "2": [6.0, 6.0, 7.0, 7.0]},
        "000002": {"1": [1.0, 1.0, 2.0, 2.0]},
    }


def test_save_box_override_null_deletes_and_drops_empty_frame(tmp_path):
    from cvf_core.domain.overrides import load_box_overrides, save_box_override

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
    from cvf_core.domain.overrides import load_box_overrides, save_box_override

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
    from cvf_core.domain.overrides import apply_frame_overrides

    for frame in (0, 1):
        original = (dataset_dir / "labels" / f"{frame:06d}.txt").read_text(encoding="utf-8")
        rebuilt = apply_frame_overrides(dataset_dir, frame, {}, VIDEO_W, VIDEO_H)
        assert rebuilt == original


def test_apply_frame_overrides_move(dataset_dir):
    from cvf_core.domain.overrides import apply_frame_overrides

    # Move obj1's box on frame 0.
    rebuilt = apply_frame_overrides(dataset_dir, 0, {"1": [50, 60, 30, 40]}, VIDEO_W, VIDEO_H)
    lines = rebuilt.splitlines()
    assert lines[0] == _yolo(0, 50, 60, 80, 100)
    # obj2's line is untouched.
    assert lines[1] == _yolo(1, 100, 50, 150, 80)


def test_apply_frame_overrides_resize(dataset_dir):
    from cvf_core.domain.overrides import apply_frame_overrides

    # Resize obj1 on frame 1 (same origin, bigger box).
    rebuilt = apply_frame_overrides(dataset_dir, 1, {"1": [10, 20, 60, 80]}, VIDEO_W, VIDEO_H)
    assert rebuilt == _yolo(0, 10, 20, 70, 100)


def test_apply_frame_overrides_delete(dataset_dir):
    from cvf_core.domain.overrides import apply_frame_overrides

    # Delete obj2 on frame 0: its line disappears, obj1's remains.
    rebuilt = apply_frame_overrides(dataset_dir, 0, {"2": None}, VIDEO_W, VIDEO_H)
    assert rebuilt == _yolo(0, 10, 20, 30, 40)

    # Deleting every object on a frame yields an empty label.
    rebuilt = apply_frame_overrides(
        dataset_dir, 1, {"1": None}, VIDEO_W, VIDEO_H
    )
    assert rebuilt == ""


def test_apply_frame_overrides_missing_label_returns_empty(dataset_dir):
    from cvf_core.domain.overrides import apply_frame_overrides

    assert apply_frame_overrides(dataset_dir, 99, {}, VIDEO_W, VIDEO_H) == ""


def test_apply_frame_overrides_preserves_trailing_newline(tmp_path):
    """Quality-check rebuilds end with a trailing newline; the helper must
    preserve the file's exact line endings."""
    from cvf_core.domain.overrides import apply_frame_overrides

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

    from cvf_core.domain.models import TrackingJob, TrackingJobStatus
    from occiplab_api.storage import entities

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

    from occiplab_api.main import app

    with TestClient(app) as client:
        yield client, fake_container


V1 = "/api/v1/jobs/job-a/review"


def test_v1_frame_has_boxes_overrides_and_an_image_link(review_client):
    client, _ = review_client
    body = client.get(f"{V1}/frames/0").json()
    assert body["frame"] == 0 and len(body["boxes"]) == 2 and body["overrides"] == {}
    # The picture URL pins the file's ETag so the browser can cache it (``v`` changes when the file does).
    assert body["imageUrl"].startswith("/api/v1/jobs/job-a/dataset/files/content?path=previews/000000.jpg&v=")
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


def test_v1_review_is_owner_only(review_client):
    client, _ = review_client
    assert client.get("/api/v1/jobs/nope/review/frames/0").status_code == 404
    assert client.put("/api/v1/jobs/nope/review/overrides", json={"frames": {}}).status_code == 404


def test_v1_overrides_for_an_unknown_object_or_a_bad_box_are_refused(review_client):
    client, _ = review_client
    unknown = client.put(f"{V1}/overrides", json={"frames": {"000000": {"99": [1, 2, 3, 4]}}})
    assert unknown.status_code == 400
    for bad in ([1, 2, 3], [1, 2, 0, 4], [1, 2, 3, -4], "box"):
        assert client.put(f"{V1}/overrides", json={"frames": {"000000": {"1": bad}}}).status_code in (400, 422)
    assert client.put(f"{V1}/overrides", json={"frames": {"000999": {"1": [1, 2, 3, 4]}}}).status_code == 400
    assert client.get(f"{V1}/overrides").json() == {}  # nothing was saved


def test_v1_a_null_box_removes_a_saved_override_and_later_saves_merge(review_client):
    client, _ = review_client
    client.put(f"{V1}/overrides", json={"frames": {"000000": {"1": [50, 60, 30, 40]}}})
    client.put(f"{V1}/overrides", json={"frames": {"000001": {"1": [5, 6, 7, 8]}}})
    assert set(client.get(f"{V1}/overrides").json()) == {"000000", "000001"}
    client.put(f"{V1}/overrides", json={"frames": {"000000": {"1": None}}})
    assert set(client.get(f"{V1}/overrides").json()) == {"000001"}


# ---------------------------------------------------------------------------
# An oversized or unusable mask written by a connector must not take the API down (#583)
# ---------------------------------------------------------------------------

@pytest.fixture()
def unusable_masks(dataset_dir):
    """Frame 1's mask of object 1 declares 81 M pixels (a tiny file); frame 0 has an RGBA mask for object 2."""
    Image.new("L", (9000, 9000), 255).save(dataset_dir / "masks" / "000001_obj1.png")
    Image.new("RGBA", (VIDEO_W, VIDEO_H), (255, 255, 255, 255)).save(dataset_dir / "masks" / "000000_obj2.png")


def test_v1_an_unusable_mask_gives_a_normal_answer_with_no_box_for_it(unusable_masks, review_client):
    client, _ = review_client
    frame0 = client.get(f"{V1}/frames/0")
    assert frame0.status_code == 200
    assert [box["objectId"] for box in frame0.json()["boxes"]] == [1]  # the RGBA mask of object 2 is left out
    frame1 = client.get(f"{V1}/frames/1")
    assert frame1.status_code == 200
    assert frame1.json()["boxes"] == []


def test_v1_saving_an_override_on_a_frame_with_an_unusable_mask_is_not_a_server_error(unusable_masks, review_client):
    client, _ = review_client
    saved = client.put(f"{V1}/overrides", json={"frames": {"000001": {"1": [10, 20, 60, 80]}}})
    assert saved.status_code in (200, 400, 422)  # saved or cleanly refused, never a server error
    assert client.get(f"{V1}/frames/1").status_code == 200


def test_a_decompression_bomb_preview_gives_no_size_instead_of_an_error(tmp_path, monkeypatch):
    from occiplab_api.services.dataset_service import DatasetService

    previews = tmp_path / "previews"
    previews.mkdir()
    Image.new("RGB", (20, 10)).save(previews / "000000.jpg")
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10)  # 200 px is over twice the limit, so Pillow raises
    assert DatasetService.preview_size(object.__new__(DatasetService), tmp_path) is None
