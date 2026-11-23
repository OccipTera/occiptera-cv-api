"""Plan 06 §3.2: Review reads a small index and overrides document, not the dataset."""

import json
from pathlib import Path

import pytest

from cvf_core.blob import keys
from cvf_core.domain.review_index import INDEX_KEY, build_review_index, write_review_index
from foundry_api.tests.test_training_routes import _make_dataset

JOB = "job-r"


@pytest.fixture()
def indexed(fake_container, tmp_path):
    """A published dataset that carries a review index, plus a staging that must not be used."""
    c = fake_container
    dataset_dir = _make_dataset(c, Path(c.settings.upload_dir), JOB)
    write_review_index(dataset_dir)
    c.staging.publish_directory(c.settings.blob.dataset_container, f"{JOB}/", dataset_dir)

    def forbidden(*_a, **_k):
        raise AssertionError("review must not stage the dataset when an index exists")

    c.staging.stage_dataset = forbidden
    c.staging.stage_prefix = forbidden
    return c, c.services["review"]


def test_the_index_holds_boxes_sizes_and_objects(fake_container):
    c = fake_container
    dataset_dir = _make_dataset(c, Path(c.settings.upload_dir), JOB)
    index = build_review_index(dataset_dir)
    assert index["frameCount"] == 2 and (index["width"], index["height"]) == (320, 240)
    assert index["objects"] == {"1": 0, "2": 1}
    assert index["frames"]["000000"] == [
        {"objectId": 1, "bbox": [10, 20, 30, 40]}, {"objectId": 2, "bbox": [100, 50, 150, 80]},
    ]
    assert index["frames"]["000001"] == [{"objectId": 1, "bbox": [10, 20, 30, 40]}]


def test_a_frame_comes_from_the_index_with_its_overrides(indexed):
    c, review = indexed
    assert review.get_frame(JOB, 0)["boxes"][0] == {"objectId": 1, "bbox": [10, 20, 30, 40]}
    # As for the older storage, ``null`` removes an override.
    review.sync_box_overrides(JOB, {"000000": {"1": [20, 30, 40, 50], "2": None}})
    frame = review.get_frame(JOB, 0)
    assert frame["overrides"] == {"1": [20.0, 30.0, 40.0, 50.0]}
    assert review.get_frame(JOB, 1)["overrides"] == {}
    # The document is the same shape training reads.
    stored = json.loads(c.blob_client.download_bytes(
        c.settings.blob.dataset_container, keys.dataset_key(JOB, "review/box_overrides.json")))
    assert stored == {"000000": {"1": [20.0, 30.0, 40.0, 50.0]}}


def test_single_overrides_merge_and_deleting_the_last_one_drops_the_frame(indexed):
    _, review = indexed
    review.set_box_override(JOB, 1, 1, [5, 5, 20, 20])
    review.set_box_override(JOB, 0, 1, [6, 6, 20, 20])
    assert set(review.get_box_overrides(JOB)) == {"000000", "000001"}
    review.set_box_override(JOB, 1, 1, None)
    assert set(review.get_box_overrides(JOB)) == {"000000"}


def test_validation_uses_the_index(indexed):
    _, review = indexed
    with pytest.raises(ValueError, match="out of range"):
        review.get_frame(JOB, 2)
    with pytest.raises(ValueError, match="not part of this dataset"):
        review.set_box_override(JOB, 0, 99, [1, 1, 5, 5])
    with pytest.raises(ValueError, match="beyond the video"):
        review.set_box_override(JOB, 0, 1, [300, 200, 50, 50])
    # A rejected entry changes nothing.
    with pytest.raises(ValueError):
        review.sync_box_overrides(JOB, {"000000": {"1": [1, 1, 5, 5]}, "000001": {"9": [1, 1, 5, 5]}})
    assert review.get_box_overrides(JOB) == {}


def test_a_replaced_index_is_picked_up(indexed):
    c, review = indexed
    assert review.get_frame(JOB, 0)["boxes"][0]["bbox"] == [10, 20, 30, 40]
    index = json.loads(c.blob_client.download_bytes(c.settings.blob.dataset_container, keys.dataset_key(JOB, INDEX_KEY)))
    index["frames"]["000000"][0]["bbox"] = [11, 21, 31, 41]
    c.blob_client.upload_bytes(json.dumps(index).encode(), c.settings.blob.dataset_container,
                               keys.dataset_key(JOB, INDEX_KEY), "application/json")
    assert review.get_frame(JOB, 0)["boxes"][0]["bbox"] == [11, 21, 31, 41]


def test_a_dataset_without_an_index_still_works_the_old_way(fake_container):
    c = fake_container
    _make_dataset(c, Path(c.settings.upload_dir), "job-old")
    review = c.services["review"]
    assert review.get_frame("job-old", 0)["boxes"][0] == {"objectId": 1, "bbox": [10, 20, 30, 40]}
    review.sync_box_overrides("job-old", {"000001": {"1": [1, 1, 9, 9]}})
    assert review.get_box_overrides("job-old") == {"000001": {"1": [1.0, 1.0, 9.0, 9.0]}}


def test_a_partial_stage_fetches_only_the_files_asked_for(fake_container, tmp_path):
    c = fake_container
    _make_dataset(c, Path(c.settings.upload_dir), JOB)
    dest = tmp_path / "partial"
    got = c.staging.stage_prefix(
        c.settings.blob.dataset_container, f"{JOB}/", dest,
        include=lambda rel: rel == "objects.json" or rel.startswith("masks/000001"),
    )
    assert got == 2
    assert sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()) == [
        "masks/000001_obj1.png", "objects.json"]


def test_updating_the_index_for_a_range_leaves_other_frames_alone(fake_container, tmp_path):
    import numpy as np
    from PIL import Image

    from cvf_core.domain.review_index import update_review_index

    c = fake_container
    dataset_dir = _make_dataset(c, Path(c.settings.upload_dir), JOB)
    write_review_index(dataset_dir)
    before = json.loads((dataset_dir / "review" / "index.json").read_text())
    # Re-track frame 1: object 1 moved.
    moved = np.zeros((240, 320), dtype=np.uint8)
    moved[100:140, 200:260] = 255
    Image.fromarray(moved).save(dataset_dir / "masks" / "000001_obj1.png")

    update_review_index(dataset_dir, 1, 1)

    after = json.loads((dataset_dir / "review" / "index.json").read_text())
    assert after["frames"]["000001"] == [{"objectId": 1, "bbox": [200, 100, 60, 40]}]
    assert after["frames"]["000000"] == before["frames"]["000000"]
    assert update_review_index(tmp_path, 0, 1) is None  # nothing to update
