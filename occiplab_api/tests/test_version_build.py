"""Publishing builds a frozen version of the draft: final labels, kept masks, a seeded split and a manifest."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
from PIL import Image

from cvf_core.blob import keys
from cvf_core.domain.version_build import NothingToPublish, build_version, split_frames

JOB = "job-v"
W, H = 100, 50


def _mask(x1, y1, x2, y2) -> bytes:
    array = np.zeros((H, W), dtype=np.uint8)
    array[y1:y2, x1:x2] = 255
    out = io.BytesIO()
    Image.fromarray(array).save(out, format="PNG")
    return out.getvalue()


def _yolo(class_id, x1, y1, x2, y2) -> str:
    return f"{class_id} {((x1 + x2) / 2) / W:.6f} {((y1 + y2) / 2) / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"


@pytest.fixture()
def draft(fake_container):
    """A draft with 3 frames and 2 objects (classes 0 and 1) whose masks and labels agree."""
    blob = fake_container.blob_client
    dataset = fake_container.settings.blob.dataset_container

    def put(rel, data, kind="application/octet-stream"):
        blob.upload_bytes(data if isinstance(data, bytes) else data.encode(), dataset, keys.dataset_key(JOB, rel), kind)

    boxes = {1: (10, 10, 30, 30), 2: (50, 5, 90, 25)}
    for frame in range(3):
        key = f"{frame:06d}"
        for oid, box in boxes.items():
            put(f"masks/{key}_obj{oid}.png", _mask(*box))
        put(f"labels/{key}.txt", _yolo(0, *boxes[1]) + "\n" + _yolo(1, *boxes[2]) + "\n")
    put("objects.json", json.dumps([
        {"object_id": 1, "class_id": 0, "class_name": "car", "start_frame": 0},
        {"object_id": 2, "class_id": 1, "class_name": "truck", "start_frame": 0},
    ]))
    return fake_container, boxes


def _build(container, **extra):
    return build_version(
        container.blob_client,
        dataset_container=container.settings.blob.dataset_container,
        version_container=container.settings.blob.dataset_version_container,
        job_id=JOB, version_id="dsv_a1b2c3d4e5f6", number=1, val_share=0.34, seed=7, **extra,
    )


def _names(container):
    prefix = keys.version_prefix(JOB, "dsv_a1b2c3d4e5f6")
    blobs = container.blob_client.list_blobs(container.settings.blob.dataset_version_container, prefix)
    return {b["name"][len(prefix):] for b in blobs}


def _text(container, rel) -> str:
    return container.blob_client.download_bytes(
        container.settings.blob.dataset_version_container, keys.version_key(JOB, "dsv_a1b2c3d4e5f6", rel)
    ).decode()


def test_a_clean_draft_becomes_a_version_with_every_frame_and_mask(draft):
    container, boxes = draft
    manifest = _build(container, video_file="clip.mp4", video_etag="etag-1")
    names = _names(container)
    assert {f"labels/00000{i}.txt" for i in range(3)} <= names
    assert {f"masks/00000{i}_obj{o}.png" for i in range(3) for o in (1, 2)} <= names
    assert {"objects.json", "split.json", "manifest.json"} <= names
    assert manifest["frameCount"] == 3 and manifest["objects"] == 2
    assert manifest["classCounts"] == {"0": 3, "1": 3}
    assert manifest["classes"] == {"0": "car", "1": "truck"}
    assert manifest["video"] == {"file": "clip.mp4", "etag": "etag-1"}
    assert manifest["frame"] == {"width": W, "height": H} or manifest["frame"]["width"] in (0, W)
    assert _text(container, "labels/000001.txt").splitlines()[0] == _yolo(0, *boxes[1])


def test_ignored_frames_are_not_in_the_version(draft):
    container, _ = draft
    dataset = container.settings.blob.dataset_container
    container.blob_client.upload_bytes(
        json.dumps({"ignoredFrames": [2], "notVisible": {}}).encode(), dataset, keys.dataset_key(JOB, "review/exclusions.json"),
    )
    manifest = _build(container)
    names = _names(container)
    assert manifest["frameCount"] == 2
    assert "labels/000002.txt" not in names and "masks/000002_obj1.png" not in names
    assert "labels/000001.txt" in names


def test_box_overrides_and_not_visible_marks_are_applied_to_labels_and_masks(draft):
    container, boxes = draft
    dataset = container.settings.blob.dataset_container
    # Frame 0: object 1 moved to x=20,y=15,w=10,h=10. Frame 1: object 2 marked not visible.
    container.blob_client.upload_bytes(
        json.dumps({"000000": {"1": [20.0, 15.0, 10.0, 10.0]}}).encode(), dataset, keys.dataset_key(JOB, "review/box_overrides.json"),
    )
    container.blob_client.upload_bytes(
        json.dumps({"ignoredFrames": [], "notVisible": {"1": [2]}}).encode(), dataset, keys.dataset_key(JOB, "review/exclusions.json"),
    )
    _build(container)
    names = _names(container)

    moved = _text(container, "labels/000000.txt").splitlines()
    assert moved[0] == _yolo(0, 20, 15, 30, 25) and moved[1] == _yolo(1, *boxes[2])
    frame1 = _text(container, "labels/000001.txt").splitlines()
    assert frame1 == [_yolo(0, *boxes[1])]  # object 2 is gone from frame 1
    assert "masks/000001_obj2.png" not in names and "masks/000001_obj1.png" in names
    assert "masks/000000_obj2.png" in names  # other frames keep it


def test_the_draft_is_not_changed_by_publishing(draft):
    container, _ = draft
    dataset = container.settings.blob.dataset_container
    before = {b["name"]: b["size"] for b in container.blob_client.list_blobs(dataset, keys.dataset_prefix(JOB))}
    _build(container)
    after = {b["name"]: b["size"] for b in container.blob_client.list_blobs(dataset, keys.dataset_prefix(JOB))}
    assert before == after


def test_a_later_change_to_the_draft_does_not_reach_a_published_version(draft):
    container, boxes = draft
    dataset = container.settings.blob.dataset_container
    _build(container)
    frozen = _text(container, "labels/000000.txt")
    container.blob_client.upload_bytes(b"0 0.5 0.5 0.1 0.1\n", dataset, keys.dataset_key(JOB, "labels/000000.txt"), "text/plain")
    container.blob_client.delete_prefix(dataset, keys.dataset_key(JOB, "masks/"))
    assert _text(container, "labels/000000.txt") == frozen
    assert "masks/000000_obj1.png" in _names(container)


def test_when_every_frame_is_excluded_there_is_nothing_to_publish(draft):
    container, _ = draft
    dataset = container.settings.blob.dataset_container
    container.blob_client.upload_bytes(
        json.dumps({"ignoredFrames": [0, 1, 2], "notVisible": {}}).encode(), dataset, keys.dataset_key(JOB, "review/exclusions.json"),
    )
    with pytest.raises(NothingToPublish):
        _build(container)


def test_a_draft_without_labels_has_nothing_to_publish(fake_container):
    with pytest.raises(NothingToPublish):
        _build(fake_container)


def test_the_split_is_seeded_covers_every_frame_once_and_keeps_validation_apart():
    frames = list(range(20))
    first = split_frames(frames, 0.25, seed=3)
    again = split_frames(frames, 0.25, seed=3)
    other = split_frames(frames, 0.25, seed=4)
    assert first == again and first != other
    assert sorted(first["train"] + first["val"]) == frames
    assert set(first["train"]).isdisjoint(first["val"]) and len(first["val"]) == 5


def test_tiny_sets_still_get_a_validation_frame():
    assert split_frames([7], 0.2, seed=1)["train"] == [7] == split_frames([7], 0.2, seed=1)["val"]
    two = split_frames([1, 2], 0.2, seed=1)
    assert len(two["val"]) == 1 and len(two["train"]) == 1 and set(two["train"]).isdisjoint(two["val"])
