"""The export converters turn a frozen version folder into YOLO, COCO, VOC and mask layouts."""

from __future__ import annotations

import io
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from foundry_api.export_formats import export_coco, export_masks, export_voc, export_yolo

W, H = 100, 50
# Non-contiguous raw class ids on purpose: the converters must remap them to 0 and 1.
BOXES = {1: (10, 10, 30, 30), 2: (50, 5, 90, 25)}  # object_id -> (x1, y1, x2, y2) in pixels
RAW_CLASS = {1: 3, 2: 7}
NAMES = {3: "car", 7: "truck"}
# Frame 2 has no objects at all.
SPLIT = {"seed": 7, "valShare": 0.5, "train": [0, 1], "val": [2, 3]}


def _mask(x1, y1, x2, y2) -> bytes:
    array = np.zeros((H, W), dtype=np.uint8)
    array[y1:y2, x1:x2] = 255
    out = io.BytesIO()
    Image.fromarray(array).save(out, format="PNG")
    return out.getvalue()


def _yolo(class_id, x1, y1, x2, y2) -> str:
    return f"{class_id} {((x1 + x2) / 2) / W:.6f} {((y1 + y2) / 2) / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"


@pytest.fixture()
def version_dir(tmp_path: Path) -> Path:
    """A synthetic version: 4 frames, 2 objects with raw class ids 3 and 7, frame 2 empty."""
    version = tmp_path / "version"
    (version / "labels").mkdir(parents=True)
    (version / "masks").mkdir()
    for frame in range(4):
        key = f"{frame:06d}"
        if frame == 2:
            (version / "labels" / f"{key}.txt").write_text("", encoding="utf-8")
            continue
        lines = [_yolo(RAW_CLASS[oid], *box) for oid, box in sorted(BOXES.items())]
        (version / "labels" / f"{key}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        for oid, box in BOXES.items():
            (version / "masks" / f"{key}_obj{oid}.png").write_bytes(_mask(*box))
    (version / "objects.json").write_text(json.dumps([
        {"object_id": oid, "class_id": RAW_CLASS[oid], "class_name": NAMES[RAW_CLASS[oid]], "start_frame": 0}
        for oid in sorted(BOXES)
    ]), encoding="utf-8")
    (version / "split.json").write_text(json.dumps(SPLIT), encoding="utf-8")
    (version / "manifest.json").write_text(json.dumps({
        "frame": {"width": W, "height": H},
        "frameCount": 4,
        "classes": {str(cid): name for cid, name in NAMES.items()},
        "classCounts": {"3": 6, "7": 6},
    }), encoding="utf-8")
    return version


def _source_pixels(version: Path, frame: int) -> list[tuple[int, float, float, float, float]]:
    """The frame's boxes straight from the YOLO source, in pixels as (cid, x, y, w, h)."""
    rows = []
    for line in (version / "labels" / f"{frame:06d}.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 5:
            cid, cx, cy, w, h = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            rows.append((cid, (cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H))
    return rows


def test_export_yolo_writes_split_labels_with_contiguous_ids_and_data_yaml(version_dir):
    out = version_dir.parent / "yolo"
    export_yolo(version_dir, out)

    assert sorted(p.name for p in (out / "labels" / "train").iterdir()) == ["000000.txt", "000001.txt"]
    assert sorted(p.name for p in (out / "labels" / "val").iterdir()) == ["000002.txt", "000003.txt"]

    train0 = (out / "labels" / "train" / "000000.txt").read_text().splitlines()
    assert len(train0) == 2
    for line, source in zip(train0, _source_pixels(version_dir, 0)):
        cid, cx, cy, w, h = (float(p) for p in line.split())
        # Raw ids 3 and 7 became contiguous 0 and 1, in the same order and place.
        assert cid == (0 if source[0] == 3 else 1)
        # The normalised row round-trips to the source box within 1 px.
        assert abs((cx - w / 2) * W - source[1]) <= 1 and abs((cy - h / 2) * H - source[2]) <= 1
        assert abs(w * W - source[3]) <= 1 and abs(h * H - source[4]) <= 1

    # The empty frame is listed in its split but has no rows.
    assert (out / "labels" / "val" / "000002.txt").read_text() == ""

    data = yaml.safe_load((out / "data.yaml").read_text())
    assert data["names"] == {0: "car", 1: "truck"} and data["nc"] == 2
    assert data["train"] == "images/train" and data["val"] == "images/val"


def test_export_coco_boxes_round_trip_to_pixels_within_one_px(version_dir):
    out = version_dir.parent / "coco"
    export_coco(version_dir, out)

    for split in ("train", "val"):
        payload = json.loads((out / "annotations" / f"instances_{split}.json").read_text())
        by_frame = {img["id"]: img for img in payload["images"]}
        assert sorted(by_frame) == sorted(SPLIT[split])
        for frame in SPLIT[split]:
            assert by_frame[frame]["file_name"] == f"images/{split}/{frame:06d}.jpg"
        assert all(img["width"] == W and img["height"] == H for img in by_frame.values())

        assert payload["categories"] == [
            {"id": 0, "name": "car", "supercategory": ""},
            {"id": 1, "name": "truck", "supercategory": ""},
        ]

        per_frame: dict[int, list[dict]] = {}
        for ann in payload["annotations"]:
            assert ann["iscrowd"] == 0
            per_frame.setdefault(ann["image_id"], []).append(ann)

        # The empty frame (val only) is a listed image with no annotations.
        if 2 in by_frame:
            assert per_frame.get(2, []) == []

        for frame in SPLIT[split]:
            source = _source_pixels(version_dir, frame)
            got = sorted(per_frame.get(frame, []), key=lambda a: a["category_id"])
            assert len(got) == len(source)
            for ann, (cid, x, y, w, h) in zip(got, source):
                assert ann["category_id"] == (0 if cid == 3 else 1)
                ax, ay, aw, ah = ann["bbox"]
                assert abs(ax - x) <= 1 and abs(ay - y) <= 1 and abs(aw - w) <= 1 and abs(ah - h) <= 1
                assert abs(ann["area"] - w * h) <= 2 * max(w, h) + 1


def test_export_voc_writes_one_xml_per_frame_and_split_listings(version_dir):
    out = version_dir.parent / "voc"
    export_voc(version_dir, out)

    assert sorted(p.name for p in (out / "Annotations").iterdir()) == [f"{f:06d}.xml" for f in range(4)]
    assert (out / "ImageSets" / "Main" / "train.txt").read_text().splitlines() == ["000000", "000001"]
    assert (out / "ImageSets" / "Main" / "val.txt").read_text().splitlines() == ["000002", "000003"]

    root = ET.parse(out / "Annotations" / "000000.xml").getroot()
    assert root.tag == "annotation"
    assert root.findtext("size/width") == str(W) and root.findtext("size/height") == str(H)
    objects = root.findall("object")
    assert [o.findtext("name") for o in objects] == ["car", "truck"]
    for obj, (cid, x, y, w, h) in zip(objects, _source_pixels(version_dir, 0)):
        assert obj.findtext("bndbox/xmin") == f"{x:.1f}"
        assert obj.findtext("bndbox/ymin") == f"{y:.1f}"
        assert obj.findtext("bndbox/xmax") == f"{x + w:.1f}"
        assert obj.findtext("bndbox/ymax") == f"{y + h:.1f}"

    empty = ET.parse(out / "Annotations" / "000002.xml").getroot()
    assert empty.findall("object") == []


def test_export_masks_copies_only_kept_masks_into_splits_and_writes_classes(version_dir):
    out = version_dir.parent / "masks"
    export_masks(version_dir, out)

    assert sorted(p.name for p in (out / "masks" / "train").iterdir()) == [
        "000000_obj1.png", "000000_obj2.png", "000001_obj1.png", "000001_obj2.png",
    ]
    assert sorted(p.name for p in (out / "masks" / "val").iterdir()) == [
        "000003_obj1.png", "000003_obj2.png",
    ]
    # The empty frame has no masks in either split.
    assert not any("000002" in p.name for p in (out / "masks").rglob("*.png"))

    # A copied mask is pixel-identical to the version's mask.
    with Image.open(out / "masks" / "train" / "000000_obj1.png") as got, \
         Image.open(version_dir / "masks" / "000000_obj1.png") as want:
        assert np.array_equal(np.asarray(got), np.asarray(want))

    classes = json.loads((out / "classes.json").read_text())
    assert classes["objects"] == {"1": 0, "2": 1}
    assert classes["names"] == {"0": "car", "1": "truck"}
