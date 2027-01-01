"""Every sentence core's quality check can write reads back as its code, and a new check keeps decisions by frame, object and code."""

from __future__ import annotations

import pytest
from PIL import Image

from cvf_core.domain import quality_check as core
from occiplab_api.services.quality_findings import CODES, carry_over, findings_of, parse_finding


def _mask(path, pixels_box, size=(100, 100)):
    img = Image.new("L", size, 0)
    x1, y1, x2, y2 = pixels_box
    for y in range(y1, y2):
        for x in range(x1, x2):
            img.putpixel((x, y), 255)
    img.save(path)


def _run(tmp_path, frame_masks, objects, *, labels=None, centers=None, areas=None, frame=5):
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir(exist_ok=True)
    if labels is not None:
        (labels_dir / f"{frame:06d}.txt").write_text("\n".join(["0 .5 .5 .1 .1"] * labels), encoding="utf-8")
    meta = core._build_objects_meta(objects)
    return core._check_frame(frame, meta, frame_masks, labels_dir, centers or {}, areas or {}, (100, 100))


def test_every_sentence_core_writes_reads_back_as_its_code(tmp_path):
    objs = [{"object_id": i, "start_frame": 0, "end_frame": 20} for i in range(1, 9)]
    objs.append({"object_id": 9, "start_frame": 10, "end_frame": 20})  # not expected at frame 5
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not a png")
    empty = tmp_path / "empty.png"
    _mask(empty, (0, 0, 0, 0))
    tiny = tmp_path / "tiny.png"
    _mask(tiny, (0, 0, 3, 3))
    huge = tmp_path / "huge.png"
    _mask(huge, (0, 0, 100, 100))
    moved = tmp_path / "moved.png"
    _mask(moved, (90, 90, 99, 99))
    grown = tmp_path / "grown.png"
    _mask(grown, (0, 0, 50, 50))
    masks = {1: bad, 2: empty, 3: tiny, 4: huge, 5: moved, 6: grown, 9: empty}
    # 5 jumped from the opposite corner, 6 changed its area; 7 and 8 have no mask (8 ends before this frame below).
    centers = {5: (5.0, 5.0)}
    areas = {6: 100}
    errors, warnings = _run(tmp_path, masks, objs[:7] + [objs[8]], labels=0, centers=centers, areas=areas)
    errors2, warnings2 = _run(tmp_path, {}, [], labels=None, frame=6)

    sentences = [(s, "error") for s in errors + errors2] + [(s, "warning") for s in warnings + warnings2]
    seen = {parse_finding(s, sev)[1] for s, sev in sentences}
    expected = {
        "mask_unreadable", "empty_mask_expected", "empty_mask_unexpected", "mask_too_small", "mask_too_large",
        "center_jump", "area_change", "mask_missing", "label_mismatch", "label_file_missing",
    }
    assert seen == expected, sorted(set(expected) ^ seen)
    assert "other" not in seen and expected <= CODES
    for sentence, sev in sentences:
        _, code, severity = parse_finding(sentence, sev)
        assert severity == sev, sentence  # the severity the check gave it
    # The object reads back from the sentence, and the whole-frame ones have none.
    assert parse_finding("obj12: mask is extremely small (9 px)", "error")[0] == 12
    assert parse_finding("mask/label mismatch: 1 visible mask(s) but 2 label line(s)", "error")[0] is None


def test_a_sentence_it_does_not_know_is_other_with_its_text():
    issue = {"frameId": "000001", "errors": ["something new", "obj2: something newer"], "warnings": ["obj2: something newer"], "status": "pending"}
    found = findings_of(issue)
    assert [f["code"] for f in found] == ["other"] * 3
    assert [f["text"] for f in found][0] == "something new"
    assert len({f["id"] for f in found}) == 3
    assert [f["objectId"] for f in found] == [None, 2, 2]
    assert found[2]["severity"] == "warning"


def test_ids_are_made_from_frame_object_and_code_not_from_the_wording():
    a = findings_of({"frameId": "000007", "errors": ["obj3: mask is extremely small (10 px)"], "warnings": []})[0]
    b = findings_of({"frameId": "000007", "errors": ["obj3: mask is extremely small (55 px)"], "warnings": []})[0]
    assert a["id"] == b["id"]
    assert findings_of({"frameId": "000008", "errors": ["obj3: mask is extremely small (10 px)"], "warnings": []})[0]["id"] != a["id"]


def _issue(frame, errors, status="pending", decided=None):
    issue = {"frameId": frame, "errors": errors, "warnings": [], "status": status}
    if decided:
        issue["findingStatus"] = decided
    return issue


def test_a_new_check_keeps_a_decision_when_frame_object_and_code_are_the_same():
    old_issue = _issue("000001", ["obj1: mask is extremely small (10 px)"], "accepted")
    fresh = [_issue("000001", ["obj1: mask is extremely small (12 px)"])]  # the number moved, the finding did not
    out = carry_over([old_issue], fresh)
    assert out[0]["status"] == "accepted"


def test_a_new_finding_in_a_decided_frame_keeps_it_pending():
    old_issue = _issue("000001", ["obj1: mask is extremely small (10 px)"], "accepted")
    fresh = [_issue("000001", ["obj1: mask is extremely small (10 px)", "obj2: no mask found but object is expected to be visible"])]
    out = carry_over([old_issue], fresh)
    assert out[0]["status"] == "pending"
    assert [f["status"] for f in findings_of(out[0])] == ["accepted", "pending"]


def test_decisions_of_objects_tracked_again_are_dropped():
    old_issue = _issue("000001", ["obj1: mask is extremely small (10 px)", "obj2: large center jump (0.50)"], "accepted")
    fresh = [_issue("000001", ["obj1: mask is extremely small (10 px)", "obj2: large center jump (0.60)"])]
    out = carry_over([old_issue], fresh, retracked={2})
    assert out[0]["status"] == "pending"
    assert [f["status"] for f in findings_of(out[0])] == ["accepted", "pending"]
    assert carry_over([old_issue], fresh, retracked={1, 2})[0]["status"] == "pending"


def test_an_ignored_frame_stays_ignored_only_when_flagged_for_the_same_findings():
    old_issue = _issue("000001", ["obj1: mask is extremely small (10 px)"], "ignored")
    same = carry_over([old_issue], [_issue("000001", ["obj1: mask is extremely small (9 px)"])])
    more = carry_over([old_issue], [_issue("000001", ["obj1: mask is extremely small (9 px)", "obj2: large center jump (0.5)"])])
    again = carry_over([old_issue], [_issue("000001", ["obj1: mask is extremely small (9 px)"])], retracked={1})
    assert same[0]["status"] == "ignored"
    assert more[0]["status"] == "pending" and again[0]["status"] == "pending"


def test_tracked_times_fail_closed():
    from types import SimpleNamespace

    from occiplab_api.services.quality_findings import retracked_objects

    objs = [
        SimpleNamespace(object_id=1, tracked_at="2026-01-01T00:00:00+00:00"),
        SimpleNamespace(object_id=2, tracked_at="2026-03-01T00:00:00+00:00"),
        SimpleNamespace(object_id=3, tracked_at="garbage"),
        SimpleNamespace(object_id=4, tracked_at=None),
    ]
    assert retracked_objects(objs, "2026-02-01T00:00:00+00:00") == {2, 3}
    # An old record with no check time: every object that was tracked is treated as tracked again.
    assert retracked_objects(objs, None) == {1, 2, 3}
    assert retracked_objects(objs, "not a time") == {1, 2, 3}
