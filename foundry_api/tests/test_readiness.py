"""The readiness rules: each threshold, the order, the suppressions, the texts and the two worked examples."""

from __future__ import annotations

import asyncio

from foundry_api.readiness import check, with_readiness


def _v(frames=640, counts=None, train=None, val=None):
    split = {} if train is None else {"train": train, "val": val}
    return {"frameCount": frames, "classCounts": counts if counts is not None else {"0": 500, "1": 500}, "split": split}


NAMES = {"0": "car", "1": "person"}


def _codes(version, names=NAMES):
    return [w.code for w in check(version, names)]


def test_a_healthy_version_has_no_warnings():
    assert check(_v(train=512, val=128), NAMES) == []


def test_validation_empty_fires_only_at_zero():
    assert _codes(_v(train=640, val=0)) == ["validation_empty"]
    assert "validation_empty" not in _codes(_v(train=639, val=1))


def test_few_frames_at_and_around_49_50():
    assert _codes(_v(frames=49, train=40, val=9)) == ["few_frames"]
    assert _codes(_v(frames=50, train=40, val=10)) == ["small_dataset"]
    assert _codes(_v(frames=199, train=160, val=39)) == ["small_dataset"]
    assert _codes(_v(frames=200, train=160, val=40)) == []


def test_validation_small_thresholds_and_suppression_by_few_frames():
    assert _codes(_v(train=631, val=9)) == ["validation_small"]
    assert _codes(_v(train=630, val=10)) == []
    assert _codes(_v(frames=49, train=45, val=4)) == ["few_frames"]


def test_split_rules_are_skipped_without_integer_train_and_val():
    assert _codes(_v()) == []
    assert _codes({**_v(), "split": {"train": True, "val": 0}}) == []
    assert _codes({**_v(), "split": {"train": 5, "val": "0"}}) == []


def test_order_of_the_codes():
    version = _v(frames=40, counts={"0": 100, "1": 5}, train=40, val=0)
    assert _codes(version, {"0": "0", "1": "person"}) == ["validation_empty", "few_frames", "unnamed_class", "class_rare"]
    one = _v(frames=100, counts={"0": 100}, train=90, val=10)
    assert _codes(one, {"0": "0"}) == ["unnamed_class", "single_class", "small_dataset"]


def test_unnamed_rules_and_unknown_names():
    assert _codes(_v(), {"0": "class_3", "1": "  "}) == ["unnamed_class"]
    assert _codes(_v(), {"0": "car"}) == ["unnamed_class"]  # class 1 is missing, so its id is its name
    assert _codes(_v(), None) == []
    empty = check(_v(), {"0": "car", "1": ""})[0]
    assert empty.reason == "Class 1 has no name, so the trained model will report what it finds under its number."
    both = check(_v(), {"0": "0", "1": "class_1"})[0]
    assert both.reason == "Classes 0 and class_1 have no real names, so the trained model will report what it finds under those names."
    assert both.next_step == "Rename the classes in the job and publish again."


def test_unnamed_reason_lists_names():
    two = [w for w in check(_v(counts={"0": 100, "1": 100}), {"0": "7", "1": "class_3"}) if w.code == "unnamed_class"][0]
    assert two.reason == "Classes 7 and class_3 have no real names, so the trained model will report what it finds under those names."
    assert two.class_ids == ("0", "1")
    four = [w for w in check(_v(counts={str(i): 100 for i in range(4)}),
                             {"0": "7", "1": "8", "2": "9", "3": "10"}) if w.code == "unnamed_class"][0]
    assert four.reason.startswith("Classes 7, 8, 9 and 1 more have no real names")
    assert four.class_ids == ("0", "1", "2", "3")
    blank = [w for w in check(_v(counts={"0": 100, "1": 100, "2": 100}),
                              {"0": "7", "1": "", "2": "class_3"}) if w.code == "unnamed_class"][0]
    assert blank.reason.startswith("Classes 7, class 1 and class_3 have no real names")
    assert blank.class_ids == ("0", "1", "2")


def test_class_rare_thresholds_and_needs_two_classes():
    # average 500; 124 < 125 is rare, 125 is not
    assert _codes(_v(counts={"0": 876, "1": 124})) == ["class_rare"]
    assert _codes(_v(counts={"0": 875, "1": 125})) == []
    # under 10 boxes is rare even when the average is small
    assert _codes(_v(counts={"0": 12, "1": 9})) == ["class_rare"]
    assert _codes(_v(counts={"0": 12, "1": 10})) == []
    assert _codes(_v(counts={"0": 3})) == ["single_class"]


def _rare_reason(counts, names):
    return next(w for w in check(_v(counts=counts), names) if w.code == "class_rare").reason


def test_class_rare_reason_says_which_condition_is_true():
    three = {"0": "car", "1": "bus", "2": "van"}
    # share only (20 is under a quarter of 340, but not under 10), one and several
    assert _rare_reason({"0": 1000, "1": 20}, three) == (
        "bus has 20 labelled boxes, under a quarter of the average of 510 per class. The model will often miss it.")
    assert _rare_reason({"0": 1000, "1": 10, "2": 10}, three) == (
        "bus and van have few labelled boxes compared with the average of 340 per class. The model will often miss them.")
    # floor only, one and several
    assert _rare_reason({"0": 9, "1": 12}, three) == "car has 9 labelled boxes, fewer than 10. The model will often miss it."
    assert _rare_reason({"0": 8, "1": 8}, three) == (
        "car and bus have fewer than 10 labelled boxes each. The model will often miss them.")
    # both conditions
    assert _rare_reason({"0": 1000, "1": 5}, three) == (
        "bus has 5 labelled boxes, under a quarter of the average of 502 per class. The model will often miss it.")
    assert _rare_reason({"0": 1000, "1": 5, "2": 5}, three) == (
        "bus and van have few labelled boxes compared with the average of 337 per class. The model will often miss them.")
    # mixed with floor only: bus is only under 10, car is under both (average 22), so the floor sentence is the true one
    assert _rare_reason({"0": 4, "1": 8, "2": 54}, three) == (
        "car and bus have fewer than 10 labelled boxes each. The model will often miss them.")
    # mixed with share only: bus is only under the share, van is under both, so the share sentence is the true one
    assert _rare_reason({"0": 2000, "1": 100, "2": 9}, three) == (
        "bus and van have few labelled boxes compared with the average of 703 per class. The model will often miss them.")


def test_class_rare_singular():
    assert _rare_reason({"0": 1000, "1": 1}, NAMES) == (
        "person has 1 labelled box, under a quarter of the average of 500 per class. The model will often miss it.")
    assert _rare_reason({"0": 1000, "1": 2}, NAMES) == (
        "person has 2 labelled boxes, under a quarter of the average of 501 per class. The model will often miss it.")


def test_many_names_are_listed_with_and_k_more_and_every_id_is_kept():
    counts = {str(i): 1000 for i in range(12)} | {"10": 1, "2": 1, "3": 1, "4": 1, "5": 1}
    warning = [w for w in check(_v(counts=counts), {str(i): f"c{i}" for i in range(12)}) if w.code == "class_rare"][0]
    assert warning.class_ids == ("2", "3", "4", "5", "10")
    assert warning.reason.startswith("c2, c3, c4 and 2 more have few labelled boxes")
    unnamed = [w for w in check(_v(counts=counts), {}) if w.code == "unnamed_class"][0]
    assert unnamed.reason.startswith("Classes 0, 1, 2 and 9 more have no real names")
    assert len(unnamed.class_ids) == 12 and unnamed.class_ids[:3] == ("0", "1", "2")


def test_names_are_cut_to_forty_characters():
    long = "x" * 60
    warning = check(_v(counts={"0": 1000, "1": 1}), {"0": "car", "1": long})[0]
    assert "x" * 39 + "…" in warning.reason and "x" * 40 not in warning.reason
    exact = "y" * 40
    assert exact in check(_v(counts={"0": 1000, "1": 1}), {"0": "car", "1": exact})[0].reason


def test_worked_example_one_unnamed_single_class():
    version = {"frameCount": 640, "classCounts": {"0": 1920}, "split": {"train": 512, "val": 128}}
    found = check(version, {"0": "0"})
    assert [w.code for w in found] == ["unnamed_class", "single_class"]
    assert found[0].reason == 'Class 0 is named "0", so the trained model will report what it finds as "0".'
    assert found[0].next_step == "Rename the class in the job and publish again."
    assert found[1].severity == "info"
    assert found[1].reason.startswith("Only one class is labelled (0). The model will find it")


def test_worked_example_warehouse():
    version = {"frameCount": 142, "classCounts": {"0": 410, "1": 260, "2": 12}, "split": {"train": 114, "val": 28}}
    found = check(version, {"0": "forklift", "1": "person", "2": "pallet"})
    assert [w.code for w in found] == ["class_rare", "small_dataset"]
    assert found[0].class_ids == ("2",)
    assert found[0].reason == ("pallet has 12 labelled boxes, under a quarter of the average of 227 per class. "
                               "The model will often miss it.")
    assert found[0].next_step == "Label more pallets in the job and publish again, or remove the class if you do not need it."
    assert found[1].reason == "142 frames are labelled. That is enough to try, but expect a rough first model."


def test_with_readiness_only_touches_ready_versions():
    class Source:
        async def class_names(self, job_id, version_id):
            return {"0": "car", "1": "person"}

    ready = {"state": "ready", "jobId": "j", "versionId": "v", **_v(frames=10, train=9, val=1)}
    failed = {"state": "failed", "jobId": "j", "versionId": "w"}
    done = asyncio.run(with_readiness(Source(), [ready, failed]))
    assert done[0]["classNames"] == {"0": "car", "1": "person"}
    assert done[0]["readiness"][0]["code"] == "few_frames" and "nextStep" in done[0]["readiness"][0]
    assert "readiness" not in done[1] and "classNames" not in done[1]
