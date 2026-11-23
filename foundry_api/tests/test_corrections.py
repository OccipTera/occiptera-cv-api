"""Dropping the corrections of the objects a run re-tracks, and nothing else.

The rule is ``draft_state.drop_object_corrections``; ``corrections.plan_drop``
applies it for several objects at once and ``corrections.apply_drop`` /
``count_drop`` move it to and from the blob. Box overrides and "not visible"
marks belong to an object and go with it; excluded (ignored) frames belong to
the frame and are never dropped (design contract section 2).
"""

from __future__ import annotations

import copy
import json

from cvf_core.blob import keys
from cvf_core.domain.exclusions import Exclusions, parse_exclusions
from foundry_api import corrections
from foundry_api.tests.fakes.blob import FakeBlobClient

JOB = "job-drop"
CONTAINER = "datasets"


def _overrides() -> dict[str, dict[str, object]]:
    return {
        "000000": {"1": [1.0, 1.0, 2.0, 2.0], "2": [3.0, 3.0, 4.0, 4.0]},
        "000001": {"2": [5.0, 5.0, 6.0, 6.0]},
        "000002": {"3": [7.0, 7.0, 8.0, 8.0]},
        "000003": {"1": None, "3": [9.0, 9.0, 10.0, 10.0]},
    }


def _exclusions() -> Exclusions:
    return Exclusions(
        ignored_frames=frozenset({1}),
        not_visible={0: frozenset({2}), 2: frozenset({2, 3}), 5: frozenset({1})},
    )


def test_plan_drop_for_one_object_counts_every_correction_and_leaves_the_rest():
    overrides = _overrides()
    exclusions = _exclusions()
    new_overrides, new_exclusions, dropped = corrections.plan_drop(overrides, exclusions, [2])
    # Object 2: an override on frame 0, an override on frame 1, not-visible on 0 and 2.
    assert dropped == 4
    # Object 2's corrections are gone; the others are untouched.
    assert new_overrides == {
        "000000": {"1": [1.0, 1.0, 2.0, 2.0]},
        "000002": {"3": [7.0, 7.0, 8.0, 8.0]},
        "000003": {"1": None, "3": [9.0, 9.0, 10.0, 10.0]},
    }
    assert new_exclusions.ignored_frames == frozenset({1})
    assert new_exclusions.not_visible == {2: frozenset({3}), 5: frozenset({1})}


def test_plan_drop_for_several_objects_sums_the_counts():
    overrides = _overrides()
    exclusions = _exclusions()
    new_overrides, new_exclusions, dropped = corrections.plan_drop(overrides, exclusions, [1, 2, 3])
    # 1: 2 overrides (frames 0, 3) + not-visible on 5 = 3. 2: 4 (above). 3: 2 overrides (frames 2, 3) + not-visible on 2 = 3.
    assert dropped == 10
    assert new_overrides == {}
    assert new_exclusions.not_visible == {}
    # Ignored frames are frame-level and are never dropped.
    assert new_exclusions.ignored_frames == frozenset({1})


def test_plan_drop_with_from_frame_keeps_earlier_corrections():
    overrides = _overrides()
    exclusions = _exclusions()
    new_overrides, new_exclusions, dropped = corrections.plan_drop(overrides, exclusions, [2], from_frame=1)
    # Only object 2 at frame >= 1: the override on frame 1 and not-visible on frame 2.
    assert dropped == 2
    assert new_overrides["000000"] == {"1": [1.0, 1.0, 2.0, 2.0], "2": [3.0, 3.0, 4.0, 4.0]}
    assert "000001" not in new_overrides
    assert new_exclusions.not_visible == {0: frozenset({2}), 2: frozenset({3}), 5: frozenset({1})}


def test_plan_drop_does_not_mutate_its_inputs():
    overrides = _overrides()
    exclusions = _exclusions()
    overrides_before = copy.deepcopy(overrides)
    exclusions_before = exclusions
    corrections.plan_drop(overrides, exclusions, [1, 2, 3])
    assert overrides == overrides_before
    assert exclusions == exclusions_before


def test_plan_drop_with_no_matching_objects_changes_nothing():
    overrides = _overrides()
    exclusions = _exclusions()
    new_overrides, new_exclusions, dropped = corrections.plan_drop(overrides, exclusions, [99])
    assert dropped == 0
    assert new_overrides == overrides
    assert new_exclusions == exclusions


def _seed(blob: FakeBlobClient) -> None:
    blob.upload_bytes(
        json.dumps(_overrides(), indent=2).encode("utf-8"), CONTAINER,
        keys.dataset_key(JOB, corrections.OVERRIDES_KEY), "application/json",
    )
    blob.upload_bytes(
        json.dumps(corrections.exclusions_to_json(_exclusions()), indent=2).encode("utf-8"), CONTAINER,
        keys.dataset_key(JOB, corrections.EXCLUSIONS_KEY), "application/json",
    )


def test_apply_drop_reads_both_documents_writes_both_and_returns_the_count(tmp_path):
    blob = FakeBlobClient(tmp_path / "blob")
    blob.ensure_containers([CONTAINER])
    _seed(blob)
    dropped = corrections.apply_drop(blob, CONTAINER, JOB, [2])
    assert dropped == 4
    overrides = json.loads(blob.download_bytes(CONTAINER, keys.dataset_key(JOB, corrections.OVERRIDES_KEY)))
    exclusions = parse_exclusions(json.loads(blob.download_bytes(CONTAINER, keys.dataset_key(JOB, corrections.EXCLUSIONS_KEY))))
    assert "2" not in overrides.get("000000", {})
    assert "000001" not in overrides
    assert exclusions.not_visible.get(0, frozenset()) == frozenset()
    assert exclusions.not_visible[2] == frozenset({3})
    assert exclusions.ignored_frames == frozenset({1})


def test_apply_drop_with_nothing_to_drop_writes_nothing_and_returns_zero(tmp_path):
    blob = FakeBlobClient(tmp_path / "blob")
    blob.ensure_containers([CONTAINER])
    _seed(blob)
    before = {
        corrections.OVERRIDES_KEY: blob.download_bytes(CONTAINER, keys.dataset_key(JOB, corrections.OVERRIDES_KEY)),
        corrections.EXCLUSIONS_KEY: blob.download_bytes(CONTAINER, keys.dataset_key(JOB, corrections.EXCLUSIONS_KEY)),
    }
    dropped = corrections.apply_drop(blob, CONTAINER, JOB, [99])
    assert dropped == 0
    for key, data in before.items():
        assert blob.download_bytes(CONTAINER, keys.dataset_key(JOB, key)) == data


def test_apply_drop_with_no_objects_writes_nothing(tmp_path):
    blob = FakeBlobClient(tmp_path / "blob")
    blob.ensure_containers([CONTAINER])
    _seed(blob)
    assert corrections.apply_drop(blob, CONTAINER, JOB, []) == 0


def test_count_drop_counts_without_writing(tmp_path):
    blob = FakeBlobClient(tmp_path / "blob")
    blob.ensure_containers([CONTAINER])
    _seed(blob)
    before = {
        corrections.OVERRIDES_KEY: blob.download_bytes(CONTAINER, keys.dataset_key(JOB, corrections.OVERRIDES_KEY)),
        corrections.EXCLUSIONS_KEY: blob.download_bytes(CONTAINER, keys.dataset_key(JOB, corrections.EXCLUSIONS_KEY)),
    }
    assert corrections.count_drop(blob, CONTAINER, JOB, [1, 2]) == 7
    # A dry run: neither document changed.
    for key, data in before.items():
        assert blob.download_bytes(CONTAINER, keys.dataset_key(JOB, key)) == data


def test_exclusions_to_json_round_trips_with_parse_exclusions():
    exclusions = Exclusions(
        ignored_frames=frozenset({7, 1, 3}),
        not_visible={2: frozenset({5, 1}), 9: frozenset({4})},
    )
    raw = corrections.exclusions_to_json(exclusions)
    assert raw == {
        "ignoredFrames": [1, 3, 7],
        "notVisible": {"2": [1, 5], "9": [4]},
    }
    assert parse_exclusions(raw) == exclusions


def test_exclusions_to_json_of_an_empty_set_is_the_empty_shape():
    raw = corrections.exclusions_to_json(Exclusions())
    assert raw == {"ignoredFrames": [], "notVisible": {}}
    assert parse_exclusions(raw) == Exclusions()
