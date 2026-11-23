"""Q1: unit tests for cvf_core.domain.exclusions (reviewer exclusions).

Covers parsing, the on-disk loader (missing / empty / malformed documents) and
the apply helpers. Uses ``tmp_path`` for the on-disk shape.
"""

import json

from cvf_core.domain.exclusions import Exclusions, load_exclusions, parse_exclusions


def _write(dataset_dir, payload) -> None:
    review = dataset_dir / "review"
    review.mkdir(parents=True, exist_ok=True)
    (review / "exclusions.json").write_text(json.dumps(payload), encoding="utf-8")


def test_parse_extracts_ignored_frames_and_hidden_objects():
    raw = {
        "ignoredFrames": [3, 7],
        "notVisible": {"5": [1, 2], "9": [4]},
    }
    exclusions = parse_exclusions(raw)
    assert exclusions.ignored_frames == frozenset({3, 7})
    assert exclusions.hidden_objects(5) == frozenset({1, 2})
    assert exclusions.hidden_objects(9) == frozenset({4})
    assert exclusions.hidden_objects(11) == frozenset()


def test_parse_is_tolerant_of_malformed_parts():
    raw = {
        "ignoredFrames": [3, "x", "7", None, -1],
        "notVisible": {"5": [1, "y", 2], "bad": "not-a-list", "6": ["-3"]},
    }
    exclusions = parse_exclusions(raw)
    # Only digit strings survive; "-1" is not a valid frame index.
    assert exclusions.ignored_frames == frozenset({3, 7})
    assert exclusions.hidden_objects(5) == frozenset({1, 2})
    # A non-list value for a frame is skipped entirely.
    assert 5 in exclusions.not_visible and "bad" not in exclusions.not_visible


def test_parse_of_a_non_dict_yields_an_empty_exclusions():
    for raw in (None, [], "ignored", 42):
        exclusions = parse_exclusions(raw)
        assert exclusions.empty is True
        assert exclusions.ignored_frames == frozenset()
        assert exclusions.not_visible == {}


def test_load_returns_none_exclusions_when_the_file_is_missing():
    exclusions = load_exclusions("/nonexistent/dataset/dir")
    assert exclusions.empty is True


def test_load_returns_none_exclusions_for_an_unreadable_or_invalid_file(tmp_path):
    _write(tmp_path, {")": "not json"})  # invalid JSON
    assert load_exclusions(tmp_path).empty is True
    _write(tmp_path, {"ignoredFrames": [1]})
    # A valid document is read back.
    assert load_exclusions(tmp_path).ignored_frames == frozenset({1})


def test_load_skips_duplicate_frames_and_objects_without_error(tmp_path):
    _write(tmp_path, {"ignoredFrames": [3, 3, 7], "notVisible": {"5": [1, 1, 2]}})
    exclusions = load_exclusions(tmp_path)
    # Duplicates collapse into the set semantics.
    assert exclusions.ignored_frames == frozenset({3, 7})
    assert exclusions.hidden_objects(5) == frozenset({1, 2})


def test_empty_property_reflects_both_collections():
    assert Exclusions().empty is True
    assert Exclusions(ignored_frames=frozenset({1})).empty is False
    assert Exclusions(not_visible={5: frozenset({1})}).empty is False
    assert Exclusions(ignored_frames=frozenset({1}), not_visible={5: frozenset({1})}).empty is False
