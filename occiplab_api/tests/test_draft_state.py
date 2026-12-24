"""Q32: the draft rules, pinned one rule per test against the contract.

The contract is ``docs/design/core-flow/README.md``: section 2 (object states
and which corrections an action drops) and section 3 (the publish checklist).
Every rule in ``occiplab_api/draft_state.py`` is table-driven here so a
behaviour change either updates the contract first or fails loudly.
"""

from __future__ import annotations

import pytest

from cvf_core.domain.exclusions import Exclusions
from cvf_core.domain.models import BoundingBox, ObjectTrack, Reanchor
from occiplab_api.draft_state import (
    Blocker,
    ObjectBusy,
    PublishFacts,
    TrackState,
    check_can_delete,
    drop_object_corrections,
    next_state_on_edit,
    next_state_on_run_end,
    objects_to_track,
    parse_state,
    publish_blockers,
    seed_changed,
)


def make_object(
    object_id: int = 1,
    class_id: int = 0,
    class_name: str = "car",
    start_frame: int = 0,
    x1: float = 10.0,
    y1: float = 20.0,
    x2: float = 110.0,
    y2: float = 120.0,
    end_frame: int | None = None,
    track_state: str = "new",
) -> ObjectTrack:
    return ObjectTrack(
        object_id=object_id,
        class_id=class_id,
        class_name=class_name,
        start_frame=start_frame,
        initial_bbox=BoundingBox(x1, y1, x2, y2),
        end_frame=end_frame,
        track_state=track_state,
    )


# --- parse_state -----------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("new", TrackState.NEW),
        ("tracking", TrackState.TRACKING),
        ("tracked", TrackState.TRACKED),
        ("stale", TrackState.STALE),
        ("TRACKED", TrackState.TRACKED),  # case-insensitive
        (None, TrackState.NEW),  # missing -> default
        ("bogus", TrackState.NEW),  # unknown -> default
        ("", TrackState.NEW),
    ],
)
def test_parse_state_reads_known_values_and_falls_back_to_the_default(raw, expected):
    assert parse_state(raw) is expected


def test_parse_state_uses_the_given_default_for_unknown_values():
    assert parse_state(None, default=TrackState.TRACKED) is TrackState.TRACKED
    assert parse_state("nope", default=TrackState.STALE) is TrackState.STALE


# --- seed_changed ----------------------------------------------------------


@pytest.mark.parametrize(
    "changed_field",
    ["x1", "y1", "x2", "y2"],
)
def test_moving_any_seed_box_edge_by_one_pixel_is_a_seed_change(changed_field):
    old = make_object()
    new = make_object(**{changed_field: getattr(old.initial_bbox, changed_field) + 1.0})
    assert seed_changed(old, new) is True


def test_a_sub_pixel_seed_move_is_not_a_seed_change():
    old = make_object()
    new = make_object(x1=old.initial_bbox.x1 + 1e-9)
    assert seed_changed(old, new) is False


def test_changing_only_the_seed_frame_is_a_seed_change():
    old = make_object()
    new = make_object(start_frame=old.start_frame + 1)
    assert seed_changed(old, new) is True


def test_changing_only_the_class_is_not_a_seed_change():
    old = make_object()
    new = make_object(class_id=old.class_id + 1, class_name="truck")
    assert seed_changed(old, new) is False


def test_changing_only_the_end_frame_is_not_a_seed_change():
    old = make_object()
    new = make_object(end_frame=100)
    assert seed_changed(old, new) is False


def test_an_identical_object_is_not_a_seed_change():
    old = make_object()
    assert seed_changed(old, make_object()) is False


# --- next_state_on_edit ----------------------------------------------------


def test_a_tracked_object_whose_seed_box_moves_becomes_stale():
    old = make_object(track_state="tracked")
    new = make_object(x1=old.initial_bbox.x1 + 1.0)
    assert next_state_on_edit(TrackState.TRACKED, old, new) is TrackState.STALE


def test_a_tracked_object_whose_seed_frame_moves_becomes_stale():
    old = make_object(track_state="tracked")
    new = make_object(start_frame=old.start_frame + 1)
    assert next_state_on_edit(TrackState.TRACKED, old, new) is TrackState.STALE


def test_a_tracked_object_whose_class_changes_keeps_tracked():
    old = make_object(track_state="tracked")
    new = make_object(class_id=old.class_id + 1, class_name="truck")
    assert next_state_on_edit(TrackState.TRACKED, old, new) is TrackState.TRACKED


def test_a_tracked_object_whose_end_frame_changes_keeps_tracked():
    old = make_object(track_state="tracked")
    new = make_object(end_frame=100)
    assert next_state_on_edit(TrackState.TRACKED, old, new) is TrackState.TRACKED


@pytest.mark.parametrize(
    "state",
    [TrackState.NEW, TrackState.STALE],
)
def test_a_non_tracked_object_keeps_its_state_when_its_seed_changes(state):
    old = make_object()
    new = make_object(x1=old.initial_bbox.x1 + 1.0)
    assert next_state_on_edit(state, old, new) is state


def test_saving_a_tracked_object_unchanged_keeps_tracked():
    old = make_object(track_state="tracked")
    assert next_state_on_edit(TrackState.TRACKED, old, make_object()) is TrackState.TRACKED


def test_editing_an_object_while_tracking_is_refused():
    old = make_object()
    new = make_object(x1=old.initial_bbox.x1 + 1.0)
    with pytest.raises(ObjectBusy) as exc_info:
        next_state_on_edit(TrackState.TRACKING, old, new)
    assert exc_info.value.object_id == old.object_id
    assert "1" in str(exc_info.value)


def test_saving_a_tracking_object_unchanged_is_allowed():
    old = make_object()
    assert next_state_on_edit(TrackState.TRACKING, old, make_object()) is TrackState.TRACKING


def test_adding_a_reanchor_is_not_a_seed_change():
    # Contract: a re-anchor at frame f starts a run (tracked -> tracking);
    # it is not a seed edit, so it must not mark the object stale.
    old = make_object(track_state="tracked")
    new = make_object(track_state="tracked")
    new.reanchors.append(Reanchor(frame=5, bbox=old.initial_bbox))
    assert seed_changed(old, new) is False
    assert next_state_on_edit(TrackState.TRACKED, old, new) is TrackState.TRACKED


# --- check_can_delete ------------------------------------------------------


@pytest.mark.parametrize(
    "state",
    [TrackState.NEW, TrackState.TRACKED, TrackState.STALE],
)
def test_deleting_an_object_outside_a_run_is_allowed(state):
    check_can_delete(state, 7)  # must not raise


def test_deleting_an_object_while_tracking_is_refused():
    with pytest.raises(ObjectBusy) as exc_info:
        check_can_delete(TrackState.TRACKING, 7)
    assert exc_info.value.object_id == 7


# --- next_state_on_run_end -------------------------------------------------


def test_a_run_that_finishes_leaves_the_object_tracked():
    assert next_state_on_run_end(TrackState.TRACKING, "finished") is TrackState.TRACKED


@pytest.mark.parametrize("outcome", ["failed", "cancelled"])
def test_a_run_that_fails_or_is_cancelled_sends_the_object_back_to_new(outcome):
    assert next_state_on_run_end(TrackState.TRACKING, outcome) is TrackState.NEW


@pytest.mark.parametrize(
    "state",
    [TrackState.NEW, TrackState.TRACKED, TrackState.STALE],
)
def test_an_object_not_in_a_run_keeps_its_state_when_a_run_ends(state):
    assert next_state_on_run_end(state, "finished") is state
    assert next_state_on_run_end(state, "cancelled") is state


# --- objects_to_track ------------------------------------------------------


def test_the_changed_scope_tracks_only_new_and_stale_objects():
    objects = [
        make_object(1, track_state="new"),
        make_object(2, track_state="tracked"),
        make_object(3, track_state="stale"),
        make_object(4, track_state="tracking"),
    ]
    assert objects_to_track(objects) == [1, 3]


def test_the_all_scope_tracks_every_object():
    objects = [
        make_object(1, track_state="new"),
        make_object(2, track_state="tracked"),
        make_object(3, track_state="stale"),
        make_object(4, track_state="tracking"),
    ]
    assert objects_to_track(objects, scope="all") == [1, 2, 3, 4]


def test_the_result_is_sorted_regardless_of_input_order():
    objects = [make_object(9, track_state="stale"), make_object(2, track_state="new")]
    assert objects_to_track(objects) == [2, 9]


def test_an_empty_draft_tracks_nothing():
    assert objects_to_track([]) == []
    assert objects_to_track([], scope="all") == []


# --- drop_object_corrections -----------------------------------------------


def _overrides() -> dict[str, dict[str, object]]:
    # Frame keys are zero-padded, object keys are strings (overrides.py shape).
    return {
        "000001": {"1": [1.0, 2.0, 3.0, 4.0], "2": [5.0, 6.0, 7.0, 8.0]},
        "000005": {"1": None},  # a deleted box is still a correction
        "000009": {"1": [9.0, 9.0, 9.0, 9.0], "3": [0.0, 0.0, 1.0, 1.0]},
    }


def _exclusions() -> Exclusions:
    return Exclusions(
        ignored_frames=frozenset({1, 5, 9}),
        not_visible={
            5: frozenset({1, 2}),
            7: frozenset({1}),
        },
    )


def test_dropping_from_frame_none_removes_every_correction_of_the_object():
    overrides, exclusions, dropped = drop_object_corrections(_overrides(), _exclusions(), 1)
    assert overrides == {
        "000001": {"2": [5.0, 6.0, 7.0, 8.0]},
        "000009": {"3": [0.0, 0.0, 1.0, 1.0]},
    }
    # The not-visible mark shared with object 2 keeps object 2 only.
    assert exclusions.not_visible == {5: frozenset({2})}
    assert dropped == 5  # frames 1, 5, 9 overrides + frames 5, 7 not-visible


def test_dropping_from_a_middle_frame_keeps_earlier_corrections():
    overrides, exclusions, dropped = drop_object_corrections(_overrides(), _exclusions(), 1, from_frame=5)
    # Frame 5 is the first dropped frame (>= from_frame): only frame 1's
    # correction for object 1 survives, and object 2's entries are untouched.
    assert overrides == {
        "000001": {"1": [1.0, 2.0, 3.0, 4.0], "2": [5.0, 6.0, 7.0, 8.0]},
        "000009": {"3": [0.0, 0.0, 1.0, 1.0]},
    }
    # Frame 5's not-visible mark keeps object 2; frame 7's is gone.
    assert exclusions.not_visible == {5: frozenset({2})}
    assert dropped == 4  # frames 5, 9 overrides + frames 5, 7 not-visible


def test_dropping_from_a_frame_past_the_last_keeps_everything():
    overrides, exclusions, dropped = drop_object_corrections(_overrides(), _exclusions(), 1, from_frame=100)
    assert overrides == _overrides()
    assert exclusions.not_visible == {5: frozenset({1, 2}), 7: frozenset({1})}
    assert dropped == 0


def test_dropping_for_an_object_with_no_corrections_changes_nothing():
    overrides, exclusions, dropped = drop_object_corrections(_overrides(), _exclusions(), 99)
    assert overrides == _overrides()
    assert exclusions.not_visible == {5: frozenset({1, 2}), 7: frozenset({1})}
    assert dropped == 0


def test_excluded_frames_are_never_touched():
    overrides, exclusions, _ = drop_object_corrections(_overrides(), _exclusions(), 1)
    assert exclusions.ignored_frames == frozenset({1, 5, 9})


def test_the_inputs_are_not_mutated():
    overrides = _overrides()
    exclusions = _exclusions()
    snapshot_overrides = {k: dict(v) for k, v in overrides.items()}
    snapshot_not_visible = dict(exclusions.not_visible)
    drop_object_corrections(overrides, exclusions, 1)
    assert overrides == snapshot_overrides
    assert exclusions.not_visible == snapshot_not_visible


def test_non_dict_frame_entries_pass_through_untouched():
    overrides = {"000001": "corrupt"}
    _, _, dropped = drop_object_corrections(overrides, Exclusions(), 1)
    assert overrides == {"000001": "corrupt"}
    assert dropped == 0


# --- publish_blockers ------------------------------------------------------


def _facts(**overrides) -> PublishFacts:
    base = dict(
        object_states=(TrackState.TRACKED,),
        run_active=False,
        flagged_pending=0,
        frames_remaining=10,
    )
    base.update(overrides)
    return PublishFacts(**base)


def test_a_fully_prepared_draft_has_no_blockers():
    assert publish_blockers(_facts()) == []


def test_a_draft_with_no_objects_is_blocked_in_annotate():
    blockers = publish_blockers(_facts(object_states=()))
    assert blockers == [Blocker("no_objects", "Add at least one object to the video.", "annotate")]


def test_untracked_objects_block_publish_until_tracked():
    blockers = publish_blockers(_facts(object_states=(TrackState.TRACKED, TrackState.NEW, TrackState.STALE)))
    assert blockers == [Blocker("objects_not_tracked", "2 objects need tracking.", "track")]


def test_a_single_untracked_object_uses_the_singular_message():
    blockers = publish_blockers(_facts(object_states=(TrackState.TRACKED, TrackState.NEW)))
    assert blockers == [Blocker("objects_not_tracked", "1 object needs tracking.", "track")]


def test_an_active_run_blocks_publish():
    blockers = publish_blockers(_facts(run_active=True))
    assert blockers == [Blocker("run_active", "A tracking run is still going. Wait for it to finish.", "track")]


def test_an_object_still_in_tracking_blocks_publish_even_without_a_run_flag():
    blockers = publish_blockers(_facts(object_states=(TrackState.TRACKED, TrackState.TRACKING)))
    assert blockers == [Blocker("run_active", "A tracking run is still going. Wait for it to finish.", "track")]


def test_undecided_flagged_frames_block_publish():
    blockers = publish_blockers(_facts(flagged_pending=3))
    assert blockers == [Blocker("flagged_pending", "3 flagged frames need a decision.", "review")]


def test_a_single_undecided_flagged_frame_uses_the_singular_message():
    blockers = publish_blockers(_facts(flagged_pending=1))
    assert blockers == [Blocker("flagged_pending", "1 flagged frame needs a decision.", "review")]


def test_a_draft_with_no_frames_left_blocks_publish():
    blockers = publish_blockers(_facts(frames_remaining=0))
    assert blockers == [Blocker("no_frames", "Every frame is excluded, so there is nothing to publish.", "review")]


def test_an_unknown_frame_count_is_not_a_blocker():
    assert publish_blockers(_facts(frames_remaining=None)) == []


def test_every_blocker_is_reported_in_fix_order():
    blockers = publish_blockers(
        _facts(
            object_states=(TrackState.TRACKED, TrackState.NEW, TrackState.TRACKING),
            run_active=True,
            flagged_pending=2,
            frames_remaining=0,
        )
    )
    assert [b.code for b in blockers] == ["objects_not_tracked", "run_active", "flagged_pending", "no_frames"]
