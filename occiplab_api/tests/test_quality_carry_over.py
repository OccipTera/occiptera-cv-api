"""The reviewer's decisions survive a new quality check of the changed objects.

``carry_over_decisions`` keeps a decided frame decided when the new check flags
it for the same reasons, and resets it to pending when the reasons changed.
Frames the new check no longer flags are gone, and frames nobody decided stay
pending. The inputs are never mutated.
"""

from __future__ import annotations

import copy

from occiplab_api.services.quality_service import carry_over_decisions


def test_a_decided_frame_flagged_for_the_same_reasons_keeps_its_status():
    previous = [
        {"frameId": 3, "status": "accepted", "errors": ["drift", "occlusion"]},
        {"frameId": 7, "status": "ignored", "errors": ["occlusion"]},
        {"frameId": 9, "status": "not_visible", "errors": ["drift"]},
    ]
    fresh = [
        {"frameId": 3, "status": "pending", "errors": ["drift", "occlusion"]},
        {"frameId": 7, "status": "pending", "errors": ["occlusion"]},
        {"frameId": 9, "status": "pending", "errors": ["drift"]},
    ]
    carried = {issue["frameId"]: issue for issue in carry_over_decisions(previous, fresh)}
    assert carried[3]["status"] == "accepted"
    assert carried[7]["status"] == "ignored"
    assert carried[9]["status"] == "not_visible"


def test_a_decided_frame_flagged_for_the_same_reasons_in_another_order_keeps_its_status():
    previous = [{"frameId": 3, "status": "accepted", "errors": ["drift", "occlusion"]}]
    fresh = [{"frameId": 3, "status": "pending", "errors": ["occlusion", "drift"]}]
    carried = carry_over_decisions(previous, fresh)
    assert carried[0]["status"] == "accepted"


def test_a_decided_frame_flagged_for_different_reasons_comes_back_pending():
    previous = [{"frameId": 3, "status": "accepted", "errors": ["drift"]}]
    fresh = [
        {"frameId": 3, "status": "pending", "errors": ["drift", "occlusion"]},
        {"frameId": 4, "status": "pending", "errors": ["occlusion"]},
    ]
    carried = {issue["frameId"]: issue for issue in carry_over_decisions(previous, fresh)}
    assert carried[3]["status"] == "pending"
    # A frame the reviewer never decided is pending too.
    assert carried[4]["status"] == "pending"


def test_a_pending_frame_stays_pending():
    previous = [{"frameId": 3, "status": "pending", "errors": ["drift"]}]
    fresh = [{"frameId": 3, "status": "pending", "errors": ["drift"]}]
    carried = carry_over_decisions(previous, fresh)
    assert carried[0]["status"] == "pending"


def test_a_frame_no_longer_flagged_is_gone():
    previous = [{"frameId": 3, "status": "accepted", "errors": ["drift"]}]
    fresh = [{"frameId": 5, "status": "pending", "errors": ["occlusion"]}]
    carried = carry_over_decisions(previous, fresh)
    assert [issue["frameId"] for issue in carried] == [5]
    assert carried[0]["status"] == "pending"


def test_carry_over_does_not_mutate_its_inputs():
    previous = [{"frameId": 3, "status": "accepted", "errors": ["drift"]}]
    fresh = [{"frameId": 3, "status": "pending", "errors": ["drift"]}]
    previous_before = copy.deepcopy(previous)
    fresh_before = copy.deepcopy(fresh)
    carry_over_decisions(previous, fresh)
    assert previous == previous_before
    assert fresh == fresh_before


def test_a_frame_with_no_errors_matches_a_previous_frame_with_no_errors():
    previous = [{"frameId": 3, "status": "accepted", "errors": []}]
    fresh = [{"frameId": 3, "status": "pending", "errors": []}]
    carried = carry_over_decisions(previous, fresh)
    assert carried[0]["status"] == "accepted"
