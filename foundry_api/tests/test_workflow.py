"""Workflow steps are derived from the job's real state (design contract section 3)."""

import pytest

from foundry_api.workflow import WorkflowFacts, derive_workflow


def facts(**over):
    base = dict(
        has_video=True, object_states=("tracked", "tracked"), job_status="COMPLETED", is_draft=False,
        quality_checked=True, flagged_pending=0, version_count=0, draft_changed_since_version=False,
        training_statuses=(),
    )
    base.update(over)
    return WorkflowFacts(**base)


def steps(**over):
    return derive_workflow(facts(**over))["steps"]


def test_a_new_draft_has_only_annotate_open():
    out = derive_workflow(facts(has_video=False, object_states=(), job_status="QUEUED", is_draft=True, quality_checked=False))
    five = {k: out["steps"][k] for k in ("annotate", "track", "review", "publish", "dataset")}
    assert five == {"annotate": "available", "track": "locked", "review": "locked", "publish": "locked", "dataset": "locked"}
    assert out["completedSteps"] == [] and out["unlockedUpTo"] == "annotate" and out["next"] == "annotate"


def test_objects_and_a_video_complete_annotate_and_open_tracking():
    out = derive_workflow(facts(object_states=("new",), job_status="QUEUED", is_draft=True, quality_checked=False))
    assert out["steps"]["annotate"] == "done" and out["steps"]["track"] == "available"
    assert out["steps"]["review"] == "locked" and out["unlockedUpTo"] == "track" and out["next"] == "track"
    # A video without objects (or the reverse) is not enough.
    assert steps(object_states=(), job_status="QUEUED", is_draft=True)["track"] == "locked"
    assert steps(has_video=False, object_states=("new",), job_status="QUEUED", is_draft=True)["track"] == "locked"


@pytest.mark.parametrize("status", ["QUEUED", "INITIALIZING", "TRACKING", "QUALITY_CHECK"])
def test_a_running_job_shows_running_and_holds_back_publishing(status):
    s = steps(object_states=("tracking", "tracked"), job_status=status, quality_checked=False)
    assert s["track"] == "running" and s["publish"] == "attention"


def test_an_object_in_a_run_shows_the_track_step_running_even_if_the_job_row_is_stale():
    assert steps(object_states=("tracking",), job_status="COMPLETED")["track"] == "running"


def test_a_failed_run_with_objects_left_to_track_can_be_retried():
    out = derive_workflow(facts(object_states=("new", "tracked"), job_status="FAILED", quality_checked=False))
    assert out["steps"]["track"] == "failed" and out["next"] == "track"


def test_a_failed_job_row_does_not_fail_the_step_when_nothing_is_left_to_track():
    assert steps(job_status="FAILED")["track"] == "done"


def test_one_new_object_after_tracking_reopens_track_without_closing_review():
    s = steps(object_states=("tracked", "tracked", "new"))
    assert s["track"] == "available" and s["review"] in ("available", "done")
    assert derive_workflow(facts(object_states=("tracked", "new")))["objectsToTrack"] == 1


def test_review_needs_a_tracked_object():
    assert steps(object_states=("new", "new"), job_status="QUEUED", is_draft=True)["review"] == "locked"
    assert steps(object_states=("new", "stale"))["review"] != "locked"  # a stale object still has results to review


def test_flagged_frames_need_attention_and_hold_back_publishing():
    out = derive_workflow(facts(flagged_pending=3))
    assert out["steps"]["review"] == "attention" and out["steps"]["publish"] == "attention"
    assert [b["code"] for b in out["publishBlockers"]] == ["flagged_pending"]
    assert out["publishBlockers"][0]["step"] == "review"
    resolved = derive_workflow(facts(flagged_pending=0))
    assert resolved["steps"]["review"] == "done" and resolved["steps"]["publish"] == "available"
    assert resolved["publishBlockers"] == []


def test_a_clean_job_whose_check_has_not_run_can_still_be_reviewed():
    s = steps(quality_checked=False)
    assert s["review"] == "available" and s["publish"] == "available"


def test_untracked_or_stale_objects_block_publishing_and_say_how_many():
    out = derive_workflow(facts(object_states=("tracked", "new", "stale")))
    assert [b["code"] for b in out["publishBlockers"]] == ["objects_not_tracked"]
    assert out["publishBlockers"][0]["message"] == "2 objects need tracking."
    assert out["publishBlockers"][0]["step"] == "track"
    assert out["trackingOutOfDate"] is True and out["steps"]["publish"] == "attention"


def test_publishing_is_done_only_while_the_draft_matches_the_newest_version():
    assert steps(version_count=1)["publish"] == "done"
    assert steps(version_count=1, draft_changed_since_version=True)["publish"] == "available"
    out = derive_workflow(facts(version_count=2, draft_changed_since_version=True))
    assert out["versions"] == 2 and out["draftChangedSinceVersion"] is True


def test_the_dataset_step_opens_with_the_first_version_and_shows_running_work():
    assert steps()["dataset"] == "locked"
    assert steps(version_count=1)["dataset"] == "available"
    assert steps(version_count=1, training_statuses=("PREPARING",))["dataset"] == "running"
    assert steps(version_count=1, training_statuses=("FAILED", "COMPLETED"))["dataset"] == "available"


def test_a_fully_finished_job_has_everything_done_or_open():
    out = derive_workflow(facts(version_count=1))
    assert out["completedSteps"] == ["annotate", "track", "review", "publish"]
    assert out["unlockedUpTo"] == "dataset" and out["next"] == "dataset"


def test_a_stale_object_marks_tracking_out_of_date_but_locks_nothing():
    out = derive_workflow(facts(object_states=("tracked", "stale")))
    assert out["trackingOutOfDate"] is True and out["steps"]["review"] != "locked"
    assert derive_workflow(facts())["trackingOutOfDate"] is False


def test_the_pre_redesign_step_names_stay_available_until_the_web_app_stops_reading_them():
    out = derive_workflow(facts())
    assert out["steps"]["fix"] == out["steps"]["review"]
    assert out["steps"]["train"] == "available"
    assert derive_workflow(facts(object_states=("new",)))["steps"]["train"] == "locked"
