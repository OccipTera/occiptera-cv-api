"""Workflow steps are derived from the job's real state (plan 05 §4)."""

import pytest

from foundry_api.workflow import WorkflowFacts, derive_workflow


def facts(**over):
    base = dict(
        has_video=True, object_count=2, job_status="COMPLETED", is_draft=False,
        annotations_changed_since_tracking=False, quality_checked=True, flagged_pending=0,
        review_completed=False, training_statuses=(),
    )
    base.update(over)
    return WorkflowFacts(**base)


def steps(**over):
    return derive_workflow(facts(**over))["steps"]


def test_a_new_draft_has_only_annotate_open():
    out = derive_workflow(facts(has_video=False, object_count=0, job_status="QUEUED", is_draft=True,
                                quality_checked=False))
    assert out["steps"] == {"annotate": "available", "track": "locked", "fix": "locked", "review": "locked", "train": "locked"}
    assert out["completedSteps"] == [] and out["unlockedUpTo"] == "annotate" and out["next"] == "annotate"


def test_objects_and_a_video_complete_annotate_and_open_tracking():
    out = derive_workflow(facts(job_status="QUEUED", is_draft=True, quality_checked=False))
    assert out["steps"]["annotate"] == "done" and out["steps"]["track"] == "available"
    assert out["steps"]["fix"] == "locked" and out["unlockedUpTo"] == "track" and out["next"] == "track"
    # A video without objects (or the reverse) is not enough.
    assert steps(object_count=0, job_status="QUEUED", is_draft=True)["track"] == "locked"
    assert steps(has_video=False, job_status="QUEUED", is_draft=True)["track"] == "locked"


@pytest.mark.parametrize("status", ["QUEUED", "INITIALIZING", "TRACKING", "QUALITY_CHECK"])
def test_a_running_job_shows_running_and_locks_what_follows(status):
    s = steps(job_status=status, quality_checked=False)
    assert s["track"] == "running" and s["fix"] == "locked" and s["review"] == "locked"


def test_a_failed_run_can_be_retried():
    out = derive_workflow(facts(job_status="FAILED", quality_checked=False))
    assert out["steps"]["track"] == "failed" and out["steps"]["fix"] == "locked" and out["next"] == "track"


def test_flagged_frames_need_attention_and_hold_back_review():
    s = steps(flagged_pending=3)
    assert s["track"] == "done" and s["fix"] == "attention" and s["review"] == "locked"
    resolved = steps(flagged_pending=0)
    assert resolved["fix"] == "done" and resolved["review"] == "available"


def test_a_clean_job_whose_check_has_not_run_can_still_be_reviewed():
    s = steps(quality_checked=False)
    assert s["fix"] == "available" and s["review"] == "available"


def test_review_then_training_unlock_in_order():
    s = steps(review_completed=True)
    assert s["review"] == "done" and s["train"] == "available"
    assert steps(review_completed=True, training_statuses=("PREPARING",))["train"] == "running"
    assert steps(review_completed=True, training_statuses=("FAILED", "COMPLETED"))["train"] == "done"
    assert steps(review_completed=True, training_statuses=("FAILED",))["train"] == "available"
    # Training results alone do not unlock anything if the review is not done.
    assert steps(review_completed=False, training_statuses=("COMPLETED",))["train"] == "locked"


def test_a_fully_finished_job_has_everything_done():
    out = derive_workflow(facts(review_completed=True, training_statuses=("COMPLETED",)))
    assert out["completedSteps"] == ["annotate", "track", "fix", "review", "train"]
    assert out["unlockedUpTo"] == "train" and out["next"] is None


def test_editing_annotations_after_tracking_is_flagged_but_does_not_lock_anything():
    out = derive_workflow(facts(annotations_changed_since_tracking=True, review_completed=True))
    assert out["trackingOutOfDate"] is True and out["steps"]["review"] == "done"
    assert derive_workflow(facts())["trackingOutOfDate"] is False
