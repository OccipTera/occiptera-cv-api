"""Q27: one weighted overall percent per run, derived from the run record.

The run record (state, stage, progress) is the single source of truth. These
tests pin the stage bands and the monotonic / terminal behaviour so every
surface (card, tracking-runs, /me/activity, live events) shows the same bar.
"""

from __future__ import annotations

from cvf_core.domain.state_machine import RunState
from occiplab_api.progress import overall_percent


def test_a_queued_run_is_zero():
    assert overall_percent(RunState.QUEUED, "", 0.0) == 0.0
    assert overall_percent(RunState.DRAFT, "", 0.0) == 0.0
    assert overall_percent(RunState.RETRYING, "", 50.0) == 0.0


def test_preparing_occupies_the_0_to_5_band():
    # Stage-local 0..100 maps into 0..5.
    assert overall_percent(RunState.STARTING, "downloading", 0.0) == 0.0
    assert overall_percent(RunState.RUNNING, "staging", 50.0) == 2.5
    assert overall_percent(RunState.RUNNING, "extracting", 100.0) == 5.0


def test_tracking_occupies_the_5_to_90_band():
    # The long phase: stage-local 0..100 maps into 5..90.
    assert overall_percent(RunState.RUNNING, "tracking", 0.0) == 5.0
    assert overall_percent(RunState.RUNNING, "tracking", 50.0) == 47.5
    assert overall_percent(RunState.RUNNING, "tracking", 100.0) == 90.0


def test_saving_occupies_the_90_to_95_band():
    assert overall_percent(RunState.FINALIZING, "publishing", 0.0) == 90.0
    assert overall_percent(RunState.FINALIZING, "publishing", 100.0) == 95.0


def test_quality_occupies_the_95_to_100_band():
    assert overall_percent(RunState.RUNNING, "quality", 0.0) == 95.0
    assert overall_percent(RunState.RUNNING, "quality", 100.0) == 100.0


def test_an_unknown_stage_falls_back_to_the_state():
    # No stage name while running: treat as the tracking band.
    assert overall_percent(RunState.RUNNING, "", 50.0) == 47.5
    # No stage name while starting: the preparing band.
    assert overall_percent(RunState.STARTING, "", 100.0) == 5.0
    # No stage name while finalizing: the saving band.
    assert overall_percent(RunState.FINALIZING, "", 0.0) == 90.0


def test_the_bar_is_monotonic_as_a_run_advances():
    # A realistic tracking run: downloading -> tracking -> publishing.
    values = [
        overall_percent(RunState.QUEUED, "", 0.0),
        overall_percent(RunState.STARTING, "downloading", 100.0),
        overall_percent(RunState.RUNNING, "tracking", 10.0),
        overall_percent(RunState.RUNNING, "tracking", 90.0),
        overall_percent(RunState.FINALIZING, "publishing", 50.0),
        overall_percent(RunState.COMPLETED, "publishing", 100.0),
    ]
    assert values == sorted(values)
    assert values[0] == 0.0
    assert values[-1] == 100.0


def test_a_completed_run_is_one_hundred():
    assert overall_percent(RunState.COMPLETED, "publishing", 0.0) == 100.0
    assert overall_percent(RunState.COMPLETED, "quality", 100.0) == 100.0


def test_a_failed_run_freezes_at_its_band_start():
    # It stopped mid-tracking, so the bar holds the tracking band's start.
    assert overall_percent(RunState.FAILED, "tracking", 40.0) == 5.0
    # It stopped while saving, so the bar holds the saving band's start.
    assert overall_percent(RunState.FAILED, "publishing", 20.0) == 90.0


def test_a_cancelled_run_freezes_at_its_band_start():
    assert overall_percent(RunState.CANCELLED, "tracking", 60.0) == 5.0
    assert overall_percent(RunState.CANCELLED, "downloading", 10.0) == 0.0


def test_the_result_is_clamped_to_0_to_100():
    assert overall_percent(RunState.RUNNING, "tracking", 500.0) == 90.0
    assert overall_percent(RunState.RUNNING, "tracking", -100.0) == 5.0


def test_training_stages_use_the_tracking_band():
    # Training is the long phase for a training run.
    assert overall_percent(RunState.RUNNING, "training", 50.0) == 47.5
    # Preparing a training run is the short front-end band.
    assert overall_percent(RunState.RUNNING, "preparing", 100.0) == 5.0


# --- ETA -------------------------------------------------------------------

def test_eta_is_shown_for_a_running_run_with_a_rate():
    from occiplab_api.progress import eta_seconds

    # 60 s in, 50% overall, worker says 120 s left -> show it.
    assert eta_seconds(RunState.RUNNING, 50.0, 120.0, 60.0) == 120.0


def test_eta_is_hidden_before_the_first_five_seconds():
    from occiplab_api.progress import eta_seconds

    assert eta_seconds(RunState.RUNNING, 50.0, 120.0, 4.9) is None
    assert eta_seconds(RunState.RUNNING, 50.0, 120.0, 5.0) == 120.0


def test_eta_is_hidden_when_the_run_is_not_running():
    from occiplab_api.progress import eta_seconds

    assert eta_seconds(RunState.STARTING, 50.0, 120.0, 60.0) is None
    assert eta_seconds(RunState.FINALIZING, 50.0, 120.0, 60.0) is None
    assert eta_seconds(RunState.COMPLETED, 100.0, 0.0, 60.0) is None
    assert eta_seconds(RunState.CANCELLED, 50.0, 120.0, 60.0) is None


def test_eta_is_hidden_when_the_worker_has_no_rate_yet():
    from occiplab_api.progress import eta_seconds

    assert eta_seconds(RunState.RUNNING, 50.0, None, 60.0) is None


def test_eta_is_hidden_when_the_run_is_too_far_along_to_trust_it():
    from occiplab_api.progress import eta_seconds

    # A "2 s left" at 20% overall is a rate spike, not a prediction.
    assert eta_seconds(RunState.RUNNING, 20.0, 2.0, 60.0) is None
    # At 50% the same worker estimate is fine.
    assert eta_seconds(RunState.RUNNING, 50.0, 2.0, 60.0) == 2.0


def test_eta_is_never_negative():
    from occiplab_api.progress import eta_seconds

    assert eta_seconds(RunState.RUNNING, 50.0, -30.0, 60.0) == 0.0
