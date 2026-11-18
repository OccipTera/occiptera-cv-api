"""One weighted overall percent per run (Q27).

The run record (``state``, ``stage``, ``progress``) is the single source of
truth for progress. Every surface that shows a bar — the job card, the
tracking-runs endpoint, ``/me/activity`` and the live events — derives its
percent from the run record through :func:`overall_percent`, so one run has
ONE monotonic 0-100 bar instead of mixing stage-local percentages.

Stage weights (overall percent bands)
-------------------------------------
The worker reports a *stage-local* ``progress`` (0-100 within its current
stage). :func:`overall_percent` maps that into a fixed global band so the bar
only ever moves forward as a run advances:

    queued / waiting   0        (no work has started)
    preparing          0-5      (downloading the video, staging, extracting)
    tracking           5-90     (the long phase: SAM 2 propagation / training)
    saving             90-95    (publishing the dataset)
    quality            95-100   (the automated quality check)

A run that has not started (DRAFT/QUEUED/RETRYING) is 0; a finished run is
100. A failed or cancelled run freezes at the start of the band it was in, so
"how far did it get" stays visible and the bar never jumps backwards.
"""

from __future__ import annotations

from foundry_api.dispatch.state_machine import RunState

# Overall bands, one per stage. Ordered so the bar is monotonic.
_PREPARING = (0.0, 5.0)
_TRACKING = (5.0, 90.0)
_SAVING = (90.0, 95.0)
_QUALITY = (95.0, 100.0)

# Which worker-reported stage names fall in which band.
_PREPARING_STAGES = frozenset({"downloading", "staging", "extracting", "preparing", "probing"})
_TRACKING_STAGES = frozenset({"tracking", "reanchoring", "training", "checking"})
_SAVING_STAGES = frozenset({"publishing"})
_QUALITY_STAGES = frozenset({"quality", "thumbnail", "previews"})


def _band(state: RunState, stage: str) -> tuple[float, float]:
    """The overall band a run occupies, from its state and stage name."""
    name = (stage or "").strip().lower()
    if name in _QUALITY_STAGES:
        return _QUALITY
    if name in _SAVING_STAGES:
        return _SAVING
    if name in _TRACKING_STAGES:
        return _TRACKING
    if name in _PREPARING_STAGES:
        return _PREPARING
    # No (or an unrecognised) stage name: fall back to the run's state.
    if state in (RunState.QUEUED, RunState.DRAFT, RunState.RETRYING):
        return (0.0, 0.0)
    if state is RunState.STARTING:
        return _PREPARING
    if state is RunState.FINALIZING:
        return _SAVING
    return _TRACKING


def overall_percent(state: RunState, stage: str, progress: float) -> float:
    """The one overall 0-100 percent for a run, derived from its record.

    ``state`` is the run's state-machine state, ``stage`` the worker-reported
    stage name and ``progress`` the worker's stage-local 0-100 value. The
    result is clamped to [0, 100] and rounded to one decimal.
    """
    if state is RunState.COMPLETED:
        return 100.0
    if state in (RunState.DRAFT, RunState.QUEUED, RunState.RETRYING):
        return 0.0
    if state in (RunState.FAILED, RunState.CANCELLED):
        # Frozen at the start of the band the run was in: it stopped there, so
        # the bar holds its position rather than jumping or resetting to 0.
        lo, _hi = _band(state, stage)
        return round(lo, 1)
    # Active states: scale the stage-local progress into the stage's band.
    lo, hi = _band(state, stage)
    if hi <= lo:  # the queued band has no width
        return 0.0
    local = min(max(0.0, float(progress or 0.0)), 100.0)
    return round(lo + (hi - lo) * (local / 100.0), 1)


# The ETA is only trustworthy once the worker has a smoothed rate: the first
# few seconds of a run have no rate yet, and an ETA before that is a guess.
ETA_MINIMUM_SECONDS = 5.0
# A run this far along should not claim it is about to finish: a "2 s left"
# at 20% is a rate spike, not a prediction. Below this overall percent the
# ETA is hidden rather than shown.
ETA_MINIMUM_OVERALL_PERCENT = 25.0


def eta_seconds(
    state: RunState,
    overall: float,
    worker_eta: float | None,
    elapsed_seconds: float,
) -> float | None:
    """The ETA to show for a run, or ``None`` to hide it.

    ``worker_eta`` is the run's own recent-rate estimate (seconds), ``overall``
    the overall percent from :func:`overall_percent` and ``elapsed_seconds``
    how long the run has been going. The result is never negative and is
    hidden while the run is not RUNNING, in its first few seconds, or when it
    is too early in the run for the rate to be trustworthy.
    """
    if state is not RunState.RUNNING:
        return None
    if worker_eta is None:
        return None
    if elapsed_seconds < ETA_MINIMUM_SECONDS:
        return None
    if overall < ETA_MINIMUM_OVERALL_PERCENT:
        return None
    return round(max(0.0, float(worker_eta)), 1)
