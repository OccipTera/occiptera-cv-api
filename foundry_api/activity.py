"""What is running in the background for a job, shown on its card and in the top bar.

One entry per active run. ``kind`` is a short name for the work ("tracking", "training", "quality", "reanchor"), so a
new kind of background work appears everywhere by adding one line to ``KIND_NAMES`` (and a label in the web app);
kinds that are not user-visible work (a video check, dataset preparation) are left out on purpose.
"""

from __future__ import annotations

from typing import Any

from foundry_api.dispatch.messages import JobKind
from foundry_api.dispatch.runs import RunRecord
from foundry_api.progress import overall_percent

KIND_NAMES: dict[JobKind, str] = {
    JobKind.TRACKING_RUN: "tracking",
    JobKind.REANCHOR_RUN: "reanchor",
    JobKind.TRAINING_RUN: "training",
    JobKind.QUALITY_RUN: "quality",
}


def activity_entry(run: RunRecord) -> dict[str, Any] | None:
    kind = KIND_NAMES.get(run.kind)
    if kind is None:
        return None
    return {
        "jobId": run.job_id,
        "kind": kind,
        "state": run.state.value,
        # The one overall percent for the run (Q27), so the top bar and the
        # cards agree with the Track page.
        "percent": overall_percent(run.state, run.stage, run.progress),
        "stage": run.stage or None,
    }


def activity_for(runs: list[RunRecord]) -> list[dict[str, Any]]:
    return [entry for entry in (activity_entry(run) for run in runs) if entry is not None]
