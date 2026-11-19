"""``/api/v1/jobs/{jobId}/runs`` — every background run of one job, one view (Q30).

The run record is the truth: tracking, training, quality checks and re-anchors
are all rows in the same ``JobRuns`` table, and this endpoint is the single
list of them for a job (``/me/activity`` is the same serializer across all of
the user's jobs). The per-kind endpoints (``.../tracking-runs``,
``/training-runs``, ``.../quality-checks``, ``.../reanchors``) stay as they
are; this is the view that survives any navigation, reload or restart.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from foundry_api.activity import KIND_NAMES, run_view
from foundry_api.api.schemas import CamelModel
from foundry_api.auth.access import require_job_access
from foundry_api.dependencies import get_current_user
from foundry_api.dispatch.messages import JobKind
from foundry_api.dispatch.runs import RunRecord, utcnow
from foundry_api.dispatch.service import RunService
from foundry_api.dispatch.state_machine import TERMINAL
from foundry_api.models import User
from foundry_api.progress import eta_seconds

router = APIRouter(prefix="/api/v1/jobs/{job_id}/runs", tags=["Job runs"],
                   dependencies=[Depends(require_job_access)])


class JobRun(CamelModel):
    """One background run of the job, in the shape ``activity.run_view`` sends."""

    run_id: str
    job_id: str
    kind: str
    state: str
    percent: float
    stage: str | None = None
    current_frame: int | None = None
    total_frames: int | None = None
    eta_seconds: float | None = None
    queue_position: int | None = None
    queued_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    ended: bool
    cancellable: bool


class JobRunList(CamelModel):
    items: list[JobRun]


def get_runs(request: Request) -> RunService:
    service = request.app.state.container.services.get("runs")
    if service is None:
        raise HTTPException(status_code=503, detail="Job dispatch is not configured.")
    return service


def _kind_filter(kind: str | None) -> JobKind | None:
    """Resolve the ``?kind=`` filter to a JobKind (422 for an unknown name)."""
    if kind is None:
        return None
    for job_kind, name in KIND_NAMES.items():
        if name == kind:
            return job_kind
    raise HTTPException(
        status_code=422,
        detail=f"kind must be one of: {', '.join(sorted(KIND_NAMES.values()))}.",
    )


@router.get("", response_model=JobRunList, operation_id="jobRuns_list",
            summary="List every background run of the job, newest first")
async def list_runs(
    job_id: str,
    request: Request,
    kind: Annotated[str | None, Query(description="Only this kind of work: tracking, training, quality or reanchor.")] = None,
    active: Annotated[bool, Query(description="Only runs that are not finished yet.")] = False,
    user: User = Depends(get_current_user),
    runs: RunService = Depends(get_runs),
) -> JobRunList:
    """Every user-visible run of the job — tracking, training, quality checks,
    re-anchors — newest first. ``?kind=tracking`` narrows to one kind and
    ``?active=true`` to the runs that are still running. The percent and the
    ETA are the same numbers the job card and the Track page show."""
    wanted = _kind_filter(kind)
    found = [
        run for run in await runs.list_for_job(job_id)
        if run.kind in KIND_NAMES
        and (wanted is None or run.kind is wanted)
        and (not active or run.state not in TERMINAL)
    ]
    found.sort(key=lambda r: r.attempt_id, reverse=True)
    # One read of the live progress snapshots for the whole list: the ETA is
    # the worker's own recent-rate estimate and only exists while the run is
    # live (after a restart it is hidden, the state and percent stay exact).
    snapshots = {}
    events = request.app.state.container.events
    if events is not None and found:
        snapshots = await events.progress_snapshots([job_id])
    snap = snapshots.get(job_id, {})
    return JobRunList(items=[await _view(runs, run, snap) for run in found])


async def _view(runs: RunService, run: RunRecord, snapshot: dict[str, str]) -> JobRun:
    view = run_view(run, await runs.queue_position(run))
    assert view is not None  # the route only lists kinds in KIND_NAMES
    percent = view["percent"]
    worker_eta = _parse_eta(snapshot.get("etaSeconds"))
    elapsed = (utcnow() - run.started_at).total_seconds() if run.started_at else 0.0
    view["etaSeconds"] = eta_seconds(run.state, percent, worker_eta, elapsed)
    return JobRun(run_id=run.attempt_id, **view)


def _parse_eta(raw: str | None) -> float | None:
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None
