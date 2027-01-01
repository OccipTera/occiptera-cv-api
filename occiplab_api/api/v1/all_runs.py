"""``GET /api/v1/runs`` - every background run of the caller, across jobs, in one list.

Home, the Runs page, the dataset page and Linked Resources read it. One run is ``activity.run_view`` plus the names and ids its
screen needs. The rules that keep it from leaking another user's data:

- The owner of a run is its row's ``userId``; the query asks the table for that user only and reads only the columns it needs.
- A run is listed when its job still exists and is the caller's, or when its dataset version still exists in one of the caller's
  datasets. A run of a job deleted with everything is hidden (its row is not touched).
- Names come only from the caller's own jobs, datasets, versions and machines, never from a worker's ``run.result``. Ids of
  versions come only from documents the API wrote (the training row, the evaluation, export and prediction records), and are
  looked up under the run's own job, so an injected id resolves nothing.
- A ``datasetId`` of somebody else answers like one that does not exist: an empty list.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import Field

from cvf_core.auth.ownership import user_owns_job
from cvf_core.domain.models import User
from cvf_core.domain.state_machine import TERMINAL, RunState
from cvf_core.queue.messages import JobKind
from occiplab_api import exports, model_evaluations, model_predictions
from occiplab_api.activity import KIND_NAMES, run_view
from occiplab_api.api.schemas import CamelModel, Placement, placement_view
from occiplab_api.auth.ownership import ensure_run_numbers
from occiplab_api.dependencies import get_current_user
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.dispatch.service import RunService
from occiplab_api.services.training_service import effective_name, run_number

router = APIRouter(prefix="/api/v1/runs", tags=["Runs"])

STATUSES = ("active", "completed", "failed", "cancelled")
DEFAULT_LIMIT = 30
MAX_LIMIT = 100
MAX_RECORD_BYTES = 16 * 1024
SCORE_NAMES = ("map5095", "map50")

TITLES = {
    "tracking": "Tracking", "reanchor": "Re-tracking", "training": "Training", "quality": "Quality check",
    "export": "Dataset export", "model-export": "Model export", "evaluation": "Evaluation", "prediction": "Try a model",
}


class RunItem(CamelModel):
    """One run: what ``GET /jobs/{id}/runs`` sends, plus where it belongs. Everything after ``cancellable`` may be missing."""

    run_id: str
    job_id: str
    kind: str
    state: str
    percent: float = 0.0
    stage: str | None = None
    current_frame: int | None = None
    total_frames: int | None = None
    queue_position: int | None = None
    queued_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    ended: bool = False
    cancellable: bool = False
    title: str
    job_name: str | None = None
    dataset_id: str | None = None
    dataset_name: str | None = None
    version_id: str | None = None
    version_name: str | None = None
    task: str | None = None
    score: float | None = None
    score_name: str | None = None
    placement: Placement | None = None
    training_run_id: str | None = None
    model_name: str | None = Field(default=None, description="The name of the model this run trained, evaluated or tried (training, evaluation and prediction runs)")
    model_run_number: int | None = Field(default=None, description="The owner's number of that model's training run")
    evaluation_id: str | None = None
    export_id: str | None = None
    prediction_id: str | None = None


class RunItemList(CamelModel):
    items: list[RunItem]
    next_cursor: str | None = None


def get_runs(request: Request) -> RunService:
    service = request.app.state.container.services.get("runs")
    if service is None:
        raise HTTPException(status_code=503, detail="Job dispatch is not configured.")
    return service


# -- order and cursor ----------------------------------------------------------------------------------------------------


def _when(run: RunRecord) -> float:
    for value in (run.queued_at, run.started_at, run.finished_at):
        if value is not None:
            try:
                return value.timestamp()
            except (OverflowError, OSError, ValueError):
                continue
    return 0.0


def _is_active(run: RunRecord) -> bool:
    return run.state not in TERMINAL and run.state is not RunState.DRAFT


def _order(run: RunRecord) -> tuple[int, float, str, str]:
    """Active first, then newest: a tuple that sorts ascending in the order the list is shown."""
    return (0 if _is_active(run) else 1, -_when(run), run.job_id, run.attempt_id)


def _encode_cursor(key: tuple[int, float, str, str]) -> str:
    return base64.urlsafe_b64encode(json.dumps(list(key)).encode()).decode().rstrip("=")


def _decode_cursor(cursor: str) -> tuple[int, float, str, str]:
    try:
        raw = json.loads(base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)))
        group, when, job_id, attempt_id = raw
        if group not in (0, 1) or isinstance(when, bool) or not isinstance(when, (int, float)) or not math.isfinite(when):
            raise ValueError
        if not isinstance(job_id, str) or not isinstance(attempt_id, str):
            raise ValueError
        return int(group), float(when), job_id, attempt_id
    except (ValueError, TypeError, json.JSONDecodeError):
        raise HTTPException(status_code=422, detail="cursor is not one this list gave.") from None


# -- the lookups of one request --------------------------------------------------------------------------------------------


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


class _Lookups:
    """The caller's own jobs, datasets, versions and machines, each read once per request."""

    def __init__(self, request: Request, user: User) -> None:
        self.container = request.app.state.container
        self.user = user
        self.jobs: dict[str, Any] = {}
        self.versions: dict[tuple[str, str], dict[str, Any] | None] = {}
        self.training: dict[str, dict[str, Any] | None] = {}
        self.records: dict[tuple[str, str, str], dict[str, Any] | None] = {}
        self.datasets: dict[str, dict[str, Any]] = {}
        self.dataset_of_job: dict[str, str | None] = {}
        self._machines: list[Any] | None = None

    async def load_datasets(self) -> None:
        service = self.container.services.get("datasets")
        found = await service.list_for_user(self.user) if service is not None else []
        self.datasets = {d["datasetId"]: d for d in found}
        owners: dict[str, list[str]] = {}
        for dataset_id, dataset in self.datasets.items():
            for job_id in dataset["sourceJobIds"]:
                owners.setdefault(job_id, []).append(dataset_id)
        # A job names a dataset only when exactly one of the caller's datasets lists it.
        self.dataset_of_job = {job_id: ids[0] if len(ids) == 1 else None for job_id, ids in owners.items()}

    async def job(self, job_id: str) -> Any:
        """The caller's job, or ``None`` when it is gone or somebody else's."""
        if job_id not in self.jobs:
            jobs = self.container.services["job"]
            job = await jobs.get_job(job_id)
            disabled = self.container.settings.auth.mode == "disabled"
            if job is not None and not user_owns_job(self.user, job, disabled):
                job = None
            if job is not None:
                await jobs.ensure_names([job])
            self.jobs[job_id] = job
        return self.jobs[job_id]

    async def version(self, job_id: str, version_id: str | None) -> dict[str, Any] | None:
        """The version under the run's own job, only when it belongs to one of the caller's datasets."""
        if not version_id:
            return None
        key = (job_id, version_id)
        if key not in self.versions:
            row = await self.container.services["versions"].get(job_id, version_id)
            self.versions[key] = row if row and row.get("datasetId") in self.datasets else None
        return self.versions[key]

    async def training_row(self, run_id: str) -> dict[str, Any] | None:
        if run_id not in self.training:
            self.training[run_id] = await self.container.services["training"].run_row(run_id)
        return self.training[run_id]

    async def record(self, kind: str, job_id: str, run_id: str) -> dict[str, Any] | None:
        """The record the API wrote for an export, an evaluation or a prediction (one bounded read)."""
        key = (kind, job_id, run_id)
        if key not in self.records:
            self.records[key] = await asyncio.to_thread(self._read_record, kind, job_id, run_id)
        return self.records[key]

    def _read_record(self, kind: str, job_id: str, run_id: str) -> dict[str, Any] | None:
        blob, bucket = self.container.blob_client, self.container.settings.blob.training_container
        if blob is None:
            return None
        try:
            if kind == "evaluation":
                return model_evaluations.read_record(blob, bucket, job_id, run_id)
            if kind == "prediction":
                return model_predictions.read_record(blob, bucket, job_id, run_id)
            raw = blob.download_range(bucket, exports.export_record_key(job_id, run_id), 0, MAX_RECORD_BYTES + 1)
            if len(raw) > MAX_RECORD_BYTES:
                return None
            record = json.loads(raw)
            ok = isinstance(record, dict) and record.get("exportId") == run_id and record.get("jobId") == job_id
            return record if ok else None
        except (FileNotFoundError, ValueError, RecursionError, OSError):
            return None

    async def machines(self) -> list[Any]:
        if self._machines is None:
            compute = self.container.services.get("compute")
            self._machines = await compute.list_machines(self.user.user_id) if compute is not None else []
        return self._machines


async def _model_refs(look: _Lookups, run: RunRecord, model_run_id: str) -> dict[str, Any]:
    """The name and number of the model a run used, only when that model is the caller's (same job, or a job the caller owns)."""
    row = await look.training_row(model_run_id)
    job_id = row.get("annotationJobId") if row else None
    if not row or not isinstance(job_id, str) or (job_id != run.job_id and await look.job(job_id) is None):
        return {}
    return {"model_name": effective_name(row), "model_run_number": run_number(row)}


async def _refs(look: _Lookups, run: RunRecord, kind: str) -> dict[str, Any]:
    """What the API's own documents say about a run: its version, its task and score, and the id its page needs."""
    refs: dict[str, Any] = {}
    if kind == "training":
        row = await look.training_row(run.attempt_id)
        if row and row.get("annotationJobId") == run.job_id:
            settings: dict[str, Any] = row["settings"] if isinstance(row.get("settings"), dict) else {}
            final: dict[str, Any] = row["finalMetrics"] if isinstance(row.get("finalMetrics"), dict) else {}
            refs.update(version_id=row.get("versionId") or None, training_run_id=run.attempt_id,
                        model_name=effective_name(row), model_run_number=run_number(row),
                        task=settings.get("task") if isinstance(settings.get("task"), str) else None)
            for name in SCORE_NAMES:
                value = _number(final.get(name))
                if value is not None:
                    refs.update(score=value, score_name=name)
                    break
    elif kind == "export":
        record = await look.record("export", run.job_id, run.attempt_id)
        refs.update(export_id=run.attempt_id, version_id=(record or {}).get("versionId") or None)
    elif kind == "model-export":
        refs.update(export_id=run.attempt_id)
    elif kind == "evaluation":
        record = await look.record("evaluation", run.job_id, run.attempt_id)
        refs.update(evaluation_id=run.attempt_id)
        if record:
            refs.update(version_id=record["versionId"], training_run_id=record["modelRunId"], task=record["model"]["task"] or None)
            refs.update(await _model_refs(look, run, record["modelRunId"]))
    elif kind == "prediction":
        record = await look.record("prediction", run.job_id, run.attempt_id)
        refs.update(prediction_id=run.attempt_id)
        if record:
            refs.update(training_run_id=record["modelRunId"], task=record.get("task"))
            row = await look.training_row(record["modelRunId"])
            if row and row.get("annotationJobId") == run.job_id:
                refs["version_id"] = row.get("versionId") or None
            refs.update(await _model_refs(look, run, record["modelRunId"]))
    return {k: v for k, v in refs.items() if v is not None}


async def _resolve(look: _Lookups, run: RunRecord) -> dict[str, Any] | None:
    """The run's names and ids, or ``None`` when it must not be listed (its job is gone and no version of the caller's remains)."""
    kind = KIND_NAMES.get(run.kind)
    if kind is None:
        return None
    job = await look.job(run.job_id)
    refs = await _refs(look, run, kind)
    version = await look.version(run.job_id, refs.get("version_id"))
    if job is None and version is None:
        return None
    out = dict(refs)
    out.pop("version_id", None)
    out["kind_name"] = kind
    out["job_name"] = look.container.services["job"].display_name(job) if job is not None else None
    dataset_id = None
    if version is not None:
        out.update(version_id=version["versionId"], version_name=version["name"] or f"v{version['number']}")
        dataset_id = version["datasetId"]
    elif job is not None:
        dataset_id = look.dataset_of_job.get(run.job_id)
    if dataset_id in look.datasets:
        out.update(dataset_id=dataset_id, dataset_name=look.datasets[dataset_id]["name"] or None)
    return out


async def _effective(runs: RunService, run: RunRecord) -> RunRecord:
    """A completed model export reads as failed unless its result is what an honest worker sends: that needs the result column."""
    if run.kind is JobKind.MODEL_EXPORT and run.state is RunState.COMPLETED:
        try:
            return await runs.get(run.job_id, run.attempt_id)
        except Exception:  # noqa: BLE001 - a row that cannot be read is listed as the lightweight row says
            return run
    return run


def _status_matches(status: str | None, state: str) -> bool:
    if status is None:
        return True
    if status == "active":
        return state not in {s.value for s in TERMINAL} and state != RunState.DRAFT.value
    return state == status.upper()


@router.get("", response_model=RunItemList, operation_id="runs_list",
            summary="Every background run of yours, active first, then newest")
async def list_all_runs(
    request: Request,
    kind: Annotated[list[str] | None, Query(description="Only these kinds of work (may repeat): " + ", ".join(sorted(KIND_NAMES.values())))] = None,
    status: Annotated[str | None, Query(description="active, completed, failed or cancelled")] = None,
    dataset_id: Annotated[str | None, Query(alias="datasetId", min_length=1, max_length=128)] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_LIMIT)] = DEFAULT_LIMIT,
    cursor: Annotated[str | None, Query(max_length=512)] = None,
    user: User = Depends(get_current_user),
    runs: RunService = Depends(get_runs),
) -> RunItemList:
    """One page of your runs across all jobs: ``run_view`` plus the job, dataset, version and ids each page needs.

    A name or id that cannot be resolved among your own jobs, datasets and machines is left out, never invented."""
    kinds: set[JobKind] = set()
    names = {name: job_kind for job_kind, name in KIND_NAMES.items()}
    for name in kind or []:
        if name not in names:
            raise HTTPException(status_code=422, detail=f"kind must be one of: {', '.join(sorted(names))}.")
        kinds.add(names[name])
    if status is not None and status not in STATUSES:
        raise HTTPException(status_code=422, detail=f"status must be one of: {', '.join(STATUSES)}.")
    after = _decode_cursor(cursor) if cursor else None

    await ensure_run_numbers(user, request)
    look = _Lookups(request, user)
    await look.load_datasets()
    if dataset_id is not None and dataset_id not in look.datasets:
        return RunItemList(items=[])  # somebody else's dataset answers like one that does not exist

    candidates = [
        r for r in await runs.list_for_user(user.user_id)
        if r.kind in KIND_NAMES and r.state is not RunState.DRAFT and (not kinds or r.kind in kinds)
    ]
    candidates.sort(key=_order)
    picked: list[tuple[RunRecord, dict[str, Any]]] = []
    more = False
    for run in candidates:
        if after is not None and _order(run) <= after:
            continue
        # A completed export may read as failed once its result is checked, so only the effective state decides for it.
        if run.kind is not JobKind.MODEL_EXPORT and not _status_matches(status, run.state.value):
            continue
        run = await _effective(runs, run)
        if not _status_matches(status, (run_view(run) or {}).get("state", run.state.value)):
            continue
        resolved = await _resolve(look, run)
        if resolved is None:
            continue
        if dataset_id is not None and resolved.get("dataset_id") != dataset_id:
            continue
        if len(picked) == limit:
            more = True
            break
        picked.append((run, resolved))

    items = []
    for run, resolved in picked:
        view = run_view(run, await runs.queue_position(run) if run.state is RunState.QUEUED else None)
        assert view is not None
        machines = await look.machines() if run.on_machine else []
        kind_name = resolved.pop("kind_name")
        job_name = resolved.get("job_name")
        version_name = resolved.get("version_name")
        title = TITLES[kind_name] + (f" - {version_name}" if version_name else f" - {job_name}" if job_name else "")
        items.append(RunItem(run_id=run.attempt_id, title=title, placement=placement_view(run, machines), **view, **resolved))
    next_cursor = _encode_cursor(_order(picked[-1][0])) if more and picked else None
    return RunItemList(items=items, next_cursor=next_cursor)
