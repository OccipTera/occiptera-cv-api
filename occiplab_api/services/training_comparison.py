"""Comparing finished training runs of one dataset version (design: docs/design/265-compare-experiments).

The route stays thin: every check and the answer building live here. The checks run in order, each over ALL the
asked run ids before the next starts, and no result document is read until all of them pass:

1. the dataset is the caller's and the version is in it (the router dependency and the route's ``_version``);
2. 2 to 5 ids, each once, each a full match of ``[A-Za-z0-9_-]{1,64}``: else 422;
3. every run is the caller's and of a tier the account holds: else one 404 for missing, foreign and not entitled;
4. every run was trained on this version: else 409;
5. every run is COMPLETED: else 409;
6. all runs have the same task: else 409.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any

from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from cvf_core.domain.catalog import load_catalog
from cvf_core.domain.licences import effective_tier
from cvf_core.domain.models import User
from occiplab_api.audit import audit
from occiplab_api.auth.ownership import ensure_run_owner
from occiplab_api.services.entitlements import allows
from occiplab_api.services.training_service import (
    TRAINING_CONTRACT,
    _epoch_view,
    effective_name,
    run_family,
    run_number,
)

logger = logging.getLogger(__name__)

# A run id is an opaque token; the comparison only needs it to be a safe, bounded one.
_RUN_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
MIN_RUNS = 2
MAX_RUNS = 5
# One user's open of one selection is audited once per window, whatever the number of reads (the evaluation service's window).
OPENED_AUDIT_WINDOW = 300.0

NOT_FOUND = "Training run not found."
NOT_SAME_VERSION = "Runs can only be compared on the same dataset version."
NOT_FINISHED = "Only finished training runs can be compared."
NOT_SAME_TASK = "Runs can only be compared when they do the same task."
BAD_RUNS = "The comparison takes 2 to 5 distinct run ids."


class _View(BaseModel):
    """camelCase in JSON, snake_case in Python. Defined here, not imported from the api layer: a service must not
    import ``occiplab_api.api`` (test_import_boundaries), so the response models live with the service that builds them."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class ComparisonRun(_View):
    """One compared run; the epochs and the best epoch have the shapes of ``GET /training-runs/{id}?include=metrics``."""

    run_id: str
    name: str = Field(default="", description="The run's name (its owner's own, else the base model and the number)")
    run_number: int | None = Field(default=None, description="The owner's number of the run")
    model_id: str | None = None
    family: str
    settings: dict[str, Any] = Field(default_factory=dict)
    started_at: str | None = None
    finished_at: str | None = None
    best_epoch: int | None = None
    epochs: list[dict[str, Any]] = Field(default_factory=list)


class TrainingComparison(_View):
    dataset_id: str
    version_id: str
    task: str | None = None
    runs: list[ComparisonRun]


class TrainingComparisonService:
    def __init__(self, container: Any) -> None:
        self._c = container
        self._training = container.services["training"]
        # (user, dataset, version, sorted run ids) -> the last time that selection was audited. The route makes a
        # fresh service per request, so the window lives on the container and survives across requests.
        self._noted: dict[tuple, float] = container.services.setdefault("_training_comparison_noted", {})

    async def compare(
        self, request: Request, dataset: dict[str, Any], version: dict[str, Any], user: User, run_ids: list[str],
    ) -> dict[str, Any]:
        """The comparison of the asked runs, oldest first; raises the first refusal the checks reach."""
        self._check_ids(run_ids)
        rows = await self._owned_rows(request, user, run_ids)
        self._check_version(rows, version)
        self._check_finished(rows)
        task = self._check_task(rows)
        runs = await self._views(rows)
        self.note_opened(user.user_id, dataset["datasetId"], version["versionId"], task, run_ids)
        return {
            "datasetId": dataset["datasetId"],
            "versionId": version["versionId"],
            "task": task,
            "runs": runs,
        }

    # -- the audit of an open ------------------------------------------------

    def _first_in_window(self, key: tuple) -> bool:
        """True the first time this key is seen within OPENED_AUDIT_WINDOW (the evaluation service's pattern)."""
        now = time.monotonic()
        if len(self._noted) > 2048:
            # Prune in place: the container holds this dict, so rebinding it would orphan the window.
            for stale in [k for k, t in self._noted.items() if now - t >= OPENED_AUDIT_WINDOW]:
                del self._noted[stale]
        seen = self._noted.get(key)
        if seen is not None and now - seen < OPENED_AUDIT_WINDOW:
            return False
        self._noted[key] = now
        return True

    def note_opened(self, user_id: int, dataset_id: str, version_id: str, task: str | None, run_ids: list[str]) -> None:
        """One ``training_comparison.opened`` line per user, dataset, version and sorted run ids per window; never raises."""
        try:
            if not self._first_in_window((user_id, dataset_id, version_id, tuple(sorted(run_ids)))):
                return
            audit("training_comparison.opened", user=str(user_id), dataset=dataset_id, version=version_id,
                  task=task, runs=len(run_ids))
        except Exception as exc:  # noqa: BLE001 - auditing must never break the request
            logger.warning("Could not audit the comparison open: %s", type(exc).__name__)

    # -- the checks, in order ------------------------------------------------

    def _check_ids(self, run_ids: list[str]) -> None:
        """Check 2: 2 to 5 ids, each once, each a full match of the run-id pattern (a trailing newline fails)."""
        if not MIN_RUNS <= len(run_ids) <= MAX_RUNS:
            raise HTTPException(status_code=422, detail=BAD_RUNS)
        seen: set[str] = set()
        for run_id in run_ids:
            if run_id in seen or _RUN_ID.fullmatch(run_id) is None:
                raise HTTPException(status_code=422, detail=BAD_RUNS)
            seen.add(run_id)

    async def _owned_rows(self, request: Request, user: User, run_ids: list[str]) -> list[tuple[str, dict[str, Any]]]:
        """Check 3: every run is the caller's and of a tier the account holds; one 404 for every refusal."""
        rows: list[tuple[str, dict[str, Any]]] = []
        for run_id in run_ids:
            try:
                await ensure_run_owner(user, run_id, request)
            except HTTPException as exc:
                if exc.status_code != 404:
                    raise
                raise HTTPException(status_code=404, detail=NOT_FOUND) from None
            row = await self._training.run_row(run_id)
            if row is None or not allows(user, self._tier_of(row)):
                raise HTTPException(status_code=404, detail=NOT_FOUND)
            rows.append((run_id, row))
        return rows

    def _tier_of(self, row: dict[str, Any]) -> str:
        """The tier of the run's model: the catalogue's when it has the model, else the settings family's, else licensed.

        ``run_family`` is not used here: it falls back to a free family, which would let a removed model through.
        """
        try:
            model_id = row.get("modelId")
            if isinstance(model_id, str) and load_catalog().training_model(model_id) is not None:
                return effective_tier(model_id)
            settings = row.get("settings")
            family_id = settings.get("family") if isinstance(settings, dict) else None
            if isinstance(family_id, str) and family_id:
                family = TRAINING_CONTRACT.family(family_id)
                if family is not None:
                    return family.tier
        except Exception:  # noqa: BLE001 - any lookup error counts as licensed
            pass
        return "licensed"

    def _check_version(self, rows: list[tuple[str, dict[str, Any]]], version: dict[str, Any]) -> None:
        """Check 4: every run was trained on this version (a run of another version or another job fails)."""
        for _run_id, row in rows:
            if row.get("versionId") != version["versionId"] or row.get("annotationJobId") != version["jobId"]:
                raise HTTPException(status_code=409, detail=NOT_SAME_VERSION)

    def _check_finished(self, rows: list[tuple[str, dict[str, Any]]]) -> None:
        """Check 5: every run is COMPLETED."""
        for _run_id, row in rows:
            if str(row.get("status", "")).upper() != "COMPLETED":
                raise HTTPException(status_code=409, detail=NOT_FINISHED)

    def _check_task(self, rows: list[tuple[str, dict[str, Any]]]) -> str | None:
        """Check 6: all runs have the same task; the task is the settings' task, else that of ``run_family``."""
        tasks = {self._task_of(row) for _run_id, row in rows}
        if len(tasks) != 1:
            raise HTTPException(status_code=409, detail=NOT_SAME_TASK)
        return tasks.pop()

    def _task_of(self, row: dict[str, Any]) -> str | None:
        settings = row.get("settings")
        task = settings.get("task") if isinstance(settings, dict) else None
        if isinstance(task, str) and task:
            return task
        family = TRAINING_CONTRACT.family(run_family(row))
        return family.task if family is not None else None

    # -- the answer ---------------------------------------------------------

    async def _views(self, rows: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
        """One view per run, oldest first; the metrics-series documents are read in parallel, only for the listed rows.

        ``read_metrics_series`` reads the metrics-series document alone, and only when the run's row lists it.
        """
        series = await asyncio.gather(*(self._training.read_metrics_series(run_id, row) for run_id, row in rows))
        views = []
        for (run_id, row), document in zip(rows, series):
            epochs, best_epoch = self._epochs(row, document)
            views.append({
                "runId": run_id,
                "name": effective_name(row),
                "runNumber": run_number(row),
                "modelId": row.get("modelId"),
                "family": run_family(row),
                "settings": row.get("settings") or {},
                "startedAt": row.get("startedAt"),
                "finishedAt": row.get("finishedAt"),
                "bestEpoch": best_epoch,
                "epochs": epochs,
            })
        views.sort(key=lambda view: str(view["startedAt"] or ""))
        return views

    def _epochs(self, row: dict[str, Any], document: dict[str, Any] | None) -> tuple[list[dict[str, Any]], int | None]:
        """The epoch points and the best epoch.

        The document's epochs replace the row's points when its list is non-empty (and then the document's best epoch is
        the answer); otherwise the row's points are the answer and the best epoch is null.
        """
        row_points = row.get("metrics")
        row_points = [p for p in row_points if isinstance(p, dict)] if isinstance(row_points, list) else []
        if document is not None:
            doc_points = document.get("epochs")
            if isinstance(doc_points, list) and doc_points:
                return [_epoch_view(p) for p in doc_points if isinstance(p, dict)], document.get("bestEpoch")
        return [_epoch_view(p) for p in row_points], None