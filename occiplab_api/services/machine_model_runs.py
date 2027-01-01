"""The rules that place and stop a run on the machine a model was trained on, shared by every kind that loads trained weights.

The evaluation (#264) and the try-a-model prediction (#267) both run a user's trained weights on the user's own machine, and nowhere
else. The rules live here once: the strict read of the training run's dispatch row, the origin of a model, the pools that can take a
kind, the placement, the queue expiry and the stop-and-wait. A service passes its own words and its own kind; the rule is the same.

A worker's weights are a pickle a machine wrote, so cloud code never loads them: a model trained in the cloud, or whose dispatch row
is missing, blank or unreadable, has no placement here.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException

from cvf_core.blob import keys
from cvf_core.domain.model_package import WEIGHTS_BLOB
from cvf_core.domain.state_machine import TERMINAL, InvalidTransition, RunState
from cvf_core.queue.messages import JobKind
from occiplab_api.compute.placement import MACHINE, Placement
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.dispatch.service import RunConflict, RunNotFound
from occiplab_api.model_visibility import is_published
from occiplab_api.services.model_package import PackageStorageError, _text

logger = logging.getLogger(__name__)

BUSY = "Try again in a moment."
# How long a stop waits for an active run to end before it forces it.
CANCEL_WAIT_SECONDS = 30.0
CANCEL_POLL_SECONDS = 1.0


def model_path_ok(container: Any, run_id: str, model_path: Any) -> bool:
    """True when the run's model path is the one this API would have recorded (the one check for a start and a listing)."""
    return model_path == f"blob://{container.settings.blob.training_container}/{keys.training_key(run_id, WEIGHTS_BLOB)}"


async def model_row(container: Any, run_id: str) -> dict[str, Any] | None:
    """The training run row when it is COMPLETED and published with the model path this API would have recorded, else None."""
    try:
        row = await container.services["training"].run_row(run_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Run %s could not be read (%s)", run_id, type(exc).__name__)
        raise PackageStorageError from None
    if row is None or str(row.get("status", "")).upper() != "COMPLETED" or not is_published(row):
        return None
    if not model_path_ok(container, run_id, row.get("modelPath")):
        return None
    return row


async def training_dispatch(container: Any, job_id_raw: Any, run_id: str, *, strict: bool, not_yet: str) -> RunRecord | None:
    """The training run's dispatch row: where it was placed.

    ``strict`` (a start) fails closed: no dispatch service, no job id, a missing row or an unreadable one is a refusal, never a guess of
    "cloud". Without it (a listing) a row that cannot be read answers None.
    """
    runs = container.services.get("runs")
    job_id = _text(job_id_raw)
    if runs is None or not job_id:
        if strict:
            raise HTTPException(status_code=409 if runs is not None else 503, detail=not_yet)
        return None
    try:
        return await runs.get(job_id, run_id)
    except RunNotFound:
        if strict:
            raise HTTPException(status_code=409, detail=not_yet) from None
        return None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Run %s: dispatch row not read (%s)", run_id, type(exc).__name__)
        if strict:
            raise HTTPException(status_code=503, detail=BUSY) from None
        return None


def origin(trained: RunRecord | None) -> str:
    """``machine`` for a row that positively says so, ``cloud`` for any other row (a blank one reads as cloud), else ``unknown``."""
    if trained is None:
        return "unknown"
    return "machine" if trained.on_machine and trained.pool_id else "cloud"


async def ready_pools(container: Any, user_id: int, kind: JobKind) -> set[str]:
    """The pools where one of the user's machines can take ``kind`` (one machine listing; empty when it cannot be read)."""
    compute = container.services.get("compute")
    if compute is None:
        return set()
    try:
        machines = [m for m in await compute.list_machines(user_id) if not m.revoked]
    except Exception:  # noqa: BLE001
        logger.warning("Machines could not be listed", exc_info=True)
        return set()
    return {m.pool_id for m in machines if m.pool_id and kind.value in compute.allowed_kinds_for(m)}


async def place(container: Any, trained: RunRecord | None, user_id: int, kind: JobKind, *, not_yet: str, no_machine: str) -> Placement:
    """Where a run of ``kind`` on this training run goes. The only place that decides.

    Phase 1: the pool the model was trained in, provided one of the user's Windows machines there can take the kind. A run trained
    in the cloud, or with no positive record, is refused. Running in the cloud later is a change to this function.
    """
    if origin(trained) != "machine":
        raise HTTPException(status_code=409, detail=not_yet)
    assert trained is not None
    pool_id = trained.pool_id
    if not pool_id or pool_id not in await ready_pools(container, user_id, kind):
        raise HTTPException(status_code=409, detail=no_machine)
    return Placement(MACHINE, pool_id)


async def expire(container: Any, run: RunRecord, expiry: Any) -> bool:
    """Stop a run that has waited in the line longer than ``expiry`` (a timedelta); True when it was stopped."""
    runs = container.services.get("runs")
    if runs is None or run.state is not RunState.QUEUED or run.queued_at is None:
        return False
    if datetime.now(timezone.utc) - run.queued_at <= expiry:
        return False
    try:
        updated = await runs.request_cancel(run.job_id, run.attempt_id, force=False)
    except (RunNotFound, RunConflict, InvalidTransition):
        return False
    except Exception:  # noqa: BLE001
        logger.warning("Could not expire run %s", run.attempt_id, exc_info=True)
        return False
    return updated.state is RunState.CANCELLED


async def stop(
    runs: Any, job_id: str, attempt_ids: list[str], *, wait_seconds: float = CANCEL_WAIT_SECONDS,
    poll_seconds: float = CANCEL_POLL_SECONDS,
) -> None:
    """Ask each active run to stop, wait up to ``wait_seconds`` for all, then force the rest."""
    pending: list[str] = []
    for attempt_id in attempt_ids:
        try:
            run = await runs.get(job_id, attempt_id)
            if run.state not in TERMINAL:
                await runs.request_cancel(job_id, attempt_id, force=False)
                pending.append(attempt_id)
        except (RunNotFound, RunConflict, InvalidTransition):
            continue
        except Exception:  # noqa: BLE001
            logger.warning("Could not cancel run %s", attempt_id, exc_info=True)
    deadline = time.monotonic() + wait_seconds
    while pending and time.monotonic() < deadline:
        still = []
        for attempt_id in pending:
            try:
                if (await runs.get(job_id, attempt_id)).state not in TERMINAL:
                    still.append(attempt_id)
            except RunNotFound:
                continue
        pending = still
        if pending:
            await asyncio.sleep(poll_seconds)
    for attempt_id in pending:
        try:
            await runs.request_cancel(job_id, attempt_id, force=True)
        except (RunNotFound, RunConflict, InvalidTransition):
            continue
        except Exception:  # noqa: BLE001
            logger.warning("Could not force-stop run %s", attempt_id, exc_info=True)


async def claim_allowed(container: Any, run: RunRecord) -> bool | None:
    """Whether the run's user still owns the model run its request names, checked at claim.

    True: the owner; the run may be claimed. False: not the owner (the model is gone, or is another user's, or the request names
    none); the run is stopped. None: it could not be checked (storage failed); the caller leaves the run queued and tries again at the
    next poll, so a storage hiccup never cancels a good run.

    The ``training`` container has no owner check of its own in the broker, so this is the second look at the one thing the artifact
    scope cannot see.
    """
    from cvf_core.domain.models import User
    from occiplab_api.auth.ownership import user_owns_job_id

    try:
        runs = container.services.get("runs")
        if runs is None:
            raise RuntimeError("Work dispatch is not configured.")
        request = await runs.read_request(run)
        model_run_id = request.get("model_run_id") if isinstance(request, dict) else None
        if not isinstance(model_run_id, str) or keys.TRAINING_RUN_ID.fullmatch(model_run_id) is None:
            return False
        job_id = await container.services["training"].get_run_job_id(model_run_id)
        if not job_id:
            return False
        return await user_owns_job_id(container, User(user_id=run.user_id, display_name="", email=""), job_id)
    except Exception:  # noqa: BLE001 - could not check: not an answer
        logger.warning("Run %s: claim check failed", run.attempt_id, exc_info=True)
        return None


__all__ = [
    "BUSY", "claim_allowed", "CANCEL_POLL_SECONDS", "CANCEL_WAIT_SECONDS", "expire", "model_path_ok", "model_row", "origin", "place", "ready_pools",
    "stop", "training_dispatch",
]
