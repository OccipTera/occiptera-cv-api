"""A run is one dispatched attempt of a job (plan 03 §4.3).

Stored in its own ``JobRuns`` table (PartitionKey=jobId, RowKey=attemptId), so
the legacy job row is untouched and a job keeps its run history. All state
transitions go through :func:`foundry_api.dispatch.state_machine.apply` and are
persisted with an ETag-guarded update.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from foundry_api.dispatch.messages import JobKind
from foundry_api.dispatch.state_machine import RunState


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


def _parse(value: Any) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(str(value))


@dataclass
class RunRecord:
    job_id: str
    attempt_id: str
    kind: JobKind
    user_id: int
    state: RunState = RunState.QUEUED
    request_ref: str = ""
    dequeue_count: int = 0
    lease_owner: str | None = None
    lease_expires_at: datetime | None = None
    queued_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    cancel_requested_at: datetime | None = None
    stage: str = ""
    progress: float = 0.0
    current_frame: int | None = None
    total_frames: int | None = None
    error: str | None = None
    result: dict[str, Any] = field(default_factory=dict)
    # Set by the repository on read; used for the conditional update.
    etag: str | None = None

    @property
    def cancel_requested(self) -> bool:
        return self.cancel_requested_at is not None

    def to_entity(self) -> dict[str, Any]:
        import json

        return {
            "PartitionKey": self.job_id,
            "RowKey": self.attempt_id,
            "kind": self.kind.value,
            "userId": int(self.user_id),
            "state": self.state.value,
            "requestRef": self.request_ref,
            "dequeueCount": int(self.dequeue_count),
            "leaseOwner": self.lease_owner or "",
            "leaseExpiresAt": _iso(self.lease_expires_at) or "",
            "queuedAt": _iso(self.queued_at) or "",
            "startedAt": _iso(self.started_at) or "",
            "finishedAt": _iso(self.finished_at) or "",
            "cancelRequestedAt": _iso(self.cancel_requested_at) or "",
            "stage": self.stage,
            "progress": float(self.progress),
            "currentFrame": -1 if self.current_frame is None else int(self.current_frame),
            "totalFrames": -1 if self.total_frames is None else int(self.total_frames),
            "error": self.error or "",
            "resultJson": json.dumps(self.result),
        }

    @classmethod
    def from_entity(cls, entity: dict[str, Any]) -> "RunRecord":
        import json

        def opt_int(value: Any) -> int | None:
            return None if value in (None, "", -1) else int(value)

        return cls(
            job_id=str(entity["PartitionKey"]),
            attempt_id=str(entity["RowKey"]),
            kind=JobKind(entity["kind"]),
            user_id=int(entity.get("userId", 0)),
            state=RunState(entity["state"]),
            request_ref=str(entity.get("requestRef", "")),
            dequeue_count=int(entity.get("dequeueCount", 0)),
            lease_owner=entity.get("leaseOwner") or None,
            lease_expires_at=_parse(entity.get("leaseExpiresAt")),
            queued_at=_parse(entity.get("queuedAt")),
            started_at=_parse(entity.get("startedAt")),
            finished_at=_parse(entity.get("finishedAt")),
            cancel_requested_at=_parse(entity.get("cancelRequestedAt")),
            stage=str(entity.get("stage", "")),
            progress=float(entity.get("progress", 0.0)),
            current_frame=opt_int(entity.get("currentFrame")),
            total_frames=opt_int(entity.get("totalFrames")),
            error=entity.get("error") or None,
            result=json.loads(entity.get("resultJson") or "{}"),
            etag=entity.get("etag"),
        )
