"""Queue message contract (plan 03 §4.2).

Only a pointer goes on the queue. The full request document is written to blob
storage *before* the enqueue (``request_ref``), which sidesteps the 64 KB
message limit and keeps messages cheap to redeliver.
"""

from __future__ import annotations

import secrets
import time
from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

SCHEMA_VERSION = 1


class JobKind(str, Enum):
    TRACKING_RUN = "tracking.run"
    REANCHOR_RUN = "reanchor.run"
    TRAINING_RUN = "training.run"
    MEDIA_PROBE = "media.probe"
    QUALITY_RUN = "quality.run"
    DATASET_PREPARE = "dataset.prepare"
    DATASET_EXPORT = "dataset.export"


# Logical queue per kind. Real queue names get a configurable prefix.
QUEUE_FOR_KIND: dict[JobKind, str] = {
    JobKind.TRACKING_RUN: "jobs-tracking",
    JobKind.REANCHOR_RUN: "jobs-reanchor",
    JobKind.TRAINING_RUN: "jobs-training",
    JobKind.MEDIA_PROBE: "jobs-media",
    JobKind.QUALITY_RUN: "jobs-media",
    JobKind.DATASET_PREPARE: "jobs-media",
    JobKind.DATASET_EXPORT: "jobs-media",
}

POISON_SUFFIX = "-poison"

_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def new_attempt_id() -> str:
    """A 26-character, time-ordered, URL-safe id (ULID layout).

    48 bits of millisecond timestamp then 80 random bits, Crockford base32, so
    attempts sort by creation time and are unguessable.
    """
    value = (int(time.time() * 1000) << 80) | secrets.randbits(80)
    chars = []
    for _ in range(26):
        chars.append(_CROCKFORD[value & 31])
        value >>= 5
    return "".join(reversed(chars))


def poison_queue_for(queue: str) -> str:
    return queue + POISON_SUFFIX


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobMessage(BaseModel):
    """The pointer message. camelCase on the wire."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="ignore")

    schema_version: int = SCHEMA_VERSION
    kind: JobKind
    job_id: str
    attempt_id: str
    request_ref: str
    enqueued_at: str = Field(default_factory=_utcnow)
    trace_id: str = ""

    def to_wire(self) -> str:
        return self.model_dump_json(by_alias=True)

    @classmethod
    def from_wire(cls, text: str) -> "JobMessage":
        message = cls.model_validate_json(text)
        if message.schema_version > SCHEMA_VERSION:
            raise ValueError(f"Unsupported message schemaVersion {message.schema_version}")
        return message

    @property
    def queue(self) -> str:
        return QUEUE_FOR_KIND[self.kind]


def request_blob_key(job_id: str, attempt_id: str) -> str:
    """Where the full request document for an attempt lives."""
    return f"{job_id}/{attempt_id}.json"
