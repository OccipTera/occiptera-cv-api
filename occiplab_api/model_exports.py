"""Model exports: a run that converts a trained run's weights into another format (ONNX first).

An export is a record next to the training artifacts (``model-exports/{run_id}/{export_id}.json``, outside every write
scope a worker holds) plus a dispatch run of kind ``model.export`` that shares its id. The record says what was asked
for; the run says how far it is and what the worker reported. Nothing a worker reports is served as it came: the result
is parsed strictly (:func:`parse_result`) and every failure text is mapped to a closed set (:func:`failure_reason`).
"""

from __future__ import annotations

import json
import math
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
)

from cvf_core.domain.model_package import EXPORT_ID, export_name

RECORD_PREFIX = "model-exports/"
# One marker per cloud export started, per user and UTC day: the daily cap counts them.
DAY_PREFIX = "model-export-days/"

MAX_RECORDS = 50
# A run keeps at most this many export records; a start beyond it is refused (reads still take the newest 50).
MAX_RECORDS_PER_RUN = 200
# An export still waiting after this long is stopped: it no longer counts as active or as a cloud run.
QUEUED_EXPIRY = timedelta(minutes=30)
MAX_RECORD_BYTES = 4 * 1024
MAX_EXPORT_BYTES = 2 * 1024**3
MAX_IMAGES = 8
MIN_OPSET, MAX_OPSET = 1, 64
MAX_IMAGE_SIZE = 16384
# The tolerance the worker checks against; a result that claims a looser one is refused.
PARITY_TOLERANCE = 0.001
PARITY_SOURCES = ("stored", "generated")
# A record without a run row is a start that is still being written; after this it is a lost start.
RECORD_GRACE = timedelta(seconds=90)

_SHA256 = re.compile(r"[0-9a-f]{64}", re.ASCII)
_VERSION_KEY = re.compile(r"[A-Za-z0-9._-]{1,40}", re.ASCII)
_VERSION_VALUE = re.compile(r"[A-Za-z0-9._+-]{1,40}", re.ASCII)
_JOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", re.ASCII)

# The only failure texts a user is ever shown. The worker sends exactly these (closed set); anything else, from a worker
# or from the platform, reads as GENERIC.
GENERIC = "The model could not be exported."
UNREADABLE = "The export result could not be read."
STOPPED = "The export was stopped."
EXPIRED = "The export did not start in time. Try again."
_REASONS = frozenset({
    "This model family cannot be exported to this format.",
    "The weights changed since the export was requested. Open the model page and try again.",
    "The ONNX model did not reproduce the trained model's predictions, so it is not offered.",
    "The export could not be confined on the cloud worker, so it did not start.",
    "This machine cannot confine the export. Exports of models trained on your machines need a Windows machine with the connector.",
    GENERIC,
})
# The stages a worker may name; any other stage is not shown.
STAGES = frozenset({"preparing", "downloading", "staging", "converting", "verifying", "uploading"})


def failure_reason(error: Any) -> str:
    """The user-facing reason for a failed export: the worker's text only when it is one of the closed set."""
    return error if isinstance(error, str) and error in _REASONS else GENERIC


def export_record_key(run_id: str, export_id: str) -> str:
    return f"{RECORD_PREFIX}{run_id}/{export_id}.json"


def export_prefix(run_id: str) -> str:
    return f"{RECORD_PREFIX}{run_id}/"


def new_export_id() -> str:
    return f"mx_{uuid.uuid4().hex[:16]}"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# -- records -------------------------------------------------------------------------------------------------------


def clean_record(raw: Any, run_id: str, export_id: str) -> dict[str, Any] | None:
    """The record as the API wrote it, or None when it is not one (every field is checked; nothing else is kept)."""
    if not isinstance(raw, dict) or EXPORT_ID.fullmatch(export_id) is None:
        return None
    try:
        created = datetime.fromisoformat(raw["createdAt"])
    except (KeyError, TypeError, ValueError):
        return None
    fields = {
        "exportId": raw.get("exportId") == export_id,
        "runId": raw.get("runId") == run_id,
        "jobId": isinstance(raw.get("jobId"), str) and _JOB_ID.fullmatch(raw["jobId"]) is not None,
        "userId": isinstance(raw.get("userId"), int) and not isinstance(raw.get("userId"), bool),
        "format": isinstance(raw.get("format"), str) and 1 <= len(raw["format"]) <= 20,
        "placement": raw.get("placement") in ("cloud", "machine"),
        "weightsSha256": isinstance(raw.get("weightsSha256"), str) and _SHA256.fullmatch(raw["weightsSha256"]) is not None,
    }
    if not all(fields.values()) or created.tzinfo is None:
        return None
    return {k: raw[k] for k in ("exportId", "runId", "jobId", "userId", "format", "placement", "weightsSha256", "createdAt")}


def write_record(blob, container: str, record: dict[str, Any]) -> None:
    blob.upload_bytes(
        json.dumps(record).encode("utf-8"), container, export_record_key(record["runId"], record["exportId"]),
        "application/json",
    )


def delete_record(blob, container: str, run_id: str, export_id: str) -> None:
    try:
        blob.delete(container, export_record_key(run_id, export_id))
    except Exception:  # noqa: BLE001 - a record that is left behind reads as a lost start
        pass


def _read_one(blob, container: str, run_id: str, export_id: str) -> dict[str, Any] | None:
    try:
        raw = blob.download_range(container, export_record_key(run_id, export_id), 0, MAX_RECORD_BYTES + 1)
    except FileNotFoundError:
        return None
    if len(raw) > MAX_RECORD_BYTES:
        return None
    try:
        return clean_record(json.loads(raw), run_id, export_id)
    except ValueError:
        return None


def read_record(blob, container: str, run_id: str, export_id: str) -> dict[str, Any] | None:
    """One export's record, or None (blocking; run in a thread). ``export_id`` must be a whole export id."""
    if EXPORT_ID.fullmatch(export_id) is None:
        return None
    return _read_one(blob, container, run_id, export_id)


def _record_items(blob, container: str, run_id: str) -> list[dict[str, Any]]:
    prefix = export_prefix(run_id)
    return [
        item for item in blob.list_blobs(container, prefix)
        if item["name"].endswith(".json") and EXPORT_ID.fullmatch(item["name"][len(prefix):-5]) is not None
    ]


def count_records(blob, container: str, run_id: str) -> int:
    """How many record blobs the run holds (blocking; run in a thread)."""
    return len(_record_items(blob, container, run_id))


def read_records(blob, container: str, run_id: str) -> list[dict[str, Any]]:
    """The run's newest export records, newest first: at most 50 blobs of at most 4 KiB each (blocking; run in a thread).

    The newest are chosen by the blob's last-modified time, so a run with more records never loses its latest export.
    """
    prefix = export_prefix(run_id)
    epoch = datetime.min.replace(tzinfo=timezone.utc)
    items = sorted(_record_items(blob, container, run_id), key=lambda i: (i.get("last_modified") or epoch, i["name"]), reverse=True)
    names = [i["name"] for i in items[:MAX_RECORDS]]
    records = [r for name in names if (r := _read_one(blob, container, run_id, name[len(prefix):-5])) is not None]
    return sorted(records, key=lambda r: (r["createdAt"], r["exportId"]), reverse=True)


# -- the daily cloud cap -----------------------------------------------------------------------------------------


def day_key(user_id: int, day: str, export_id: str) -> str:
    return f"{DAY_PREFIX}{int(user_id)}/{day}/{export_id}"


def utc_day(moment: datetime | None = None) -> str:
    return (moment or datetime.now(timezone.utc)).astimezone(timezone.utc).strftime("%Y-%m-%d")


def unmark_cloud_start(blob, container: str, user_id: int, export_id: str) -> None:
    """Take back today's count of an export that was refused (blocking; run in a thread)."""
    try:
        blob.delete(container, day_key(user_id, utc_day(), export_id))
    except Exception:  # noqa: BLE001
        pass


def count_cloud_today(blob, container: str, user_id: int) -> int:
    """Cloud exports the user started on this UTC day (blocking; run in a thread)."""
    return len(blob.list_blobs(container, f"{DAY_PREFIX}{int(user_id)}/{utc_day()}/"))


def mark_cloud_start(blob, container: str, user_id: int, export_id: str) -> None:
    """Count one cloud export for today, and drop the user's markers of earlier days (blocking; run in a thread)."""
    today = utc_day()
    blob.upload_bytes(b"1", container, day_key(user_id, today, export_id), "text/plain")
    keep = f"{DAY_PREFIX}{int(user_id)}/{today}/"
    for item in blob.list_blobs(container, f"{DAY_PREFIX}{int(user_id)}/"):
        if not item["name"].startswith(keep):
            try:
                blob.delete(container, item["name"])
            except Exception:  # noqa: BLE001
                pass


# -- the worker's result ----------------------------------------------------------------------------------------


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _Parity(_Strict):
    passed: StrictBool
    images: StrictInt = Field(ge=1, le=MAX_IMAGES)
    source: Literal["stored", "generated"]
    max_abs_diff: StrictFloat | StrictInt = Field(alias="maxAbsDiff", ge=0, allow_inf_nan=False)
    rtol: StrictFloat | StrictInt = Field(gt=0, le=PARITY_TOLERANCE, allow_inf_nan=False)
    atol: StrictFloat | StrictInt = Field(gt=0, le=PARITY_TOLERANCE, allow_inf_nan=False)


class ExportResult(_Strict):
    """What a completed export's worker reported, with the only shapes this API accepts."""

    file: StrictStr
    size: StrictInt = Field(gt=0, le=MAX_EXPORT_BYTES)
    sha256: StrictStr
    format: Literal["onnx"]
    opset: StrictInt = Field(ge=MIN_OPSET, le=MAX_OPSET)
    image_size: StrictInt = Field(alias="imageSize", ge=1, le=MAX_IMAGE_SIZE)
    parity: _Parity
    framework_versions: dict[StrictStr, StrictStr] = Field(alias="frameworkVersions", max_length=8)


def parse_result(raw: Any, export_id: str, fmt: str, extension: str) -> ExportResult | None:
    """The worker's result when it is exactly what an honest worker sends for this export, else None.

    The file name must be the one the API derives from the export id, the format the one asked for, the parity check
    passed on 1 to 8 images with finite numbers within the tolerance, and nothing else may be present.
    """
    if not isinstance(raw, dict):
        return None
    try:
        result = ExportResult.model_validate(raw)
        if result.file != export_name(export_id, extension) or result.format != fmt:
            return None
    except (ValidationError, ValueError):
        return None
    parity = result.parity
    if parity.passed is not True or not all(math.isfinite(v) for v in (parity.max_abs_diff, parity.rtol, parity.atol)):
        return None
    # An output is a coordinate (up to the image size), a score or a mask value, so a difference inside the tolerance stays
    # below atol + rtol * 2 * image size; anything larger is a record that does not add up.
    if parity.max_abs_diff > PARITY_TOLERANCE + PARITY_TOLERANCE * 2 * result.image_size:
        return None
    if _SHA256.fullmatch(result.sha256) is None:
        return None
    for key, value in result.framework_versions.items():
        if _VERSION_KEY.fullmatch(key) is None or _VERSION_VALUE.fullmatch(value) is None:
            return None
    return result


def run_outcome(run: Any) -> tuple[str, str | None]:
    """``(state, error)`` of an export's dispatch run as a client may see it, from the run record alone.

    A completed run whose result is not exactly what an honest worker sends reads as failed. The error is always one of the
    closed texts, never the worker's own. (Phase 1 has one format, so the file extension is fixed here.)
    """
    state = run.state.value
    if state == "COMPLETED":
        if parse_result(run.result, run.attempt_id, "onnx", ".onnx") is None:
            return "FAILED", UNREADABLE
        return state, None
    if state == "FAILED":
        return state, failure_reason(run.error)
    if state == "CANCELLED":
        return state, STOPPED
    return state, None


__all__ = [
    "run_outcome",
    "GENERIC", "UNREADABLE", "STOPPED", "EXPIRED", "MAX_RECORDS_PER_RUN", "QUEUED_EXPIRY", "count_records", "unmark_cloud_start", "STAGES", "ExportResult", "clean_record", "count_cloud_today", "day_key",
    "delete_record", "export_prefix", "export_record_key", "failure_reason", "mark_cloud_start", "new_export_id",
    "now_iso", "parse_result", "read_record", "read_records", "utc_day", "write_record", "RECORD_GRACE",
]
