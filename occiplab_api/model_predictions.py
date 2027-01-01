"""Trying a model: one trained model run on one image or one video of the user's.

A prediction is a record next to the training artifacts (``predictions/{job_id}/{prediction_id}.json``, outside the folder the run writes
to) plus a dispatch run of kind ``model.predict`` that shares its id. ``{job_id}`` is the job the model was trained from. The record is
written only by this API and binds the model run, the user and the source, so nothing a worker sends can name another prediction.
An uploaded image is kept as ``predictions/{job_id}/{prediction_id}.img`` (never linked, deleted when the run ends); a run on a video
also has a marker ``prediction-sources/{source_job_id}/{job_id}/{prediction_id}`` so that deleting or replacing the video finds its
results. The result is a document the worker wrote under ``predictions/{job_id}/{prediction_id}/``, which this API reads with a bound and
parses with core against the record before showing any of it. Every failure text a user sees is one of a closed set.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from cvf_core.blob import keys
from cvf_core.domain.prediction_document import MAX_DOCUMENT_BYTES as CORE_MAX_DOCUMENT_BYTES
from cvf_core.domain.prediction_document import PREDICTION_TASKS, SOURCES

# A record holds the class list; one that does not fit is refused at start rather than cut.
MAX_RECORD_BYTES = 16 * 1024
# The newest records a listing reads. A job's folder never holds more than this many predictions (a start is refused beyond it).
MAX_RECORDS = 200
# One model keeps at most this many results.
MAX_PER_MODEL = 50
# A document is read with this bound plus one byte, so a blob that grew between a size check and the read cannot slip through.
MAX_DOCUMENT_BYTES = CORE_MAX_DOCUMENT_BYTES
# The picture of an image run larger than this, or of another type, is never linked.
MAX_PICTURE_BYTES = 2 * 1024 * 1024
PICTURE_CONTENT_TYPE = "image/jpeg"
# An uploaded image: JPEG or PNG, at most this many bytes. The upload is never decoded here.
MAX_IMAGE_BYTES = 10 * 1024 * 1024
IMAGE_CONTENT_TYPE = "application/octet-stream"
# A run still waiting after this long is stopped: it no longer counts as active.
QUEUED_EXPIRY = timedelta(minutes=30)
# A record without a run row is a start that is still being written; after this it is a lost start.
RECORD_GRACE = timedelta(seconds=90)
# How long a listing of a job's records is reused.
LIST_CACHE_SECONDS = 3.0

_SHA256 = re.compile(r"[0-9a-f]{64}", re.ASCII)
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", re.ASCII)
_FILE = re.compile(r"[A-Za-z0-9._-]{1,255}", re.ASCII)
_TEXT_MAX = 200

# The first bytes of the two kinds of picture the route takes; nothing else is stored.
_JPEG = b"\xff\xd8\xff"
_PNG = b"\x89PNG\r\n\x1a\n"

# The only failure texts a user is ever shown. The worker sends exactly these (training_worker/handlers/prediction.py, CLOSED_REASONS);
# anything else, from a worker or from the platform, reads as GENERIC.
GENERIC = "The model could not be run."
UNREADABLE = "The result could not be read."
STOPPED = "The run was stopped."
EXPIRED = "The run did not start in time. Try again."
_WORKER_REASONS = (
    "This kind of model cannot be tried yet.",
    "The weights of this model changed since the run was started. Open the model and try again.",
    "The video is no longer available.",
    "The image could not be read.",
    "The model found too many objects to show.",
    "Preparing the video took too long.",
    GENERIC,
    "This machine cannot confine the run, so it did not start.",
)
_REASONS = frozenset(_WORKER_REASONS)
# The stages a worker may name; any other stage is not shown.
STAGES = frozenset({"preparing", "downloading", "cutting", "predicting", "uploading"})


def failure_reason(error: Any) -> str:
    """The user-facing reason for a failed run: the worker's text only when it is one of the closed set."""
    return error if isinstance(error, str) and error in _REASONS else GENERIC


def new_prediction_id() -> str:
    return f"pr_{uuid.uuid4().hex[:16]}"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_job_id(value: Any) -> bool:
    return isinstance(value, str) and _ID.fullmatch(value) is not None


def is_prediction_id(value: Any) -> bool:
    return isinstance(value, str) and keys.PREDICTION_ID.fullmatch(value) is not None


def picture_kind(data: bytes) -> str | None:
    """``jpeg`` or ``png`` by the first bytes alone (the picture is never decoded here), else None."""
    if data.startswith(_JPEG) and len(data) > len(_JPEG) + 8:
        return "jpeg"
    if data.startswith(_PNG) and len(data) > len(_PNG) + 8:
        return "png"
    return None


# -- records -------------------------------------------------------------------------------------------------------


def _names(raw: Any) -> list[str] | None:
    if not isinstance(raw, list) or not 1 <= len(raw) <= 1000:
        return None
    if not all(isinstance(n, str) and 0 < len(n) <= 100 for n in raw):
        return None
    return list(raw)


def _text(raw: Any) -> str | None:
    return raw if isinstance(raw, str) and len(raw) <= _TEXT_MAX else None


def clean_record(raw: Any, job_id: str, prediction_id: str) -> dict[str, Any] | None:
    """The record as the API wrote it, or None when it is not one (every field is checked; nothing else is kept)."""
    if not isinstance(raw, dict) or not is_prediction_id(prediction_id):
        return None
    try:
        created = datetime.fromisoformat(raw["createdAt"])
    except (KeyError, TypeError, ValueError):
        return None
    classes = _names(raw.get("classes"))
    model = raw.get("model")
    if not isinstance(model, dict) or classes is None or created.tzinfo is None:
        return None
    snapshot = {k: _text(model.get(k)) for k in ("baseModel", "family")}
    image_size, sha = model.get("imageSize"), model.get("weightsSha256")
    source = raw.get("source")
    checks = {
        "predictionId": raw.get("predictionId") == prediction_id,
        "jobId": raw.get("jobId") == job_id and _ID.fullmatch(job_id) is not None,
        "modelRunId": isinstance(raw.get("modelRunId"), str) and keys.TRAINING_RUN_ID.fullmatch(raw["modelRunId"]) is not None,
        "userId": isinstance(raw.get("userId"), int) and not isinstance(raw.get("userId"), bool),
        "source": source in SOURCES,
        "task": raw.get("task") in PREDICTION_TASKS,
        "placement": raw.get("placement") == "machine",
        "weightsOrigin": raw.get("weightsOrigin") == "machine",
        "model": all(v is not None for v in snapshot.values())
        and isinstance(image_size, int) and not isinstance(image_size, bool) and 32 <= image_size <= 4096
        and isinstance(sha, str) and _SHA256.fullmatch(sha) is not None,
    }
    if source == "video":
        etag = raw.get("videoEtag")
        checks["sourceJobId"] = isinstance(raw.get("sourceJobId"), str) and _ID.fullmatch(raw["sourceJobId"]) is not None
        checks["videoFile"] = isinstance(raw.get("videoFile"), str) and _FILE.fullmatch(raw["videoFile"]) is not None
        checks["videoEtag"] = etag is None or (isinstance(etag, str) and 0 < len(etag) <= 200)
    if not all(checks.values()):
        return None
    clean = {
        "predictionId": prediction_id, "jobId": job_id, "modelRunId": raw["modelRunId"], "userId": raw["userId"],
        "source": source, "task": raw["task"], "classes": classes,
        "model": {**snapshot, "imageSize": image_size, "weightsSha256": sha},
        "placement": "machine", "weightsOrigin": "machine", "createdAt": raw["createdAt"],
    }
    if source == "video":
        clean.update(sourceJobId=raw["sourceJobId"], videoFile=raw["videoFile"], videoEtag=raw.get("videoEtag"))
    return clean


def write_record(blob, container: str, record: dict[str, Any]) -> None:
    body = json.dumps(record).encode("utf-8")
    if len(body) > MAX_RECORD_BYTES:
        raise ValueError("the prediction record is too large")
    blob.upload_bytes(body, container, keys.prediction_record_key(record["jobId"], record["predictionId"]), "application/json")


def delete_record(blob, container: str, job_id: str, prediction_id: str) -> None:
    try:
        blob.delete(container, keys.prediction_record_key(job_id, prediction_id))
    except Exception:  # noqa: BLE001 - a record that is left behind reads as a lost start
        pass


def delete_record_strict(blob, container: str, job_id: str, prediction_id: str) -> None:
    """Delete a record and let a storage failure raise, for a deletion that must be able to say it failed."""
    blob.delete(container, keys.prediction_record_key(job_id, prediction_id))


def read_record(blob, container: str, job_id: str, prediction_id: str) -> dict[str, Any] | None:
    """One prediction's record, or None (blocking; run in a thread). This is the whole cost of a poll: one bounded read."""
    if not is_prediction_id(prediction_id):
        return None
    try:
        raw = blob.download_range(container, keys.prediction_record_key(job_id, prediction_id), 0, MAX_RECORD_BYTES + 1)
    except FileNotFoundError:
        return None
    except ValueError:  # an id the keys refuse
        return None
    if len(raw) > MAX_RECORD_BYTES:
        return None
    try:
        return clean_record(json.loads(raw), job_id, prediction_id)
    except (ValueError, RecursionError):
        return None


def record_ids(blob, container: str, job_id: str, limit: int | None = MAX_RECORDS) -> list[dict[str, Any]]:
    """The listing items of a job's record blobs (``name`` and ``last_modified``), newest first. ``None`` lists every record."""
    prefix = f"predictions/{job_id}/"
    epoch = datetime.min.replace(tzinfo=timezone.utc)
    items = [
        i for i in blob.list_blobs(container, prefix)
        if i["name"].endswith(".json") and is_prediction_id(i["name"][len(prefix):-5]) and "/" not in i["name"][len(prefix):]
    ]
    items.sort(key=lambda i: (i.get("last_modified") or epoch, i["name"]), reverse=True)
    return items if limit is None else items[:limit]


def read_records(blob, container: str, job_id: str, limit: int | None = MAX_RECORDS) -> list[dict[str, Any]]:
    """A job's newest prediction records, newest first (blocking; run in a thread). At most ``limit`` blobs of at most 16 KiB."""
    prefix = f"predictions/{job_id}/"
    records = []
    for item in record_ids(blob, container, job_id, limit):
        record = read_record(blob, container, job_id, item["name"][len(prefix):-5])
        if record is not None:
            records.append(record)
    return sorted(records, key=lambda r: (r["createdAt"], r["predictionId"]), reverse=True)


# -- what a prediction leaves in storage ------------------------------------------------------------------------------


def write_image(blob, container: str, job_id: str, prediction_id: str, data: bytes) -> None:
    """The uploaded picture, stored as an opaque blob: no link is ever made to it."""
    blob.upload_bytes(data, container, keys.prediction_image_key(job_id, prediction_id), IMAGE_CONTENT_TYPE)


def write_marker(blob, container: str, source_job_id: str, job_id: str, prediction_id: str) -> None:
    blob.upload_bytes(b"", container, keys.prediction_source_key(source_job_id, job_id, prediction_id), "application/octet-stream")


def delete_marker(blob, container: str, source_job_id: str, job_id: str, prediction_id: str) -> None:
    blob.delete(container, keys.prediction_source_key(source_job_id, job_id, prediction_id))


def delete_image(blob, container: str, job_id: str, prediction_id: str) -> None:
    blob.delete(container, keys.prediction_image_key(job_id, prediction_id))


def delete_prefix(blob, container: str, job_id: str, prediction_id: str) -> None:
    blob.delete_prefix(container, keys.prediction_prefix(job_id, prediction_id))


def delete_all_for_job(blob, container: str, job_id: str) -> None:
    """Every record, image and result folder of a job (blocking; run in a thread)."""
    blob.delete_prefix(container, f"predictions/{job_id}/")


def markers_of(blob, container: str, source_job_id: str) -> list[tuple[str, str]]:
    """``(job_id, prediction_id)`` of every prediction run on this job's video (blocking; run in a thread)."""
    prefix = f"prediction-sources/{source_job_id}/"
    found = []
    for item in blob.list_blobs(container, prefix):
        parts = item["name"][len(prefix):].split("/")
        if len(parts) == 2 and _ID.fullmatch(parts[0]) and is_prediction_id(parts[1]):
            found.append((parts[0], parts[1]))
    return found


def read_document(blob, container: str, job_id: str, prediction_id: str) -> bytes | None:
    """The stored document of a prediction, read with a bound (MAX_DOCUMENT_BYTES + 1 bytes at most), or None when missing.

    The caller refuses anything longer than MAX_DOCUMENT_BYTES; there is no separate size call that a worker could race.
    """
    try:
        return blob.download_range(container, keys.prediction_document_key(job_id, prediction_id), 0, MAX_DOCUMENT_BYTES + 1)
    except FileNotFoundError:
        return None


def run_outcome(run: Any) -> tuple[str, str | None]:
    """``(state, error)`` of a prediction's dispatch run as a client may see it, from the run record alone.

    The error is always one of the closed texts, never the worker's own. Whether a completed run's document can be read is decided
    where the document is read.
    """
    state = run.state.value
    if state == "FAILED":
        return state, failure_reason(run.error)
    if state == "CANCELLED":
        return state, STOPPED
    return state, None


__all__ = [
    "EXPIRED", "GENERIC", "IMAGE_CONTENT_TYPE", "LIST_CACHE_SECONDS", "MAX_DOCUMENT_BYTES", "MAX_IMAGE_BYTES", "MAX_PER_MODEL",
    "MAX_PICTURE_BYTES", "MAX_RECORDS", "MAX_RECORD_BYTES", "PICTURE_CONTENT_TYPE", "QUEUED_EXPIRY", "RECORD_GRACE", "STAGES",
    "STOPPED", "UNREADABLE", "clean_record", "delete_all_for_job", "delete_image", "delete_marker", "delete_prefix", "delete_record", "delete_record_strict", "is_job_id",
    "failure_reason", "is_prediction_id", "markers_of", "new_prediction_id", "now_iso", "picture_kind", "read_document", "read_record",
    "read_records", "record_ids", "run_outcome", "write_image", "write_marker", "write_record",
]
