"""Model evaluations: a trained model scored on the frames of a dataset version.

An evaluation is a record next to the training artifacts (``evaluations/{job_id}/{evaluation_id}.json``, outside the folder
the run writes to) plus a dispatch run of kind ``model.evaluate`` that shares its id. The record is written only by this API and
binds the dataset, job, version, model run and user, so nothing a worker sends can name another evaluation. The run says how far
it is; the result is a document the worker wrote under ``evaluations/{job_id}/{evaluation_id}/``, which this API reads with a
bound and parses with core before showing any of it. Every failure text a user sees is one of a closed set.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from cvf_core.blob import keys
from cvf_core.domain.evaluation import SPLITS

# A record holds two class lists; one that does not fit is refused at start rather than cut.
MAX_RECORD_BYTES = 16 * 1024
# The newest records a listing reads (the list path; a poll reads one record).
MAX_RECORDS = 200
# A document is read with this bound plus one byte, so a blob that grew between a size check and the read cannot slip through.
MAX_DOCUMENT_BYTES = 2 * 1024 * 1024
# A worst-frame picture larger than this, or of another type, is never linked.
MAX_FRAME_BYTES = 2 * 1024 * 1024
FRAME_CONTENT_TYPE = "image/jpeg"
# An evaluation still waiting after this long is stopped: it no longer counts as active.
QUEUED_EXPIRY = timedelta(minutes=30)
# A record without a run row is a start that is still being written; after this it is a lost start.
RECORD_GRACE = timedelta(seconds=90)
# How long a listing of a job's records is reused.
LIST_CACHE_SECONDS = 3.0

_SHA256 = re.compile(r"[0-9a-f]{64}", re.ASCII)
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", re.ASCII)
_TEXT_MAX = 200

# The only failure texts a user is ever shown. The worker sends exactly these; anything else, from a worker or from the
# platform, reads as GENERIC.
GENERIC = "The evaluation could not be run."
UNREADABLE = "The evaluation result could not be read."
STOPPED = "The evaluation was stopped."
EXPIRED = "The evaluation did not start in time. Try again."
# The texts the training worker sends when it refuses an evaluation (training_worker/handlers/evaluation.py), word for word as the
# design lists them. Internal contract errors the worker meets (a missing field, a key that does not match) are reported by the worker
# as EVALUATION_FAILED, never with their own text, so nothing internal can reach the browser.
_WORKER_REASONS = (
    "This kind of model cannot be evaluated yet.",
    "The weights changed since the evaluation was requested. Open the model and try again.",
    "This split of the version has no frames to score.",
    "The source video of this version is no longer available.",
    "The model could not be evaluated.",
    "The evaluation could not be confined on the cloud worker, so it did not start.",
    "This machine cannot confine the evaluation. Evaluations of models trained on your machines need a Windows machine with the connector.",
)
_REASONS = frozenset({
    *_WORKER_REASONS,
    # Texts this API gives itself when it refuses a start.
    "The weights changed since the evaluation was requested. Open the model page and try again.",
    "This machine cannot confine the evaluation, so it did not start. Evaluations need a Windows machine with the connector.",
    "The model and this version have no class in common.",
    "This version has no frames in that split.",
    GENERIC,
})
# The stages a worker may name; any other stage is not shown.
STAGES = frozenset({"preparing", "downloading", "staging", "cutting", "predicting", "scoring", "uploading"})


def failure_reason(error: Any) -> str:
    """The user-facing reason for a failed evaluation: the worker's text only when it is one of the closed set."""
    return error if isinstance(error, str) and error in _REASONS else GENERIC


def new_evaluation_id() -> str:
    return f"ev_{uuid.uuid4().hex[:16]}"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_evaluation_id(value: Any) -> bool:
    return isinstance(value, str) and keys.EVALUATION_ID.fullmatch(value) is not None


# -- records -------------------------------------------------------------------------------------------------------


def _names(raw: Any) -> list[str] | None:
    if not isinstance(raw, list) or not 1 <= len(raw) <= 1000:
        return None
    if not all(isinstance(n, str) and 0 < len(n) <= 100 for n in raw):
        return None
    return list(raw)


def _text(raw: Any) -> str | None:
    return raw if isinstance(raw, str) and len(raw) <= _TEXT_MAX else None


def clean_record(raw: Any, job_id: str, evaluation_id: str) -> dict[str, Any] | None:
    """The record as the API wrote it, or None when it is not one (every field is checked; nothing else is kept)."""
    if not isinstance(raw, dict) or not is_evaluation_id(evaluation_id):
        return None
    try:
        created = datetime.fromisoformat(raw["createdAt"])
    except (KeyError, TypeError, ValueError):
        return None
    model = raw.get("model")
    model_classes, version_classes = _names(raw.get("modelClasses")), _names(raw.get("versionClasses"))
    if not isinstance(model, dict) or model_classes is None or version_classes is None or created.tzinfo is None:
        return None
    snapshot = {k: _text(model.get(k)) for k in ("baseModel", "family", "task", "trainedOnDataset", "trainedOnVersion")}
    image_size = model.get("imageSize")
    sha = model.get("weightsSha256")
    checks = {
        "evaluationId": raw.get("evaluationId") == evaluation_id,
        "jobId": raw.get("jobId") == job_id and _ID.fullmatch(job_id) is not None,
        "datasetId": isinstance(raw.get("datasetId"), str) and _ID.fullmatch(raw["datasetId"]) is not None,
        "versionId": isinstance(raw.get("versionId"), str) and _ID.fullmatch(raw["versionId"]) is not None,
        "modelRunId": isinstance(raw.get("modelRunId"), str) and keys.TRAINING_RUN_ID.fullmatch(raw["modelRunId"]) is not None,
        "userId": isinstance(raw.get("userId"), int) and not isinstance(raw.get("userId"), bool),
        "split": raw.get("split") in SPLITS,
        "placement": raw.get("placement") == "machine",
        "weightsOrigin": raw.get("weightsOrigin") == "machine",
        "model": all(v is not None for v in snapshot.values())
        and isinstance(image_size, int) and not isinstance(image_size, bool) and 1 <= image_size <= 16384
        and isinstance(sha, str) and _SHA256.fullmatch(sha) is not None,
    }
    if not all(checks.values()):
        return None
    return {
        "evaluationId": evaluation_id, "datasetId": raw["datasetId"], "jobId": job_id, "versionId": raw["versionId"],
        "modelRunId": raw["modelRunId"], "userId": raw["userId"], "split": raw["split"],
        "modelClasses": model_classes, "versionClasses": version_classes,
        "model": {**snapshot, "imageSize": image_size, "weightsSha256": sha},
        "placement": "machine", "weightsOrigin": "machine", "createdAt": raw["createdAt"],
    }


def write_record(blob, container: str, record: dict[str, Any]) -> None:
    body = json.dumps(record).encode("utf-8")
    if len(body) > MAX_RECORD_BYTES:
        raise ValueError("the evaluation record is too large")
    blob.upload_bytes(body, container, keys.evaluation_record_key(record["jobId"], record["evaluationId"]), "application/json")


def delete_record(blob, container: str, job_id: str, evaluation_id: str) -> None:
    try:
        blob.delete(container, keys.evaluation_record_key(job_id, evaluation_id))
    except Exception:  # noqa: BLE001 - a record that is left behind reads as a lost start
        pass


def read_record(blob, container: str, job_id: str, evaluation_id: str) -> dict[str, Any] | None:
    """One evaluation's record, or None (blocking; run in a thread). This is the whole cost of a poll: one bounded read."""
    if not is_evaluation_id(evaluation_id):
        return None
    try:
        raw = blob.download_range(container, keys.evaluation_record_key(job_id, evaluation_id), 0, MAX_RECORD_BYTES + 1)
    except FileNotFoundError:
        return None
    except ValueError:  # an id the keys refuse
        return None
    if len(raw) > MAX_RECORD_BYTES:
        return None
    try:
        return clean_record(json.loads(raw), job_id, evaluation_id)
    except ValueError:
        return None


def record_ids(blob, container: str, job_id: str, limit: int | None = MAX_RECORDS) -> list[dict[str, Any]]:
    """The listing items of a job's record blobs (``name`` and ``last_modified``), newest first.

    At most ``limit`` (MAX_RECORDS by default); ``None`` lists every record, for a deletion that must not leave any behind.
    """
    prefix = f"evaluations/{job_id}/"
    epoch = datetime.min.replace(tzinfo=timezone.utc)
    items = [
        i for i in blob.list_blobs(container, prefix)
        if i["name"].endswith(".json") and is_evaluation_id(i["name"][len(prefix):-5])
        and "/" not in i["name"][len(prefix):]
    ]
    items.sort(key=lambda i: (i.get("last_modified") or epoch, i["name"]), reverse=True)
    return items if limit is None else items[:limit]


def read_records(blob, container: str, job_id: str, limit: int | None = MAX_RECORDS) -> list[dict[str, Any]]:
    """A job's newest evaluation records, newest first (blocking; run in a thread). At most ``limit`` blobs of at most 16 KiB.

    ``limit=None`` reads them all (deletion).
    """
    prefix = f"evaluations/{job_id}/"
    records = []
    for item in record_ids(blob, container, job_id, limit):
        record = read_record(blob, container, job_id, item["name"][len(prefix):-5])
        if record is not None:
            records.append(record)
    return sorted(records, key=lambda r: (r["createdAt"], r["evaluationId"]), reverse=True)


def delete_prefix(blob, container: str, job_id: str, evaluation_id: str) -> None:
    blob.delete_prefix(container, keys.evaluation_prefix(job_id, evaluation_id))


def delete_all_for_job(blob, container: str, job_id: str) -> None:
    """Every record and prefix of a job (blocking; run in a thread)."""
    blob.delete_prefix(container, f"evaluations/{job_id}/")


def read_document(blob, container: str, job_id: str, evaluation_id: str) -> bytes | None:
    """The stored document of an evaluation, read with a bound (MAX_DOCUMENT_BYTES + 1 bytes at most), or None when missing.

    The caller refuses anything longer than MAX_DOCUMENT_BYTES; there is no separate size call that a worker could race.
    """
    try:
        return blob.download_range(container, keys.evaluation_document_key(job_id, evaluation_id), 0, MAX_DOCUMENT_BYTES + 1)
    except FileNotFoundError:
        return None


def run_outcome(run: Any) -> tuple[str, str | None]:
    """``(state, error)`` of an evaluation's dispatch run as a client may see it, from the run record alone.

    The error is always one of the closed texts, never the worker's own. Whether a completed run's document can be read is
    decided where the document is read.
    """
    state = run.state.value
    if state == "FAILED":
        return state, failure_reason(run.error)
    if state == "CANCELLED":
        return state, STOPPED
    return state, None


__all__ = [
    "EXPIRED", "FRAME_CONTENT_TYPE", "GENERIC", "LIST_CACHE_SECONDS", "MAX_DOCUMENT_BYTES", "MAX_FRAME_BYTES",
    "MAX_RECORDS", "MAX_RECORD_BYTES", "QUEUED_EXPIRY", "RECORD_GRACE", "STAGES", "STOPPED", "UNREADABLE",
    "clean_record", "delete_all_for_job", "delete_prefix", "delete_record", "failure_reason", "is_evaluation_id",
    "new_evaluation_id", "now_iso", "read_document", "read_record", "read_records", "record_ids", "run_outcome",
    "write_record",
]
