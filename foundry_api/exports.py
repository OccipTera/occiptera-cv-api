"""Dataset exports: a run that turns a published version into a zip in one of the usual formats.

An export is a record next to the training artifacts (``exports/{job_id}/{export_id}.json``) plus a run of kind
``dataset.export`` that shares its id. The record says which version and format; the run says how far it is and, when
done, where the zip is. Exports never touch the version.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

FORMATS = ("yolo", "coco", "voc", "masks")


def export_record_key(job_id: str, export_id: str) -> str:
    return f"exports/{job_id}/{export_id}.json"


def export_zip_key(job_id: str, export_id: str) -> str:
    return f"exports/{job_id}/{export_id}.zip"


def new_export_id() -> str:
    return f"exp_{uuid.uuid4().hex[:16]}"


def write_record(blob, container: str, record: dict[str, Any]) -> None:
    blob.upload_bytes(json.dumps(record).encode("utf-8"), container, export_record_key(record["jobId"], record["exportId"]), "application/json")


def read_records(blob, container: str, job_id: str) -> list[dict[str, Any]]:
    """Every export record of a job (blocking; run in a thread)."""
    records = []
    for item in blob.list_blobs(container, f"exports/{job_id}/"):
        if not item["name"].endswith(".json"):
            continue
        try:
            records.append(json.loads(blob.download_bytes(container, item["name"])))
        except (FileNotFoundError, ValueError):
            continue
    return records


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
