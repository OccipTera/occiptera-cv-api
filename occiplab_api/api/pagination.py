"""Opaque page cursors shared by the list endpoints.

A cursor is a small base64 JSON document the client hands back unchanged. Today it
holds a page number; callers must not read it, so it can change later.
"""

from __future__ import annotations

import base64
import json

from fastapi import HTTPException


def encode_cursor(page: int) -> str:
    return base64.urlsafe_b64encode(json.dumps({"p": page}).encode()).decode()


def decode_cursor(cursor: str | None) -> int:
    """The page a cursor points at (1 for none). A malformed cursor is the caller's error (400)."""
    if not cursor:
        return 1
    try:
        page = int(json.loads(base64.urlsafe_b64decode(cursor.encode()))["p"])
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="Invalid cursor.") from exc
    if page < 1:
        raise HTTPException(status_code=400, detail="Invalid cursor.")
    return page
