"""Names made from a video's file name, for jobs and datasets."""

from __future__ import annotations

import os
import re

MAX_NAME = 80
_GUID_STEM = re.compile(r"^[0-9a-f]{32}$", re.IGNORECASE)


def clean_name(raw: str | None) -> str:
    """Trim, collapse runs of whitespace, and cut to the longest allowed name."""
    return " ".join((raw or "").split())[:MAX_NAME]


def name_from_file(file_name: str | None) -> str | None:
    """A readable name from an uploaded file's name (``street_cars.mp4`` becomes ``street cars``).

    ``None`` when there is nothing readable: no name, or only a generated id (a 32-character hex stem).
    """
    stem = os.path.splitext(os.path.basename((file_name or "").replace("\\", "/")))[0].strip()
    if not stem or _GUID_STEM.match(stem):
        return None
    return clean_name(stem.replace("_", " ")) or None
