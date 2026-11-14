"""The names the API gives its own job events (pure mapping, no app, no event loop)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[2]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from foundry_api.services import tracking_service as trs  # noqa: E402


# -- catalogue event-name mapping (pure) ------------------------------------

@pytest.mark.parametrize(
    "level,message,extra,want",
    [
        ("info", "Using video file: a.mp4", {}, "job.started"),
        ("info", "Queued tracking worker with model 'base_plus'", {}, "job.started"),
        ("success", "Tracking completed successfully.", {}, "job.completed"),
        ("error", "Tracking failed: boom", {}, "job.failed"),
        ("warning", "Tracking job was manually stopped.", {}, "job.stopped"),
        ("info", "x", {"quality_check_started": True}, "quality.started"),
        ("info", "x", {"quality": {"status": "completed"}}, "quality.completed"),
        ("warn", "Quality check complete: 3 of 10 frame(s) need attention.", {}, "quality.completed"),
        ("error", "Quality check failed: boom", {}, "quality.failed"),
    ],
)
def test_tracking_event_name_mapping(level, message, extra, want):
    assert trs._event_name(level, message, extra) == want
