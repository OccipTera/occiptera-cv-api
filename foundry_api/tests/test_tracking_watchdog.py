"""Regression tests for the tracking job watchdog (API side).

Background: multi-object tracking jobs kept dying with "Tracking container
timed out" while single-object jobs ran fine. The API enforced a fixed 330s
wall-clock deadline in ``_run_tracking_job`` — a budget that has nothing to
do with video length or object count, so healthy long multi-object runs were
killed. The replacement is a progress-based watchdog: fail only on genuine
stalls (silence) or an absolute safety cap, and publish a live frames/s +
ETA on the job log.

``sam2`` and ``torch`` are not installed in the local dev environment, so
these tests parse the API sources with the stdlib ``ast`` module and assert
the watchdog constructs — no torch import, no GPU required.
"""

import ast
from pathlib import Path

API_DIR = Path(__file__).resolve().parents[1]
TRACKING_ROUTES = API_DIR / "routes" / "tracking.py"
# The run watchdog + live speed/ETA curation moved from the (now thin) route
# module into the tracking service during the Azure Table migration.
TRACKING_SERVICE = API_DIR / "services" / "tracking_service.py"


def _parse(path):
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _find_function(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    return None


def test_no_fixed_wall_clock_deadline_in_tracking_routes():
    """The old ``deadline = ... + 330.0`` cap killed healthy long runs.

    A progress-based watchdog may keep a stall timeout (silence) and an
    absolute safety cap, but there must be no fixed total-run deadline.
    """
    source = TRACKING_ROUTES.read_text(encoding="utf-8")
    assert "Tracking container timed out" not in source, (
        "the fixed 'Tracking container timed out' deadline must be removed"
    )
    assert "+ 330.0" not in source, (
        "the fixed 330s wall-clock deadline must be removed"
    )


def test_tracking_routes_have_progress_watchdog():
    """The replacement must be a stall-based watchdog, not no guard at all.

    A hung worker (crashed container, OOM-killed process that left the
    result file unwritten) must still be detected: silence for a stall
    timeout, or an absolute safety cap.
    """
    source = TRACKING_SERVICE.read_text(encoding="utf-8")
    assert "STALL_TIMEOUT" in source, (
        "tracking_service.py must define a STALL_TIMEOUT — fail the job only "
        "when the worker stops producing log output"
    )
    assert "ABSOLUTE_TIMEOUT" in source, (
        "tracking_service.py must define an ABSOLUTE_TIMEOUT safety cap"
    )
    assert "last_progress_at" in source, (
        "the watchdog must track the last time worker log output arrived"
    )


def test_tracking_routes_publish_live_speed_and_eta():
    """The client's run card shows a live frames/s + ETA.

    Once the worker has a smoothed rate, its progress metadata carries
    frames_per_second and eta_seconds, and the event sink forwards them to the
    live stream as framesPerSecond / etaSeconds.
    """
    from common_logging.worker_log import WorkerEventMapper
    from workers.events import legacy_sink

    mapper = WorkerEventMapper()
    mapper.process("Video: 100 frames, 640x360 at 30 FPS")
    mapper.process("Frame 10: 1 objects", ts=100.0)
    mapper.process("Frame 20: 1 objects", ts=101.0)  # 10 frames in 1 s
    meta = mapper.progress_metadata()
    assert meta["frames_per_second"] > 0 and meta["eta_seconds"] >= 0

    sent = []
    legacy_sink(sent.append, "tracking")("info", "tracking.progress", "Progress", None, 1, meta)
    data = sent[0]["data"]
    assert data["framesPerSecond"] == meta["frames_per_second"]
    assert data["etaSeconds"] == meta["eta_seconds"]
    assert sent[0]["type"] == "progress"


def test_tracking_job_model_carries_transient_fps():
    """TrackingJob.frames_per_second is in-memory only.

    It must be a dataclass field (so live runs can carry it) but must NOT
    be persisted — to_dict/from_dict must not reference it, so a restart
    never restores a stale rate.
    """
    models_file = API_DIR / "models.py"
    source = models_file.read_text(encoding="utf-8")
    assert "frames_per_second" in source, (
        "models.py TrackingJob must declare a frames_per_second field"
    )
    tree = _parse(models_file)
    job = _find_function(tree, "to_dict")
    assert job is not None
    to_dict_src = ast.get_source_segment(source, job) or ""
    assert "frames_per_second" not in to_dict_src, (
        "frames_per_second is a transient live-run metric and must not be "
        "persisted by to_dict"
    )
