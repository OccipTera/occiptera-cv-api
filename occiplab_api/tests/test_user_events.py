"""What a user may see of a job's events: a closed catalogue, wording written here, no platform detail."""

import asyncio
import json

from occiplab_api.realtime.hub import _frame
from occiplab_api.realtime.publisher import EventPublisher, job_events_key
from occiplab_api.realtime.streams import InMemoryStreams
from occiplab_api.realtime.user_events import CATEGORY_SENTENCES, for_user, redact

LEAKS = [
    "/srv/data/videos/abc/clip.mp4", "C:\\work\\frames\\0001.png", "\\\\files\\share\\x", "https://cvfstore.blob.core.windows.net/v/a.mp4",
    "myregistry.azurecr.io/occiplab/tracking:1.2.3", "node-7.internal.example.com", "10.0.4.17:6379", "ValueError", "KeyError",
    "cvf_core.worker.job_io", "NVIDIA GeForce RTX 4090",
]


def event(name, scope="tracking", message="raw text", level="info", etype="log", **data):
    return {"jobId": "J", "type": etype, "scope": scope, "event": name, "level": level, "message": message, "data": data}


def test_a_line_is_written_by_the_gate_and_the_senders_text_is_not_shown():
    for leak in LEAKS:
        shown = for_user(event("tracking.started", message=f"Failed at {leak}"))
        assert shown["message"] == "Tracking started."
        assert leak not in json.dumps(shown)


def test_an_event_outside_the_catalogue_is_dropped_or_only_moves_a_bar():
    assert for_user(event("worker.output", message="Dataset: /out/x")) is None
    assert for_user(event("training.output", scope="training", message="line")) is None
    assert for_user(event("tracking.whatever", etype="progress", percent=40))["message"] == ""
    # The same event name in another scope is not the same entry.
    assert for_user(event("training.started", scope="tracking")) is None


def test_data_keeps_known_numbers_and_drops_everything_else():
    shown = for_user(event("training.progress", scope="training", percent=40, epoch=2, epochsTotal=5, elapsedSeconds=125,
                           etaSeconds=190, modelPath="models/u1/abc/best.pt", error="boom /srv/x", exitCode=137, host="node-7"))
    assert set(shown["data"]) == {"percent", "epoch", "epochsTotal", "elapsedSeconds", "etaSeconds"}
    assert shown["message"] == "Training: 40% (epoch 2 of 5), 2m 05s elapsed, about 3m 10s left."


def test_progress_shows_frames_elapsed_and_time_left():
    shown = for_user(event("tracking.progress", percent=50, currentFrame=500, totalFrames=1000, elapsedSeconds=61, etaSeconds=59))
    assert shown["message"] == "Tracking: 50% (500 of 1,000 frames), 1m 01s elapsed, about 59s left."


def test_a_failure_is_one_fixed_sentence_per_category_with_the_stage():
    for category, sentence in CATEGORY_SENTENCES.items():
        shown = for_user(event("tracking.failed", message="Traceback ... /srv/x", level="warning", errorCategory=category, stage="downloading"))
        assert shown["message"] == f"Tracking failed (while fetching the video). {sentence}"
        assert shown["level"] == "error"
    assert for_user(event("tracking.failed", errorCategory="made up /srv/x"))["message"].endswith(CATEGORY_SENTENCES["unknown"])


def test_free_text_in_data_is_redacted():
    shown = for_user(event("training.prepared", scope="training", note="2 frames left out; see /srv/data/a.txt at https://x.example.com/y"))
    assert "/srv" not in shown["message"] and "example.com" not in shown["message"]
    assert for_user(event("training.prepared", scope="training"))["message"] == "Training data is ready."
    assert redact("Traceback (most recent call last):\n  File \"x.py\", line 1") == ""


def test_the_view_of_a_view_is_the_same_view():
    once = for_user(event("tracking.progress", percent=10, elapsedSeconds=5))
    assert for_user(once) == once


def test_a_notification_style_ended_event_still_passes():
    shown = for_user(event("tracking.completed", scope="tracking", etype="status", status="COMPLETED", annotationCount=42))
    assert shown["data"]["status"] == "COMPLETED" and shown["message"] == "Tracking finished: 42 annotations."


def test_no_line_names_where_it_came_from():
    for name, scope in (("tracking.started", "tracking"), ("training.started", "training"), ("quality.started", "quality")):
        message = for_user(event(name, scope=scope))["message"].lower()
        assert not any(word in message for word in ("api", "worker", "[tracking]", "[training]"))


def test_publishing_applies_the_gate_and_reading_old_lines_does_too():
    async def go():
        backend = InMemoryStreams()
        pub = EventPublisher(backend)
        assert await pub.publish(1, event("worker.output", message="Dataset: /out/job1")) is None
        assert await pub.publish(1, event("tracking.failed", message="Error: boom in /srv/app", errorCategory="worker_crash")) is not None
        rows = await backend.range_after(job_events_key("cvf:", "J"), "0-0", 10)
        assert [json.loads(r[1]["d"])["message"] for r in rows] == ["Tracking failed. The process stopped unexpectedly."]

        # A line written before the gate existed, straight into the stream.
        old = {"jobId": "J", "type": "log", "scope": "tracking", "level": "info", "event": "worker.output", "message": "Dataset: /out/job1", "data": {}}
        legacy = dict(old, event="tracking.started", message="Worker process starting at /srv/app", data={"exitCode": 1})
        assert _frame("1-1", {"d": json.dumps(old)}) == ""
        frame = _frame("1-2", {"d": json.dumps(legacy)})
        assert "/srv" not in frame and "Tracking started." in frame and "exitCode" not in frame

    asyncio.run(go())


def test_the_card_stream_is_not_touched_by_the_gate():
    card = {"jobId": "J", "status": "RUNNING", "percent": 5.0, "scope": "tracking"}
    assert '"percent":5.0' in _frame("1-3", {"d": json.dumps(card)})
