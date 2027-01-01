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
    assert for_user(event("tracking.failed", errorCategory="made up /srv/x"))["message"] == ""   # no stable category, no line


def test_free_text_in_data_is_redacted():
    shown = for_user(event("training.prepared", scope="training", frames=12, note="see /srv/data/a.txt"))
    assert shown["message"] == "Training data is ready: 12 labelled frames." and "note" not in shown["data"]
    assert for_user(event("training.prepared", scope="training"))["message"] == "Training data is ready."
    assert redact("Traceback (most recent call last):\n  File \"x.py\", line 1") == ""


def test_the_view_of_a_view_is_the_same_view():
    once = for_user(event("tracking.progress", percent=10, elapsedSeconds=5))
    assert for_user(once) == once


def test_a_notification_style_ended_event_still_passes():
    shown = for_user(event("tracking.completed", scope="tracking", etype="status", status="COMPLETED", annotationCount=42))
    assert shown["data"]["status"] == "COMPLETED" and shown["message"] == "Tracking finished."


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


def test_odd_numbers_text_and_names_cannot_break_or_leak():
    for bad in (float("nan"), float("inf"), 10**400, 1e308):
        assert for_user(event("tracking.progress", percent=bad, etaSeconds=bad, elapsedSeconds=bad)) is not None
    shown = for_user(event("tracking.progress", percent=3, stage="10.0.0.5:6379", status="cvf-redis.internal", runId="/srv/x"))
    assert shown["data"] == {"percent": 3}
    shown = for_user(event("/var/lib/x/secret.mp4 failed", etype="progress", percent=3))
    assert shown["event"] == "event.unknown" and shown["message"] == ""
    assert for_user(dict(event("tracking.started"), ts="x" * 5000))["ts"] == ""


def test_status_events_move_the_card_without_a_line_and_a_stopped_run_is_not_finished():
    done = for_user(event("tracking.failed", etype="status", status="FAILED", errorCategory="unknown"))
    assert done["message"] == "" and done["data"]["status"] == "FAILED"
    assert for_user(event("training.completed", scope="training", trainingStatus="cancelled"))["message"] == "Training was stopped."
    assert for_user(event("training.completed", scope="training", trainingStatus="completed"))["message"] == "Training finished."
    assert for_user(event("job.started", message="Using video file: /srv/x.mp4")) is None


def test_the_workers_early_completed_line_is_not_called_finished_and_the_ended_event_is():
    early = for_user(event("tracking.completed", annotationCount=1410))
    assert early["message"] == "Annotations ready: 1,410."
    ended = for_user(event("tracking.completed", etype="status", status="COMPLETED"))
    assert ended["message"] == "Tracking finished."


def _published(events):
    async def go():
        backend = InMemoryStreams()
        pub = EventPublisher(backend)
        for e in events:
            await pub.publish(1, e)
        rows = await backend.range_after(job_events_key("cvf:", "J"), "0-0", 100)
        return [json.loads(r[1]["d"]) for r in rows]
    return asyncio.run(go())


def _tick(percent, attempt="a1", name="tracking.progress", etype="progress", **extra):
    e = event(name, etype=etype, percent=percent, **extra)
    e["attemptId"] = attempt
    return e


def test_the_percent_of_one_attempt_never_goes_down_whoever_sent_it():
    got = _published([_tick(16), _tick(13), _tick(56), _tick(60), _tick(57), _tick(91), _tick(87),
                      _tick(80, name="tracking.saved", etype="log")])
    assert [e["data"]["percent"] for e in got if e["type"] == "progress"] == [16, 56, 60, 91]
    assert "percent" not in got[-1]["data"] and got[-1]["message"] == "Results saved."


def test_a_new_attempt_starts_again_and_a_finished_run_is_forgotten():
    got = _published([_tick(80, "a1"), _tick(5, "a2"), _tick(100, name="tracking.completed", etype="status", status="COMPLETED"),
                      _tick(95, "a2")])
    assert [e["data"]["percent"] for e in got] == [80, 5, 100, 95]


def test_history_read_drops_a_lower_percent_written_before_the_fix():
    from occiplab_api.api.v1.realtime import _repeats_previous
    seen: dict = {}
    lines = [_tick(34), _tick(90), _tick(35), _tick(88)]
    kept = [e["data"]["percent"] for e in lines if not _repeats_previous(for_user(e), seen)]
    assert kept == [34, 90]


def test_an_event_without_an_attempt_does_not_reset_the_mark():
    got = _published([_tick(90), _tick(88, attempt="", name="tracking.saved", etype="log"), _tick(89)])
    assert [e["data"].get("percent") for e in got if e["type"] == "progress"] == [90]


# The data the training worker sends with each line about preparing a segmentation run.
OUTLINES = {"maskCount": 1284, "maskMatchPercent": 97}
MASK_PARTS = {"masksSpecked": 12, "masksMultiPart": 31}
LEFT_OUT = {"framesLeftOut": 6, "leftOutBoxWithoutOutline": 6}


def prepared(**data):
    return for_user(event("training.prepared", scope="training", message="worker text /srv/x", **data))


def test_the_segmentation_summary_is_written_from_its_numbers():
    assert [prepared(**data)["message"] for data in (OUTLINES, MASK_PARTS, LEFT_OUT)] == [
        "Outlines made from 1,284 masks; they match the masks at 97% on average.",
        "12 masks had specks removed; 31 were in several pieces and were joined.",
        "6 frames left out because a corrected box has no matching outline.",
    ]
    assert prepared(**OUTLINES)["data"] == OUTLINES and prepared(**LEFT_OUT)["data"] == LEFT_OUT
    assert prepared(maskCount=3)["message"] == "Outlines made from 3 masks."
    assert prepared(maskCount=0)["message"] == "Outlines made from 0 masks."


def test_the_part_and_left_out_lines_in_their_other_forms():
    for data, line in (
        ({"masksSpecked": 1, "masksMultiPart": 0}, "1 mask had specks removed."),
        ({"masksSpecked": 0, "masksMultiPart": 1}, "1 mask was in several pieces and was joined."),
        ({"masksSpecked": 0, "masksMultiPart": 3100}, "3,100 masks were in several pieces and were joined."),
        ({"masksSpecked": 1, "masksMultiPart": 1}, "1 mask had specks removed; 1 was in several pieces and was joined."),
        ({"framesLeftOut": 1, "leftOutOtherReason": 1}, "1 frame left out because of another reason."),
        (
            {"framesLeftOut": 1214, "leftOutOtherReason": 9, "leftOutUnusableMask": 3, "leftOutMissingMask": 2,
             "leftOutBoxWithoutOutline": 1200},
            "1,214 frames left out: 1,200 because a corrected box has no matching outline, "
            "2 because the number of masks and boxes differs, 3 because a mask could not be traced to an outline, "
            "9 because of another reason.",
        ),
    ):
        assert prepared(**data)["message"] == line


def test_text_in_the_summary_keys_is_never_shown():
    keys = [*OUTLINES, *MASK_PARTS, *LEFT_OUT, "leftOutMissingMask", "leftOutUnusableMask", "leftOutOtherReason"]
    for value in ("/srv/x", True, None, float("nan"), float("inf"), 10**400, ["x"]):
        shown = prepared(**{key: value for key in keys}, note="/srv/x")
        assert shown["message"] == "Training data is ready." and shown["data"] == {}
    assert prepared(maskCount=5, maskMatchPercent="/srv/x")["message"] == "Outlines made from 5 masks."
    assert prepared(framesLeftOut=6, leftOutBoxWithoutOutline="/srv/x")["message"] == "Training data is ready."


def test_the_summary_lines_are_the_same_when_stored_and_read_again():
    streams = InMemoryStreams()
    publisher = EventPublisher(streams)

    async def run():
        for data in (OUTLINES, MASK_PARTS, LEFT_OUT, {"frames": 412}):
            await publisher.publish(1, event("training.prepared", scope="training", message="worker text", **data))
        return await streams.range_before(job_events_key("cvf:", "J"), None, 10)

    stored = [json.loads(fields["d"]) for _, fields in asyncio.run(run())]
    assert [line["message"] for line in stored] == [
        "Outlines made from 1,284 masks; they match the masks at 97% on average.",
        "12 masks had specks removed; 31 were in several pieces and were joined.",
        "6 frames left out because a corrected box has no matching outline.",
        "Training data is ready: 412 labelled frames.",
    ]
    assert [for_user(line) for line in stored] == stored


def test_the_rotated_box_summary_is_written_from_its_numbers():
    data = {"maskCount": 6537, "boxFillPercent": 87, "uprightFillPercent": 85}
    assert prepared(**data)["message"] == (
        "Rotated boxes made from 6,537 masks; the objects fill 87% of their box on average (85% of an upright box)."
    )
    assert prepared(maskCount=5, boxFillPercent="/srv/x", uprightFillPercent=3)["message"] == "Rotated boxes made from 5 masks."
