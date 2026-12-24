"""What a user may see of a job's events.

The terminal tells a user what their own work is doing, at a high level: a step was reached, how far it
is, how long it has taken and how long is left, a warning, a result, or a failure with a plain reason.
It never shows the platform: no path, storage key, image or host name, hardware name, exit code,
exception or module name.

Every event passes this gate, whoever sent it (a worker, or the API itself), when it is published and
again when old events are read back:

* The catalogue is keyed by ``(scope, event)``. An event that is not in it has no text; it is dropped
  unless its data moves a progress bar or a status (those keep flowing).
* The line is written here from the event's name and its numbers. What the sender wrote in ``message``
  is not shown.
* Only a short list of data fields is kept, and any text among them is redacted as a second layer.
* A line carries no label for where it came from; ``scope`` stays on the event only for routing.
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable

# -- redaction (second layer) ---------------------------------------------------------------

_HIDDEN = "[hidden]"
_REDACTIONS = (
    re.compile(r"(?i)\b(?:https?|wss?|ftp|redis|rediss|amqp|postgres(?:ql)?|file)://\S+"),
    re.compile(r"(?i)\b[A-Za-z]:[\\/][^\s'\"]*"),                       # C:\dir\file
    re.compile(r"\\\\[^\s'\"]+"),                                       # \\server\share
    re.compile(r"(?<![\w.])(?:\.{1,2})?/(?:[\w.@%+~-]+/)+[\w.@%+~-]*"),   # /var/lib/x, ./a/b
    re.compile(r"(?<![\w/])/[\w.@%+~-]{2,}"),                            # /tmp, /data
    re.compile(r"(?i)\b[\w.-]+\.(?:azurecr|blob\.core\.windows|queue\.core\.windows|table\.core\.windows|redis\.cache\.windows|azurewebsites|azurecontainerapps)\.[\w.]+"),
    re.compile(r"\b(?:[a-z0-9][\w-]*/)+[\w.-]+:[\w.-]+\b"),             # registry/org/image:tag
    re.compile(r"\b[a-z][\w-]*(?:\.[a-z][\w-]*){2,}\b"),                # host names, dotted module names
    re.compile(r"\b[A-Za-z_]\w*(?:Error|Exception|Exit)\b"),            # ValueError, KeyboardInterrupt-like
    re.compile(r"\bFile \"[^\"]*\", line \d+[^\n]*"),
    re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b"),               # IPv4
)
_TRACEBACK = re.compile(r"Traceback \(most recent call last\)|\n\s+at \S+\(")


def redact(text: str, *, limit: int = 300) -> str:
    """The text with anything that names the platform replaced; a traceback is dropped whole."""
    if _TRACEBACK.search(text):
        return ""
    for pattern in _REDACTIONS:
        text = pattern.sub(_HIDDEN, text)
    return " ".join(text.split())[:limit]


# -- plain wording ---------------------------------------------------------------------------

_SUBJECT = {
    "tracking": "Tracking",
    "reanchor": "Re-anchoring",
    "quality": "Quality check",
    "training": "Training",
    "job": "The job",
    "upload": "The upload",
}

# One fixed sentence per failure category (the categories are core's ``ERROR_CATEGORIES``).
CATEGORY_SENTENCES = {
    "worker_crash": "The process stopped unexpectedly.",
    "worker_timeout": "It took too long and was stopped.",
    "blob_error": "Your files could not be read or saved right now. Try again shortly.",
    "table_error": "Your job's details could not be read or saved right now. Try again shortly.",
    "video_error": "The video could not be read.",
    "model_error": "The model could not be loaded.",
    "invalid_request": "The request was not valid.",
    "storage_full": "There was not enough storage space.",
    "cancelled": "It was cancelled.",
    "unknown": "Something went wrong. Try again.",
}

_STAGE_WORDS = {
    "queued": "waiting to start",
    "downloading": "fetching the video",
    "staging": "preparing the data",
    "preparing": "preparing the data",
    "tracking": "tracking",
    "quality": "checking quality",
    "training": "training",
    "publishing": "saving the results",
    "finalizing": "saving the results",
}


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) and abs(number) < 1e9 else None


def _duration(seconds: Any) -> str | None:
    value = _number(seconds)
    if value is None or value < 0:
        return None
    total = int(round(value))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def _count(value: Any) -> str | None:
    number = _number(value)
    return None if number is None else f"{int(number):,}"


def _failure(scope: str, event: str, data: dict[str, Any], default_subject: str | None = None) -> str:
    subject = _SUBJECT.get(event.split(".", 1)[0], _SUBJECT.get(scope, "The job")) if default_subject is None else default_subject
    category = data.get("errorCategory")
    if not isinstance(category, str):
        return ""   # no stable reason: the outcome is already on the card, so no line rather than a vague one
    sentence = CATEGORY_SENTENCES.get(category if isinstance(category, str) else "", CATEGORY_SENTENCES["unknown"])
    stage = _STAGE_WORDS.get(str(data.get("stage") or ""))
    where = f" (while {stage})" if stage else ""
    return f"{subject} failed{where}. {sentence}"


def _progress(subject: str):
    def render(scope: str, event: str, data: dict[str, Any]) -> str:
        parts: list[str] = []
        percent = _number(data.get("percent"))
        epoch, epochs = _count(data.get("epoch")), _count(data.get("epochsTotal"))
        frame, frames = _count(data.get("currentFrame")), _count(data.get("totalFrames"))
        if epoch and epochs:
            parts.append(f"epoch {epoch} of {epochs}")
        elif frame and frames:
            parts.append(f"{frame} of {frames} frames")
        head = f"{subject}: {round(percent)}%" if percent is not None else f"{subject} in progress"
        if parts:
            head += f" ({parts[0]})"
        tail = []
        elapsed, eta = _duration(data.get("elapsedSeconds")), _duration(data.get("etaSeconds"))
        if elapsed:
            tail.append(f"{elapsed} elapsed")
        if eta:
            tail.append(f"about {eta} left")
        return head + (", " + ", ".join(tail) if tail else "") + "."

    return render


def _fixed(text: str):
    return lambda scope, event, data: text


def _tracking_started(scope: str, event: str, data: dict[str, Any]) -> str:
    frames = _count(data.get("totalFrames"))
    return f"Tracking started: {frames} frames." if frames else "Tracking started."


def _tracking_done(scope: str, event: str, data: dict[str, Any]) -> str:
    # The worker sends this when the annotations are made, before they are saved: it is not the end of the run.
    count = _count(data.get("annotationCount"))
    return f"Annotations ready: {count}." if count else "Annotations ready."


def _quality_done(scope: str, event: str, data: dict[str, Any]) -> str:
    flagged, total = _count(data.get("quality_flaggedFrames")), _count(data.get("quality_totalFrames"))
    if flagged is not None and total is not None:
        return f"Quality check finished: {flagged} of {total} frames flagged."
    return "Quality check finished."


def _total(value: Any) -> int:
    number = _number(value)
    return 0 if number is None else int(number)


def _outlines_line(data: dict[str, Any]) -> str | None:
    masks = _count(data.get("maskCount"))
    if masks is None:
        return None
    fill, upright = _count(data.get("boxFillPercent")), _count(data.get("uprightFillPercent"))
    if fill is not None and upright is not None:
        return f"Rotated boxes made from {masks} masks; the objects fill {fill}% of their box on average ({upright}% of an upright box)."
    if "boxFillPercent" in data or "uprightFillPercent" in data:
        return f"Rotated boxes made from {masks} masks."
    match = _count(data.get("maskMatchPercent"))
    if match is None:
        return f"Outlines made from {masks} masks."
    return f"Outlines made from {masks} masks; they match the masks at {match}% on average."


def _mask_parts_line(data: dict[str, Any]) -> str | None:
    specked, multi = _total(data.get("masksSpecked")), _total(data.get("masksMultiPart"))
    halves = []
    if specked > 0:
        halves.append("1 mask had specks removed" if specked == 1 else f"{specked:,} masks had specks removed")
    if multi > 0:
        # After the first half has named the masks, the second one does not repeat the word.
        subject = f"{multi:,}" if halves else "1 mask" if multi == 1 else f"{multi:,} masks"
        halves.append(f"{subject} was in several pieces and was joined" if multi == 1
                      else f"{subject} were in several pieces and were joined")
    return "; ".join(halves) + "." if halves else None


# The key that counts the frames left out for a reason -> the words for it, in the order they are listed.
_LEFT_OUT_REASONS = (
    ("leftOutBoxWithoutOutline", "a corrected box has no matching outline"),
    ("leftOutMissingMask", "the number of masks and boxes differs"),
    ("leftOutUnusableMask", "a mask could not be traced to an outline"),
    ("leftOutOtherReason", "of another reason"),
)


def _left_out_line(data: dict[str, Any]) -> str | None:
    total = _total(data.get("framesLeftOut"))
    reasons = [(words, _total(data.get(key))) for key, words in _LEFT_OUT_REASONS]
    reasons = [(words, count) for words, count in reasons if count > 0]
    if total <= 0 or not reasons:
        return None
    frames = "1 frame" if total == 1 else f"{total:,} frames"
    if len(reasons) == 1:
        return f"{frames} left out because {reasons[0][0]}."
    return f"{frames} left out: " + ", ".join(f"{count:,} because {words}" for words, count in reasons) + "."


# The sentences about how the training data was prepared; each is written when its numbers are there.
_PREPARATION_LINES = (_outlines_line, _mask_parts_line, _left_out_line)


def _prepared(scope: str, event: str, data: dict[str, Any]) -> str:
    lines = [line for line in (render(data) for render in _PREPARATION_LINES) if line]
    if lines:
        return " ".join(lines)
    frames = _count(data.get("frames"))
    return f"Training data is ready: {frames} labelled frames." if frames else "Training data is ready."


def _training_done(scope: str, event: str, data: dict[str, Any]) -> str:
    state = str(data.get("trainingStatus") or data.get("status") or "").lower()
    if state in ("cancelled", "canceled", "stopped"):
        return "Training was stopped."
    return "Training finished."


def _retargeted(scope: str, event: str, data: dict[str, Any]) -> str:
    return "Moved to the cloud." if data.get("placementMachineId") == "" else "Moved to your computer."


def _rejected(scope: str, event: str, data: dict[str, Any]) -> str:
    return "The video was not accepted."


Renderer = Callable[[str, str, dict[str, Any]], str]

# (scope, event) -> the wording. A line a user may see exists only here.
_CATALOGUE: dict[tuple[str, str], Renderer] = {
    ("job", "job.failed"): lambda s, e, d: _failure(s, e, d),
    ("job", "job.stopped"): _fixed("The job was stopped."),
    ("tracking", "job.failed"): lambda s, e, d: _failure(s, e, d),
    ("tracking", "job.stopped"): _fixed("The job was stopped."),
    ("tracking", "tracking.started"): _tracking_started,
    ("tracking", "tracking.video_downloading"): _fixed("Fetching the video…"),
    ("tracking", "tracking.video_downloaded"): _fixed("Video ready."),
    ("tracking", "tracking.model_loaded"): _fixed("Tracking model ready."),
    ("tracking", "tracking.annotating"): _fixed("Generating annotations…"),
    ("tracking", "tracking.saved"): _fixed("Results saved."),
    ("tracking", "tracking.progress"): _progress("Tracking"),
    ("tracking", "tracking.frame_skipped"): _fixed("Some frames were skipped."),
    ("tracking", "tracking.completed"): _tracking_done,
    ("tracking", "tracking.failed"): lambda s, e, d: _failure(s, e, d),
    ("tracking", "tracking.retargeted"): _retargeted,
    ("reanchor", "reanchor.started"): _fixed("Re-anchoring started."),
    ("reanchor", "reanchor.completed"): _fixed("Re-anchoring finished."),
    ("reanchor", "reanchor.failed"): lambda s, e, d: _failure(s, e, d),
    ("quality", "quality.started"): _fixed("Quality check started."),
    ("quality", "quality.progress"): _progress("Quality check"),
    ("quality", "quality.completed"): _quality_done,
    ("quality", "quality.failed"): lambda s, e, d: _failure(s, e, d),
    ("training", "training.started"): _fixed("Training started."),
    ("training", "training.prepared"): _prepared,
    ("training", "training.progress"): _progress("Training"),
    ("training", "training.completed"): _training_done,
    ("training", "training.failed"): lambda s, e, d: _failure(s, e, d),
    ("upload", "upload.ready"): _fixed("Video ready."),
    ("upload", "upload.rejected"): _rejected,
}

# Data a client may receive. Text values are redacted; ``exitCode`` and the like are not on the list.
_NUMBER_KEYS = frozenset({
    "percent", "currentFrame", "totalFrames", "framesPerSecond", "etaSeconds", "elapsedSeconds", "queuePosition",
    "epoch", "epochsTotal", "frames", "annotationCount", "quality_totalFrames", "quality_goodFrames", "quality_flaggedFrames",
    "maskCount", "maskMatchPercent", "boxFillPercent", "uprightFillPercent", "masksSpecked", "masksMultiPart", "framesLeftOut",
    *(key for key, _ in _LEFT_OUT_REASONS),
})
_TEXT_KEYS = frozenset({
    "status", "stage", "errorCategory", "trainingStatus", "placementMachineId", "runId", "uploadId", "uploadStatus",
    "qualityStatus",
})
_WORD = re.compile(r"[A-Za-z_]{1,30}")
_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_NAME = re.compile(r"[a-z_]+(?:\.[a-z_]+)?")
# Without a line of its own, an event stays only when it moves a bar, a status or a place.
_STATE_KEYS = ("status", "stage", "percent", "trainingStatus", "placementMachineId")
_NOTE_LIMIT = 300
_TEXT_LIMIT = 80


def _clean_data(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for key, value in raw.items():
        if key in _NUMBER_KEYS:
            number = _number(value)
            if number is not None:
                out[key] = value
        elif key in _TEXT_KEYS and isinstance(value, str):
            if key == "errorCategory":
                ok = value in CATEGORY_SENTENCES
            elif key in ("runId", "uploadId"):
                ok = bool(_ID.fullmatch(value))
            elif key == "placementMachineId":
                ok = value == "" or bool(_ID.fullmatch(value))
            else:
                ok = bool(_WORD.fullmatch(value))
            if ok:
                out[key] = value
    return out


def _is_known_rejection(message: str) -> bool:
    try:
        from occiplab_api.services.video_upload_service import REASONS
    except Exception:  # noqa: BLE001 - a missing import must not break the stream
        return False
    return message in REASONS.values()


def for_user(event: dict[str, Any]) -> dict[str, Any] | None:
    """:func:`_for_user` that never raises: an event it cannot make safe is dropped."""
    try:
        return _for_user(event)
    except Exception:  # noqa: BLE001 - one odd event must not fail a batch or a stream
        return None


def _for_user(event: dict[str, Any]) -> dict[str, Any] | None:
    """The user's view of one event, or ``None`` when nothing of it is for a user.

    Idempotent: the view of a view is the same view, so it is safe to apply at publish and on read.
    """
    scope = str(event.get("scope") or "job")
    name = str(event.get("event") or "")
    data = _clean_data(event.get("data"))
    render = _CATALOGUE.get((scope, name))
    out = dict(event)
    out["data"] = data
    ts = str(event.get("ts") or "")
    out["ts"] = ts if len(ts) <= 40 else ""
    if not _NAME.fullmatch(name):
        out["event"] = name = "event.unknown"
    if render is not None:
        message = render(scope, name, data)
        if event.get("type") == "status":
            message = ""   # a status event moves the card; the line for the outcome comes from its log event
            if name == "tracking.completed":
                message = "Tracking finished."   # the run's one ended event, published after the results are saved
        if name == "upload.rejected":
            raw = str(event.get("message") or "")
            message = raw if _is_known_rejection(raw) else message
        out["message"] = message
        if name.endswith(".failed") and out.get("level") != "error":
            out["level"] = "error"
        return out
    if any(data.get(key) not in (None, "") for key in _STATE_KEYS):
        out["message"] = ""   # not a line: it only moves a bar or a status
        return out
    return None


__all__ = ["CATEGORY_SENTENCES", "for_user", "redact"]
