"""Findings of the quality check as data, and a decision for each one.

The check in core writes sentences (``obj3: mask is extremely small (120 px)``). This module reads them back into
``{id, objectId, code, severity, text}`` when the issues are read, so checks that already exist need no migration and core is
untouched. A sentence it does not know becomes code ``other`` with its text.

The ``id`` is made here from the frame, the object and the code. It is never parsed to act on: a decision looks the id up in the
findings of this job's own stored issues, and an id that is not there is refused.

A decision on one finding is kept in the issue's ``findingStatus`` map (finding id -> status). A frame stays pending until every
finding in it is decided, so accepting one finding cannot hide another. An issue stored before this existed has no map: each
finding then takes the status of its frame.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime
from typing import Any

PENDING = "pending"

# The sentences core writes, in the order core checks for them: (pattern, code, severity).
_OBJECT_SENTENCES: tuple[tuple[re.Pattern[str], str, str], ...] = tuple(
    (re.compile(pattern), code, severity)
    for pattern, code, severity in (
        (r"^mask file could not be read$", "mask_unreadable", "error"),
        (r"^empty mask but object is expected to be visible$", "empty_mask_expected", "error"),
        (r"^empty mask \(object not expected at this frame\)$", "empty_mask_unexpected", "warning"),
        (r"^mask is extremely small \(", "mask_too_small", "error"),
        (r"^mask covers .* of the frame \(too large\)$", "mask_too_large", "error"),
        (r"^large center jump \(", "center_jump", "error"),
        (r"^large mask area change \(", "area_change", "error"),
        (r"^no mask found but object is expected to be visible$", "mask_missing", "error"),
    )
)
_OBJECT_PREFIX = re.compile(r"^obj(\d{1,9}): (.*)$", re.DOTALL)
_FRAME_SENTENCES: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"^mask/label mismatch: "), "label_mismatch", "error"),
    (re.compile(r"^missing label file for frame "), "label_file_missing", "warning"),
)

CODES = frozenset(
    [code for _, code, _ in _OBJECT_SENTENCES] + [code for _, code, _ in _FRAME_SENTENCES] + ["other"]
)


def parse_finding(sentence: str, severity_if_unknown: str) -> tuple[int | None, str, str]:
    """Return ``(objectId, code, severity)`` for one sentence of the check."""
    text = str(sentence)
    match = _OBJECT_PREFIX.match(text)
    if match:
        rest = match.group(2)
        for pattern, code, severity in _OBJECT_SENTENCES:
            if pattern.search(rest):
                return int(match.group(1)), code, severity
        return int(match.group(1)), "other", severity_if_unknown
    for pattern, code, severity in _FRAME_SENTENCES:
        if pattern.search(text):
            return None, code, severity
    return None, "other", severity_if_unknown


def finding_id(frame_id: str, object_id: int | None, code: str, text: str = "", taken: set[str] | None = None) -> str:
    """The id of a finding, made on the server from frame, object and code.

    Two findings of the same frame, object and code (only possible for ``other``) are told apart by a short hash of the text.
    """
    base = f"{frame_id}.{'f' if object_id is None else object_id}.{code}"
    if code == "other":
        base += "." + hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).hexdigest()[:8]
    candidate, n = base, 1
    while taken is not None and candidate in taken:
        n += 1
        candidate = f"{base}.{n}"
    if taken is not None:
        taken.add(candidate)
    return candidate


def findings_of(issue: dict[str, Any]) -> list[dict[str, Any]]:
    """The findings of one stored issue, with their status: ``{id, objectId, code, severity, text, status}``."""
    frame_id = str(issue.get("frameId"))
    frame_status = issue.get("status", PENDING)
    decided: dict[str, str] = issue.get("findingStatus") or {}
    taken: set[str] = set()
    found: list[dict[str, Any]] = []
    for sentences, severity in ((issue.get("errors") or [], "error"), (issue.get("warnings") or [], "warning")):
        for sentence in sentences:
            text = str(sentence)
            object_id, code, parsed_severity = parse_finding(text, severity)
            fid = finding_id(frame_id, object_id, code, text, taken)
            found.append(
                {
                    "id": fid,
                    "objectId": object_id,
                    "code": code,
                    # A sentence in the errors list is an error whatever its wording; a known warning stays a warning.
                    "severity": severity if code == "other" else parsed_severity,
                    "text": text,
                    "status": decided.get(fid) or frame_status,
                }
            )
    return found


def with_findings(issue: dict[str, Any]) -> dict[str, Any]:
    """A copy of the issue for the reader: the findings added, the bookkeeping map left out."""
    view = {k: v for k, v in issue.items() if k != "findingStatus"}
    view["findings"] = findings_of(issue)
    return view


def settle(issue: dict[str, Any], last_action: str) -> None:
    """Set the frame's status from its findings: pending until every finding is decided.

    An ignored frame stays ignored (ignoring is the whole frame's decision).
    """
    if issue.get("status") == "ignored":
        return
    found = findings_of(issue)
    if found and any(f["status"] == PENDING for f in found):
        issue["status"] = PENDING
    else:
        issue["status"] = last_action


def decide(issue: dict[str, Any], ids: set[str], action: str) -> None:
    """Record ``action`` for the findings ``ids`` of this issue (every id must be one of its findings)."""
    current = {f["id"]: f["status"] for f in findings_of(issue)}
    current.update({fid: action for fid in ids})
    issue["findingStatus"] = current
    settle(issue, action)


def undecide(issue: dict[str, Any], ids: set[str]) -> None:
    """Take the decision back on the findings ``ids``: they are pending again, and so is the frame."""
    current = {f["id"]: f["status"] for f in findings_of(issue)}
    current.update({fid: PENDING for fid in ids})
    issue["findingStatus"] = current
    issue["status"] = PENDING


def set_frame_status(issue: dict[str, Any], status: str) -> None:
    """A decision on the whole frame: every finding follows it, so the map is not needed."""
    issue.pop("findingStatus", None)
    issue["status"] = status


def _later(a: str | None, b: str | None) -> bool:
    """True when ``a`` is later than ``b``; a time that cannot be read counts as later (fail closed: the decision is dropped)."""
    try:
        return datetime.fromisoformat(str(a)) > datetime.fromisoformat(str(b))
    except (TypeError, ValueError):
        return True


def carry_over(previous: list[dict[str, Any]], fresh: list[dict[str, Any]], retracked: set[int] | None = None) -> list[dict[str, Any]]:
    """Keep the reviewer's decisions across a new check.

    A finding keeps its decision when frame, object and code are the same as before (its id), unless its object was tracked
    again since the last check. A frame the reviewer ignored stays ignored while it is flagged again. A frame is pending until
    every finding in it is decided.
    """
    retracked = retracked or set()
    before = {str(i.get("frameId")): i for i in previous}
    carried: list[dict[str, Any]] = []
    for issue in fresh:
        old = before.get(str(issue.get("frameId")))
        issue = {k: v for k, v in issue.items() if k != "findingStatus"}
        if old is None or (old.get("status", PENDING) == PENDING and not old.get("findingStatus")):
            carried.append({**issue, "status": PENDING})
            continue
        old_status = {f["id"]: f for f in findings_of(old)}
        new_found = findings_of({**issue, "status": PENDING})
        if not new_found:
            carried.append({**issue, "status": old.get("status", PENDING)})
            continue
        objects_now = {f["objectId"] for f in new_found if f["objectId"] is not None}
        if old.get("status") == "ignored" and not (retracked & objects_now) and all(f["id"] in old_status for f in new_found):
            carried.append({**issue, "status": "ignored"})
            continue
        statuses: dict[str, str] = {}
        last = "accepted"
        for f in new_found:
            was = old_status.get(f["id"])
            if was is None or was["status"] in (PENDING, "ignored") or was["objectId"] in retracked:
                continue
            statuses[f["id"]] = was["status"]
            last = was["status"]
        out = {**issue, "status": PENDING}
        if statuses:
            out["findingStatus"] = {f["id"]: statuses.get(f["id"], PENDING) for f in new_found}
            settle(out, last)
        carried.append(out)
    return carried


def retracked_objects(objects: list[Any], checked_at: str | None) -> set[int]:
    """Objects tracked again after the last check (their old findings no longer describe them).

    Fails closed: when the last check has no readable time (an old record), or an object's tracked time cannot be read, the
    object counts as tracked again and its old decisions are dropped.
    """
    return {
        o.object_id for o in objects
        if getattr(o, "tracked_at", None) and (not checked_at or _later(o.tracked_at, checked_at))
    }
