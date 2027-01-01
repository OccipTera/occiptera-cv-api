"""QualityService: dataset quality-check runs + reviewer issue actions.

The QC review state (summary + issues) lives in the ``jobreannotation`` table
(one row per job) — this replaces the in-memory ``quality_results`` dict and
the ``job.reannotation`` field on the job row. The "fall back to persisted
state after a restart" special cases disappear because the table *is* the
state.

The dataset-dir review files (``review/exclusions.json``) are NOT migrated —
they are hot-path artifacts consumed by the QC worker in the same filesystem
. They stay on disk, accessed here.

Per-frame checks (CPU-only, no GPU / SAM2 dependencies):

* Empty mask            — a mask file that contains no pixels at all.
* Extremely small mask  — fewer than 200 foreground pixels.
* Mask too large        — covers more than 70% of the frame (likely a leak).
* Large center jump     — the mask center moves by more than 35% of the frame
                          diagonal from the previous frame (lost the object).
* Large area change     — the mask area changes by more than 60% vs. previous.
* Missing expected mask — an object is expected to be visible (it is between
                          its seed frame and end frame) but has no mask here.
* Mask/label mismatch   — the number of non-empty masks does not match the
                          number of YOLO label lines for that frame.

Expected visibility is derived per frame from each object's ``start_frame``
(the frame where it was seeded) and optional ``end_frame``.

Can also be run standalone for debugging:

    python -m occiplab_api.services.quality_service <request.json> <result.json>

where ``request.json`` is ``{"dataset_dir": "...", "objects": [ ... ]}``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cvf_core.blob import keys
from cvf_core.domain.quality_check import (  # noqa: F401 - re-exported for callers and tests
    _build_objects_meta,
    _check_frame,
    _count_label_lines,
    _group_masks_by_frame,
    _is_expected_visible,
    _read_mask,
    _rebuild_frame_label_from_masks,
    apply_exclusions_to_disk,
    perform_quality_check,
)
from cvf_core.queue.messages import JobKind
from cvf_core.settings.tunables import get_tunables
from occiplab_api.activity import publish_run_end
from occiplab_api.application.job_lock import JobBusy, job_write_lock
from occiplab_api.config.container import Container
from occiplab_api.draft_state import TrackState, parse_state
from occiplab_api.services import quality_findings as findings
from occiplab_api.services.tracking_service import ACTIVE_JOB_STATUSES
from occiplab_api.storage import entities

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# --- Thresholds (tunable) -------------------------------------------------
MIN_MASK_PIXELS = get_tunables().qc_min_mask_pixels          # masks smaller than this are suspect
MAX_MASK_AREA_RATIO = get_tunables().qc_max_mask_area_ratio     # a single mask covering >70% of the frame
CENTER_JUMP_RATIO = get_tunables().qc_center_jump_ratio       # center moving >35% of the diagonal is a jump
AREA_CHANGE_RATIO = get_tunables().qc_area_change_ratio       # >60% area change between frames is a jump


# --- Pure check helpers (CPU-only, no container) --------------------------


class _QualityRunListener:
    """Adapts RunService lifecycle hooks to QualityService."""

    def __init__(self, service: "QualityService") -> None:
        self._service = service

    async def on_completed(self, run) -> None:
        await self._service._on_run_completed(run)

    async def on_failed(self, run) -> None:
        await self._service._on_run_failed(run)

    async def on_cancelled(self, run) -> None:
        await self._service._on_run_cancelled(run)


class QualityService:
    def __init__(self, container: Container) -> None:
        self._c = container
        self._jobs = container.services["job"]
        self._dataset = container.services["dataset"]
        self._objects = container.services["objects"]
        # Outcome of each finished run, picked up by a caller waiting for it.
        self._outcomes: dict[str, Any] = {}

    # -- accessors ----------------------------------------------------------

    @property
    def _reannotation_repo(self):
        if self._c.reannotation_repo is None:
            raise RuntimeError("reannotation repository is not configured")
        return self._c.reannotation_repo

    @property
    def _blob(self):
        if self._c.blob_client is None:
            raise RuntimeError("blob client is not configured")
        return self._c.blob_client

    def _job_lock(self, job_id: str, wait_seconds: float = 5.0):
        """The job's write lock: a reviewer's decisions are read, changed and written under it, so two at once both stay."""
        return job_write_lock(self._c.blob_client, get_tunables().job_requests_container, job_id, wait_seconds=wait_seconds)

    # -- formatting / persistence ------------------------------------------

    def format_issues(self, result: dict[str, Any]) -> list[dict[str, Any]]:
        """Return the flagged frames (at least one error), sorted by frame id."""
        issues: list[dict[str, Any]] = []
        for frame_idx, entry in (result.get("results") or {}).items():
            if not entry.get("errors"):
                continue
            frame_id = entry.get("frame_name") or f"{int(frame_idx):06d}"
            issues.append(
                {
                    "frameId": frame_id,
                    "fileName": entry.get("filename", f"{frame_id}.jpg"),
                    "errors": entry.get("errors", []),
                    "warnings": entry.get("warnings", []),
                    "status": "pending",
                }
            )
        issues.sort(key=lambda issue: issue["frameId"])
        return issues

    async def persist_reannotation(
        self, job_id: str, summary: dict[str, Any] | None, issues: list[dict[str, Any]],
        run_id: str | None = None,
    ) -> None:
        """Write the QC review state to the ``jobreannotation`` table.

        Also keeps the job's persisted ``steps`` in sync with the outcome: a
        clean pass records the ``reannotate`` step; open issues drop it.

        ``run_id`` names the quality-check run these results belong to, so a caller following
        that run can tell when its results are readable (the run is marked COMPLETED a moment
        before they are stored). Later edits by a reviewer keep the id already stored.
        """
        if not job_id or any(part in job_id for part in ("/", "\\", "..")):
            raise ValueError("Invalid job id for quality-check persistence")
        blob_client = self._c.blob_client
        if blob_client is None:
            raise RuntimeError("Blob storage is not configured for quality-check persistence")

        issues_blob_key = keys.dataset_key(job_id, "review/quality-check.json")
        issues_payload = json.dumps(
            issues, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        await asyncio.to_thread(
            blob_client.upload_bytes,
            issues_payload,
            self._c.settings.blob.dataset_container,
            issues_blob_key,
            "application/json; charset=utf-8",
        )
        reannotation: dict[str, Any] = {
            "issues": [],
            "summary": summary,
            "updatedAt": _now_iso(),
        }
        entity = entities.reannotation_to_entity(job_id, reannotation)
        if run_id is None:
            previous = await asyncio.to_thread(self._reannotation_repo.get, job_id)
            run_id = (previous or {}).get("runId")
        entity["runId"] = run_id or ""
        entity["issuesBlobKey"] = issues_blob_key
        entity["issueCount"] = len(issues)
        await asyncio.to_thread(self._reannotation_repo.upsert, entity)
        # Write-through invalidation: drop the cached read after
        # the table write succeeds. Failure is tolerated — the TTL is the
        # backstop and the table is authoritative.
        await self._c.cache.delete(self.reannotation_cache_key(job_id))
        await self._refresh_summary(job_id)

    async def _refresh_summary(self, job_id: str) -> None:
        """The quality check, the reviewer's decisions and overrides all end here: the job's step may have moved."""
        summaries = self._c.services.get("job_summary")
        if summaries is not None:
            await summaries.refresh(job_id)

    @staticmethod
    def reannotation_cache_key(job_id: str) -> str:
        return f"job:reannotation:{job_id}"

    async def get_reannotation(self, job_id: str) -> dict[str, Any] | None:
        """Return the persisted QC state for a job (``None`` if never checked).

        Read-through the Stage 2 cache: this is the hot QC read
        (polled by the Track & fix UI), so a warm hit avoids a table round
        trip. Only non-``None`` values are cached; a never-checked job is a
        cheap single-row 404 on the table.
        """
        key = self.reannotation_cache_key(job_id)
        cached = await self._c.cache.get_json(key)
        if cached is not None:
            return cached
        entity = await asyncio.to_thread(self._reannotation_repo.get, job_id)
        if entity is None:
            return None
        value = entities.reannotation_from_entity(entity)
        if entity.get("runId"):
            value["runId"] = entity["runId"]
        issues_blob_key = entity.get("issuesBlobKey")
        if issues_blob_key is not None:
            expected_key = keys.dataset_key(job_id, "review/quality-check.json")
            if issues_blob_key != expected_key:
                raise RuntimeError("Quality-check issue reference is invalid")
            blob_client = self._c.blob_client
            if blob_client is None:
                raise RuntimeError("Blob storage is not configured for quality-check reads")
            try:
                payload = await asyncio.to_thread(
                    blob_client.download_bytes,
                    self._c.settings.blob.dataset_container,
                    expected_key,
                )
                issues = json.loads(payload)
            except FileNotFoundError as exc:
                raise RuntimeError(
                    "Persisted quality-check issues are missing from Blob Storage"
                ) from exc
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise RuntimeError(
                    "Persisted quality-check issue document is invalid"
                ) from exc
            if not isinstance(issues, list):
                raise RuntimeError("Persisted quality-check issue document must contain a list")
            value["issues"] = issues
        await self._c.cache.set_json(key, value, self._c.settings.cache.default_ttl_seconds)
        return value

    # -- run ----------------------------------------------------------------

    async def start_quality_check(self, job_id: str, user_id: int | None = None):
        """Queue a quality check for the media worker. Returns the run.

        Raises ``LookupError`` when the job has no dataset yet and
        ``RuntimeError("running")`` when a check is already queued or running.
        """
        runs = self._c.services.get("runs")
        if runs is None:
            raise RuntimeError("dispatch")
        active = ("QUEUED", "RETRYING", "STARTING", "RUNNING", "FINALIZING", "CANCELLING")
        for run in await runs.list_for_job(job_id):
            if run.kind is JobKind.QUALITY_RUN and run.state.value in active:
                raise RuntimeError("running")
        # Only objects with results are checked, and not while a run is still building them: a stopped or failed run leaves
        # nothing worth checking unless other objects were tracked before it.
        tracked = await self._jobs.get_job(job_id)
        if tracked is not None and (tracked.draft or tracked.status in ACTIVE_JOB_STATUSES):
            raise RuntimeError("incomplete")
        if not any(parse_state(o.track_state) in (TrackState.TRACKED, TrackState.STALE) for o in await self._objects.list(job_id)):
            raise RuntimeError("incomplete")
        container = self._c.settings.blob.dataset_container
        has_dataset = await asyncio.to_thread(
            self._blob.list_blobs, container, keys.dataset_prefix(job_id)
        )
        if not has_dataset:
            raise LookupError(f"No annotated dataset found for job {job_id}. Run tracking first.")
        if user_id is None:
            job = await self._jobs.get_job(job_id)
            user_id = job.user_id if job is not None else 0
        objects_payload = [obj.to_dict() for obj in await self._objects.list(job_id)]
        return await runs.start_run(
            job_id, JobKind.QUALITY_RUN, user_id or 0,
            {"job_id": job_id, "dataset_container": container, "objects": objects_payload},
        )

    async def run_quality_check(self, job_id: str) -> dict[str, Any]:
        """Queue a check, wait for the worker and return ``{summary, issues}``.

        For callers that need the answer in one request (the legacy route and the
        automatic check after tracking). New code starts a run and follows it.
        """
        run = await self.start_quality_check(job_id)
        deadline = time.monotonic() + get_tunables().qc_wait_timeout_seconds
        while run.attempt_id not in self._outcomes:
            if time.monotonic() >= deadline:
                raise RuntimeError("timeout")
            await asyncio.sleep(0.25)
        outcome = self._outcomes.pop(run.attempt_id)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def _summary(self, result: dict[str, Any]) -> dict[str, Any]:
        return {
            "totalFrames": result.get("total", 0),
            "goodFrames": result.get("good", 0),
            "flaggedFrames": result.get("bad", 0),
            "checkedAt": _now_iso(),
        }

    # -- worker results -------------------------------------------------------------

    def register_run_listener(self) -> None:
        runs = self._c.services.get("runs")
        if runs is not None:
            runs.add_listener(JobKind.QUALITY_RUN, _QualityRunListener(self))

    async def _on_run_completed(self, run) -> None:
        """Read the worker's result, store the issues, then wake any waiting caller."""
        key = run.result.get("resultKey")
        container = self._c.settings.blob.dataset_container
        try:
            payload = await asyncio.to_thread(self._blob.download_bytes, container, key)
            result = json.loads(payload)
            issues = self.format_issues(result)
            summary = self._summary(result)
            # A reviewer's decision may hold the lock for a moment: wait for it rather than call a finished check failed.
            for attempt in range(3):
                try:
                    async with self._job_lock(run.job_id, wait_seconds=20.0):
                        previous = await self.get_reannotation(run.job_id)
                        retracked = findings.retracked_objects(
                            await self._objects.list(run.job_id), ((previous or {}).get("summary") or {}).get("checkedAt")
                        )
                        issues = carry_over_decisions((previous or {}).get("issues") or [], issues, retracked)
                        await self.persist_reannotation(run.job_id, summary, issues, run_id=run.attempt_id)
                    break
                except JobBusy:
                    if attempt == 2:
                        raise
        except Exception:  # noqa: BLE001 - tell the waiting caller, never crash the worker API
            logger.exception("Could not store the quality-check result of %s/%s", run.job_id, run.attempt_id)
            self._outcomes[run.attempt_id] = RuntimeError("failed")
            await self._publish_end(run)
            return
        finally:
            if key:
                try:
                    await asyncio.to_thread(self._blob.delete_prefix, container, key)
                except Exception:  # noqa: BLE001 - a stale scratch blob is harmless
                    logger.debug("Could not remove %s", key, exc_info=True)
        self._outcomes[run.attempt_id] = {"summary": summary, "issues": issues}
        await self._publish_end(run)

    async def _on_run_failed(self, run) -> None:
        logger.error("Quality check %s/%s failed: %s", run.job_id, run.attempt_id, run.error)
        self._outcomes[run.attempt_id] = RuntimeError("failed")
        await self._publish_end(run)

    async def _on_run_cancelled(self, run) -> None:
        self._outcomes[run.attempt_id] = RuntimeError("failed")
        await self._publish_end(run)

    async def _publish_end(self, run) -> None:
        """The ONE ended event for a quality-check run (Q30): scope "quality",
        event ``quality.<status>`` of type status, so open pages update."""
        job = await self._jobs.get_job(run.job_id)
        user_id = job.user_id if job is not None and job.user_id else None
        await publish_run_end(self._c.events, user_id, run.job_id, run)

    # -- issue actions (flag-only exclusions) -------------------------------

    def _load_exclusions(self, dataset_dir: Path) -> dict[str, Any]:
        review_dir = dataset_dir / "review"
        review_dir.mkdir(exist_ok=True)
        exclusions_path = review_dir / "exclusions.json"
        try:
            exclusions = (
                json.loads(exclusions_path.read_text(encoding="utf-8"))
                if exclusions_path.is_file()
                else {}
            )
        except (json.JSONDecodeError, OSError) as exc:
            raise RuntimeError(f"Could not read review exclusions: {exc}") from exc
        if not isinstance(exclusions, dict):
            raise RuntimeError("Review exclusions file has an invalid format.")
        exclusions.setdefault("ignoredFrames", [])
        exclusions.setdefault("notVisible", {})
        if not isinstance(exclusions["ignoredFrames"], list) or not isinstance(
            exclusions["notVisible"], dict
        ):
            raise RuntimeError("Review exclusions file has an invalid format.")
        return exclusions

    def _save_exclusions(self, dataset_dir: Path, exclusions: dict[str, Any]) -> None:
        review_dir = dataset_dir / "review"
        review_dir.mkdir(exist_ok=True)
        try:
            (review_dir / "exclusions.json").write_text(
                json.dumps(exclusions, indent=2), encoding="utf-8"
            )
        except OSError as exc:
            raise RuntimeError(f"Could not save review exclusions: {exc}") from exc

    def apply_frame_actions(
        self, dataset_dir: Path, actions: list[tuple[str, str, int | None]]
    ) -> None:
        """Record reviewer exclusions for one or more frames (flag-only)."""
        if not actions:
            return
        exclusions = self._load_exclusions(dataset_dir)
        ignored_set = {int(v) for v in exclusions["ignoredFrames"] if str(v).isdigit()}

        for frame_id, action, object_id in actions:
            if not frame_id.isdigit():
                raise ValueError("Frame id must be numeric.")
            frame = int(frame_id)
            if action == "ignored":
                ignored_set.add(frame)
                exclusions["notVisible"].pop(str(frame), None)
            else:  # not_visible
                if object_id is None:
                    raise ValueError("An object id is required for the not-visible action.")
                frame_objects = {
                    int(v)
                    for v in exclusions["notVisible"].get(str(frame), [])
                    if str(v).isdigit()
                }
                frame_objects.add(object_id)
                exclusions["notVisible"][str(frame)] = sorted(frame_objects)

        exclusions["ignoredFrames"] = sorted(ignored_set)
        self._save_exclusions(dataset_dir, exclusions)

    def restore_frame_actions(
        self, dataset_dir: Path, actions: list[tuple[str, str, int | None]]
    ) -> None:
        """Remove reviewer exclusions for one or more frames (flag-only)."""
        if not actions:
            return
        exclusions = self._load_exclusions(dataset_dir)
        ignored_set = {int(v) for v in exclusions["ignoredFrames"] if str(v).isdigit()}

        for frame_id, _action, object_id in actions:
            if not frame_id.isdigit():
                raise ValueError("Frame id must be numeric.")
            frame = int(frame_id)
            ignored_set.discard(frame)
            if object_id is not None:
                frame_objects = {
                    int(v)
                    for v in exclusions["notVisible"].get(str(frame), [])
                    if str(v).isdigit()
                }
                frame_objects.discard(object_id)
                if frame_objects:
                    exclusions["notVisible"][str(frame)] = sorted(frame_objects)
                else:
                    exclusions["notVisible"].pop(str(frame), None)

        exclusions["ignoredFrames"] = sorted(ignored_set)
        self._save_exclusions(dataset_dir, exclusions)

    # -- reviewer issue actions (endpoint orchestration) -------------------
    #
    # The quality-check routes' issue-action commands, moved here from the
    # route layer: load the persisted issue list, synthesize a missing issue
    # for a frame the reviewer is excluding, resolve the dataset, apply the
    # flag-only exclusion to disk, publish, and persist the updated list.

    VALID_ISSUE_ACTIONS = ("accepted", "reannotated", "not_visible", "ignored")

    async def _resolve_dataset_dir_or_raise(self, job_id: str) -> Path:
        dataset_dir = self._dataset.find_dataset_dir(job_id)
        if dataset_dir is None or not dataset_dir.is_dir():
            raise LookupError("Annotated dataset not found for this job.")
        return dataset_dir

    async def _known_object_ids(self, job_id: str, dataset_dir: Path) -> list[int]:
        """The job's object ids: the objects table first, falling back to the
        dataset's objects manifest for legacy jobs without table rows."""
        table_objects = await self._objects.list(job_id)
        if table_objects:
            return [obj.object_id for obj in table_objects]
        return [
            int(obj["object_id"])
            for obj in self._dataset.load_objects(dataset_dir)
            if "object_id" in obj
        ]

    @staticmethod
    def _frame_in_dataset(dataset_dir: Path, frame_id: str) -> bool:
        """True when the dataset holds this frame (its preview, its label file or a mask)."""
        if not frame_id.isdigit():
            return False
        return (
            (dataset_dir / "previews" / f"{frame_id}.jpg").is_file()
            or (dataset_dir / "labels" / f"{frame_id}.txt").is_file()
            or any((dataset_dir / "masks").glob(f"{frame_id}_obj*.png"))
        )

    @staticmethod
    def _frame_status_after(issue: dict[str, Any], action: str) -> str:
        """The status a whole-frame action leaves: marking an object not visible does not undo an ignored frame."""
        if action == "not_visible" and issue.get("status") == "ignored":
            return "ignored"
        return action

    async def apply_issue_actions_bulk(
        self, job_id: str, action: str, frame_ids: list[str], object_id: int | None = None,
        finding_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Apply a review action to many frames, or to single findings, in one call.

        Returns ``{"status", "applied", "skipped"}``; ``applied`` holds the frame ids, or the finding ids when
        ``finding_ids`` is given. Raises ``ValueError`` for invalid input and ``LookupError`` when nothing can be applied
        (an unknown finding id refuses the whole call before anything is written).
        """
        if action not in self.VALID_ISSUE_ACTIONS:
            raise ValueError(f"Unsupported action: {action}")
        if finding_ids is not None and frame_ids:
            raise ValueError("Send frameIds or findingIds, not both.")
        frame_ids = [str(f).strip() for f in frame_ids if str(f).strip()]
        finding_ids = None if finding_ids is None else [str(f).strip() for f in finding_ids if str(f).strip()]
        if finding_ids is None and not frame_ids:
            raise ValueError("frameIds must not be empty.")
        if finding_ids is not None and not finding_ids:
            raise ValueError("findingIds must not be empty.")

        async with self._job_lock(job_id):
            entry = await self.get_reannotation(job_id)
            issues = [dict(item) for item in ((entry.get("issues") or []) if entry else [])]
            summary = entry.get("summary") if entry else None
            if finding_ids is not None:
                applied = await self._apply_to_findings(job_id, issues, action, finding_ids, object_id)
                await self.persist_reannotation(job_id, summary, issues)
                return {"status": action, "applied": applied, "skipped": []}

            issues_by_frame = {item["frameId"]: item for item in issues}

            dataset_dir: Path | None = None
            if action in {"not_visible", "ignored"}:
                # Nothing is written for a frame the dataset does not have or an object the job does not have.
                dataset_dir = await self._resolve_dataset_dir_or_raise(job_id)
                if action == "not_visible":
                    if object_id is None:
                        raise ValueError("objectId is required for the not-visible action.")
                    if object_id not in await self._known_object_ids(job_id, dataset_dir):
                        raise ValueError(f"Object {object_id} is not part of this dataset.")
                unknown = [
                    f for f in frame_ids
                    if f not in issues_by_frame and not await asyncio.to_thread(self._frame_in_dataset, dataset_dir, f)
                ]
                if unknown:
                    raise LookupError(f"Frame(s) not found: {', '.join(unknown)}")
                for frame_id in frame_ids:
                    if frame_id not in issues_by_frame:
                        issue = {
                            "frameId": frame_id,
                            "fileName": f"{frame_id}.jpg",
                            "errors": [],
                            "warnings": [],
                            "status": "pending",
                        }
                        issues.append(issue)
                        issues_by_frame[frame_id] = issue
                issues.sort(key=lambda item: item["frameId"])
                skipped: list[str] = []
                applied_ids = list(frame_ids)
            else:
                skipped = [frame_id for frame_id in frame_ids if frame_id not in issues_by_frame]
                applied_ids = [frame_id for frame_id in frame_ids if frame_id in issues_by_frame]
                if not applied_ids:
                    missing = ", ".join(frame_ids)
                    raise LookupError(f"Issue(s) not found: {missing}")

            if dataset_dir is not None and applied_ids:
                await asyncio.to_thread(
                    self.apply_frame_actions, dataset_dir, [(frame_id, action, object_id) for frame_id in applied_ids]
                )
                await asyncio.to_thread(self._dataset.publish_dataset, job_id, dataset_dir)

            for frame_id in applied_ids:
                issue = issues_by_frame[frame_id]
                findings.set_frame_status(issue, self._frame_status_after(issue, action))
            await self.persist_reannotation(job_id, summary, issues)
            return {"status": action, "applied": applied_ids, "skipped": skipped}

    @staticmethod
    def _resolve_findings(issues: list[dict[str, Any]], finding_ids: list[str]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """Each finding id as ``(issue, finding)``, looked up only in this job's own issues; an unknown id is a 404."""
        index: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        for issue in issues:
            for found in findings.findings_of(issue):
                index[found["id"]] = (issue, found)
        unknown = [fid for fid in finding_ids if fid not in index]
        if unknown:
            raise LookupError("Finding not found")
        return [index[fid] for fid in dict.fromkeys(finding_ids)]

    async def _apply_to_findings(
        self, job_id: str, issues: list[dict[str, Any]], action: str, finding_ids: list[str], object_id: int | None
    ) -> list[str]:
        resolved = self._resolve_findings(issues, finding_ids)
        if action in {"ignored", "not_visible"}:
            dataset_dir = await self._resolve_dataset_dir_or_raise(job_id)
            known = await self._known_object_ids(job_id, dataset_dir)
            actions: list[tuple[str, str, int | None]] = []
            for issue, found in resolved:
                target = found["objectId"] if found["objectId"] is not None else object_id
                if action == "not_visible":
                    if target is None:
                        raise ValueError("objectId is required for the not-visible action.")
                    if target not in known:
                        raise ValueError(f"Object {target} is not part of this dataset.")
                    actions.append((issue["frameId"], action, target))
                else:
                    actions.append((issue["frameId"], action, None))
            await asyncio.to_thread(self.apply_frame_actions, dataset_dir, list(dict.fromkeys(actions)))
            await asyncio.to_thread(self._dataset.publish_dataset, job_id, dataset_dir)
        if action == "ignored":
            # Ignoring leaves out the whole frame, whichever finding it was asked on.
            for issue, _ in resolved:
                findings.set_frame_status(issue, "ignored")
        else:
            by_issue: dict[int, tuple[dict[str, Any], set[str]]] = {}
            for issue, found in resolved:
                by_issue.setdefault(id(issue), (issue, set()))[1].add(found["id"])
            for issue, ids in by_issue.values():
                findings.decide(issue, ids, action)
        return [found["id"] for _, found in resolved]

    async def restore_issue_actions(
        self, job_id: str, frame_ids: list[str], object_id: int | None = None,
        finding_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Restore reviewer exclusions for one or more frames, or decisions on single findings (back to pending).

        Returns ``{"status", "restored", "skipped"}``. Raises ``ValueError``
        for invalid input and ``LookupError`` when no issue can be restored.
        Undoing a finding of an ignored frame restores the whole frame (ignoring is never per finding).
        """
        if finding_ids is not None and frame_ids:
            raise ValueError("Send frameIds or findingIds, not both.")
        frame_ids = [str(f).strip() for f in frame_ids if str(f).strip()]
        finding_ids = None if finding_ids is None else [str(f).strip() for f in finding_ids if str(f).strip()]
        if finding_ids is None and not frame_ids:
            raise ValueError("frameIds must not be empty.")
        if finding_ids is not None and not finding_ids:
            raise ValueError("findingIds must not be empty.")

        async with self._job_lock(job_id):
            entry = await self.get_reannotation(job_id)
            issues = [dict(item) for item in ((entry.get("issues") or []) if entry else [])]
            summary = entry.get("summary") if entry else None
            issues_by_frame = {item["frameId"]: item for item in issues}

            if finding_ids is not None:
                resolved = self._resolve_findings(issues, finding_ids)
                dataset_dir = await self._resolve_dataset_dir_or_raise(job_id)
                actions: list[tuple[str, str, int | None]] = []
                for issue, found in resolved:
                    if issue.get("status") == "ignored":
                        actions.append((issue["frameId"], "restore", None))
                    elif found["status"] == "not_visible" and found["objectId"] is not None:
                        actions.append((issue["frameId"], "restore", found["objectId"]))
                await asyncio.to_thread(self.restore_frame_actions, dataset_dir, list(dict.fromkeys(actions)))
                await asyncio.to_thread(self._dataset.publish_dataset, job_id, dataset_dir)
                by_issue: dict[int, tuple[dict[str, Any], set[str]]] = {}
                for issue, found in resolved:
                    by_issue.setdefault(id(issue), (issue, set()))[1].add(found["id"])
                for issue, ids in by_issue.values():
                    if issue.get("status") == "ignored":
                        findings.set_frame_status(issue, "pending")
                    else:
                        findings.undecide(issue, ids)
                await self.persist_reannotation(job_id, summary, issues)
                return {"status": "pending", "restored": [found["id"] for _, found in resolved], "skipped": []}

            # Frames not in the issue list are skipped (stale).
            restored_ids = [fid for fid in frame_ids if fid in issues_by_frame]
            skipped = [fid for fid in frame_ids if fid not in issues_by_frame]

            if not restored_ids:
                missing = ", ".join(frame_ids)
                raise LookupError(f"Issue(s) not found: {missing}")

            dataset_dir = await self._resolve_dataset_dir_or_raise(job_id)
            await asyncio.to_thread(
                self.restore_frame_actions, dataset_dir, [(fid, "restore", object_id) for fid in restored_ids]
            )
            await asyncio.to_thread(self._dataset.publish_dataset, job_id, dataset_dir)

            for fid in restored_ids:
                findings.set_frame_status(issues_by_frame[fid], "pending")
            await self.persist_reannotation(job_id, summary, issues)
            return {"status": "pending", "restored": restored_ids, "skipped": skipped}

    async def clear_quality(self, job_id: str) -> None:
        """Forget the quality check of a job: it is back to "not checked yet" (the state right after tracking, before a check)."""
        async with self._job_lock(job_id, wait_seconds=30.0):
            await self._clear_quality_locked(job_id)

    async def _clear_quality_locked(self, job_id: str) -> None:
        await asyncio.to_thread(self._reannotation_repo.delete, job_id)
        await self._c.cache.delete(self.reannotation_cache_key(job_id))
        await self._refresh_summary(job_id)

    async def reset_quality_check(self, job_id: str) -> dict[str, Any]:
        """Clear the reviewer's exclusions and the check itself: the job is back to "quality check required"."""
        async with self._job_lock(job_id, wait_seconds=30.0):
            dataset_dir = await self._resolve_dataset_dir_or_raise(job_id)

            # Delete the exclusions file.
            exclusions_path = dataset_dir / "review" / "exclusions.json"
            if exclusions_path.is_file():
                exclusions_path.unlink()
            await asyncio.to_thread(
                self._dataset.publish_dataset, job_id, dataset_dir, delete_paths=("review/exclusions.json",)
            )
            await self._clear_quality_locked(job_id)
        return {"jobId": job_id, "reset": True}


def carry_over_decisions(
    previous: list[dict[str, Any]], fresh: list[dict[str, Any]], retracked: set[int] | None = None
) -> list[dict[str, Any]]:
    """Keep the reviewer's decisions across a new check (see ``quality_findings.carry_over``).

    A finding keeps its decision when frame, object and code are the same; decisions on objects that were tracked again are
    dropped. A frame is decided only when every finding in it is.
    """
    return findings.carry_over(previous, fresh, retracked)


__all__ = ["QualityService", "carry_over_decisions", "perform_quality_check", "apply_exclusions_to_disk"]

