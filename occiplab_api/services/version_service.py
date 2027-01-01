"""VersionService: publish the draft as a frozen dataset version, and list, read and delete versions.

A version is immutable (design contract section 5): the files are written once under their own prefix in the version
container, and the row only moves ``queued`` to ``publishing`` to ``ready`` (or ``failed``). Training and export read versions, never the
draft, so editing or re-tracking afterwards cannot change what a model or an export came from.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, List

from cvf_core.blob import keys
from cvf_core.domain.version_build import NothingToPublish, build_version
from cvf_core.settings.tunables import get_tunables
from occiplab_api.application.job_lock import JobBusy, job_write_lock
from occiplab_api.background import spawn
from occiplab_api.config.container import Container
from occiplab_api.draft_state import Blocker, PublishFacts, parse_state, publish_blockers
from occiplab_api.storage import entities

logger = logging.getLogger(__name__)

_CLASS_NAMES_CACHE = 2048

class PublishBlocked(Exception):
    """Publishing is not possible yet; ``blockers`` says why and which step fixes it."""

    def __init__(self, blockers: list[Blocker]) -> None:
        super().__init__("; ".join(b.message for b in blockers))
        self.blockers = blockers


class BadPublishTarget(ValueError):
    """The dataset a publish names is not one this job can publish to."""


class VersionInUse(Exception):
    """A version cannot be deleted while something uses it; ``users`` names what."""

    def __init__(self, users: list[str]) -> None:
        super().__init__("This version is used by " + ", ".join(users) + ".")
        self.users = users


def _now() -> datetime:
    return datetime.now(timezone.utc)


class VersionService:
    def __init__(self, container: Container) -> None:
        self._c = container
        self._jobs = container.services["job"]
        self._objects = container.services["objects"]
        self._quality = container.services["quality"]
        # This process's publishes: the ones waiting or building, and the last few that ended per user. One registry answers
        # two questions. "Is this queued or publishing row alive?" (a row with no entry here has no build behind it: the API
        # restarted, so it reads as failed at once), and "what is running for this user?" (the Activity center and Home).
        # In memory on purpose: one API replica owns the work, and the versions themselves are persisted.
        self._publishes: dict[str, dict[str, Any]] = {}
        # One waiting line per user (a semaphore hands the slots out in the order they were asked for), so one user's builds
        # never delay another user's.
        self._publish_slots: dict[int, asyncio.Semaphore] = {}
        # Background size measurements: at most one per version id in flight, one at a time.
        self._measuring: set[str] = set()
        self._size_lock = asyncio.Lock()
        # Class names read from manifests, per version id. Versions never change, so nothing is invalidated; None is cached too.
        self._class_names: OrderedDict[str, dict[str, str] | None] = OrderedDict()

    # -- accessors ----------------------------------------------------------

    @property
    def _repo(self):
        if self._c.version_repo is None:
            raise RuntimeError("version repository is not configured")
        return self._c.version_repo

    @property
    def _blob(self):
        if self._c.blob_client is None:
            raise RuntimeError("blob client is not configured")
        return self._c.blob_client

    @property
    def _dataset_container(self) -> str:
        return self._c.settings.blob.dataset_container

    @property
    def _version_container(self) -> str:
        return self._c.settings.blob.dataset_version_container

    # -- queries ------------------------------------------------------------

    async def list(self, job_id: str) -> list[dict[str, Any]]:
        """The job's versions, newest first."""
        rows = await asyncio.to_thread(self._repo.list, job_id)
        versions = [self._view(entities.version_from_entity(row)) for row in rows]
        versions.sort(key=lambda v: v["number"], reverse=True)
        return versions

    async def list_for_dataset(self, dataset: dict[str, Any]) -> List[dict[str, Any]]:
        """Every version of a dataset (across its source jobs), newest first."""
        found: list[dict[str, Any]] = []
        for job_id in dataset["sourceJobIds"]:
            found += [v for v in await self.list(job_id) if v.get("datasetId") == dataset["datasetId"]]
        found.sort(key=lambda v: v["number"], reverse=True)
        return found

    async def get(self, job_id: str, version_id: str) -> dict[str, Any] | None:
        row = await asyncio.to_thread(self._repo.get, job_id, version_id)
        return self._view(entities.version_from_entity(row)) if row else None

    async def class_colors(self, job_id: str) -> dict[str, str]:
        """The job's class id -> colour map, read live from its class list; empty when the job or its classes are gone."""
        try:
            classes = await self._c.services["classes"].list(job_id)
        except Exception as exc:  # noqa: BLE001  colours are decoration: a failed read must not fail the view
            logger.warning("Could not read a job's class colours (%s).", type(exc).__name__)
            return {}
        return {str(c["id"]): c["color"] for c in classes if c.get("id") is not None and isinstance(c.get("color"), str) and c["color"]}

    async def class_names(self, job_id: str, version_id: str) -> dict[str, str] | None:
        """The class id -> name map from the version's manifest, or None when the manifest is missing or unusable."""
        if version_id in self._class_names:
            self._class_names.move_to_end(version_id)
            return self._class_names[version_id]
        names, cacheable = await asyncio.to_thread(self._read_class_names, job_id, version_id)
        if not cacheable:
            return names
        self._class_names[version_id] = names
        while len(self._class_names) > _CLASS_NAMES_CACHE:
            self._class_names.popitem(last=False)
        return names

    def _read_class_names(self, job_id: str, version_id: str) -> tuple[dict[str, str] | None, bool]:
        """The names and whether the answer may be cached: a missing or malformed manifest is final, a failed read is not."""
        try:
            raw = self._blob.download_bytes(self._version_container, keys.version_key(job_id, version_id, "manifest.json"))
        except FileNotFoundError:
            return None, True
        except Exception as exc:  # noqa: BLE001  a transient storage error must not be remembered
            logger.warning("Could not read a version manifest (%s); class names are unknown for now.", type(exc).__name__)
            return None, False
        try:
            manifest = json.loads(raw)
        except (ValueError, RecursionError):  # not JSON, or nested too deeply to parse
            return None, True
        classes = manifest.get("classes") if isinstance(manifest, dict) else None
        if not isinstance(classes, dict):
            return None, True
        names: dict[str, str] = {}
        for key, value in classes.items():
            if isinstance(key, str) and key.isascii() and key.isdigit() and isinstance(value, str):
                names[key] = value[:100]
                if len(names) >= 1000:
                    break
        return (names or None), True

    def _view(self, version: dict[str, Any]) -> dict[str, Any]:
        """A version as people see it: a queued or publishing row with no build in this process was interrupted."""
        if version["state"] in ("queued", "publishing") and version["versionId"] not in self._publishes:
            return {**version, "state": "failed", "error": "The publish was interrupted. Publish again."}
        return version

    async def fingerprint(self, job_id: str) -> str:
        """A short hash of everything in the draft a version captures: objects and their states, the corrections, the masks' index."""
        objects = await self._objects.list(job_id)
        container = self._dataset_container

        def etags() -> list[str | None]:
            out = []
            for rel in ("review/index.json", "review/box_overrides.json", "review/exclusions.json"):
                props = self._blob.get_properties(container, keys.dataset_key(job_id, rel))
                out.append((props or {}).get("etag"))
            return out

        payload = [
            sorted((o.to_view() for o in objects), key=lambda o: o["object_id"]),
            await asyncio.to_thread(etags),
        ]
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:20]

    async def draft_changed_since(self, job_id: str) -> bool:
        """True when the draft differs from the newest ready version (or there is no version yet)."""
        ready = [v for v in await self.list(job_id) if v["state"] == "ready"]
        if not ready:
            return True
        return ready[0]["draftFingerprint"] != await self.fingerprint(job_id)

    async def blockers(self, job_id: str) -> List[Blocker]:
        job = await self._jobs.get_job(job_id)
        objects = await self._objects.list(job_id)
        entry = await self._quality.get_reannotation(job_id)
        issues = (entry or {}).get("issues") or []
        pending = sum(1 for i in issues if i.get("status", "pending") == "pending")
        from occiplab_api.services.tracking_service import ACTIVE_JOB_STATUSES

        run_active = bool(job is not None and not job.draft and job.status in ACTIVE_JOB_STATUSES)
        return publish_blockers(PublishFacts(tuple(parse_state(o.track_state) for o in objects), run_active, pending))

    # -- publish ------------------------------------------------------------

    @property
    def _datasets(self):
        return self._c.services["datasets"]

    async def resolve_dataset(self, job: Any, target: dict[str, str] | None) -> dict[str, Any]:
        """The dataset a publish goes to: the job's own (default), a named existing one, or a new one.

        ``target`` is ``None``, ``{"dataset": id}`` or ``{"newDataset": name}``. Only the job's own dataset can be named for now;
        publishing into another dataset (several videos in one) comes later.
        """
        owner = int(job.user_id or 0)
        own = await self._datasets.for_job(job.job_id, owner)
        target = target or {}
        if target.get("newDataset") is not None:
            name = self._datasets.clean_name(target["newDataset"])
            if not name:
                raise BadPublishTarget("Give the dataset a name.")
            return await self._datasets.create(owner, name, [job.job_id])
        if target.get("dataset"):
            if own is None or own["datasetId"] != target["dataset"]:
                raise BadPublishTarget("That dataset is not available to publish to.")
            return own
        if own is not None:
            return own
        name = await self._datasets.suggest_name(job.video_file, owner)
        return await self._datasets.create(owner, name, [job.job_id])

    async def publish(
        self, job_id: str, user_id: int, *, name: str | None = None, notes: str = "",
        val_share: float = 0.2, seed: int | None = None, target: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Check the publish rules, record the version and build it in the background.

        The caller never waits for the build: the version is recorded as ``publishing`` (or ``queued``, when the user already
        has ``PUBLISH_MAX_CONCURRENT_PER_USER`` builds going) and the response returns at once.
        """
        job = await self._jobs.get_job(job_id)
        if job is None:
            raise KeyError(job_id)
        try:
            async with job_write_lock(self._c.blob_client, get_tunables().job_requests_container, job_id):
                blockers = await self.blockers(job_id)
                if blockers:
                    raise PublishBlocked(blockers)
                dataset = await self.resolve_dataset(job, target)
                number = max((v["number"] for v in await self.list_for_dataset(dataset)), default=0) + 1
                version_id = f"dsv_{uuid.uuid4().hex[:12]}"
                used_seed = seed if seed is not None else get_tunables().training_split_seed
                version = {
                    "versionId": version_id, "jobId": job_id, "number": number,
                    "name": (name or "").strip() or f"v{number}", "notes": notes or "",
                    "createdAt": _now().isoformat(), "createdBy": user_id, "source": "draft",
                    "state": "queued" if self._must_wait(user_id) else "publishing",
                    "split": {"seed": used_seed, "valShare": val_share},
                    "videoEtag": await self._video_etag(job.video_file),
                    "draftFingerprint": "",  # taken when the build starts, so it matches what the build captured
                    "datasetId": dataset["datasetId"],
                }
                # Registered before the row is written, so no reader sees a live row that this process does not know.
                self._register(user_id, version, dataset["name"])
                await asyncio.to_thread(self._repo.upsert, entities.version_to_entity(job_id, version))
        except JobBusy as exc:
            raise PublishBlocked([Blocker("job_busy", "Another change to this job is in progress. Try again.", "publish")]) from exc
        await self._running_changed(user_id)
        spawn(self._run_publish(user_id, job_id, version, job.video_file, val_share, used_seed), name=f"publish-{version_id}")
        return version

    # -- the publish queue ----------------------------------------------------

    async def _running_changed(self, user_id: int) -> None:
        notifications = self._c.services.get("notifications")
        if notifications is not None:
            await notifications.activity_changed(user_id)

    def _must_wait(self, user_id: int) -> bool:
        """True when this user already has as many builds going or waiting as they may run at once."""
        limit = get_tunables().publish_max_concurrent_per_user
        if limit <= 0:
            return False
        return sum(1 for e in self._publishes.values() if e["userId"] == user_id and e["state"] in ("queued", "publishing")) >= limit

    def _slots(self, user_id: int) -> asyncio.Semaphore | None:
        limit = get_tunables().publish_max_concurrent_per_user
        if limit <= 0:
            return None
        return self._publish_slots.setdefault(user_id, asyncio.Semaphore(limit))

    def _register(self, user_id: int, version: dict[str, Any], dataset_name: str) -> None:
        """Put a publish in the registry (queued or building) so the user can see it and the view knows it is alive."""
        self._publishes[version["versionId"]] = {
            "versionId": version["versionId"], "userId": user_id, "jobId": version["jobId"],
            "datasetId": version.get("datasetId") or "", "datasetName": dataset_name, "versionName": version["name"],
            "state": version["state"], "queuedAt": version["createdAt"], "startedAt": None,
        }

    async def _run_publish(self, user_id: int, job_id: str, version: dict[str, Any], video_file: str, val_share: float, seed: int) -> None:
        """Wait the user's turn, then build the version. Whatever goes wrong ends the publish as failed, never leaves it waiting."""
        slots = self._slots(user_id)
        try:
            if slots is None:
                await self._start_build(user_id, job_id, version, video_file, val_share, seed)
            else:
                async with slots:
                    await self._start_build(user_id, job_id, version, video_file, val_share, seed)
        except Exception:  # noqa: BLE001 - the build records its own failures; this is the queue itself breaking
            logger.exception("The publish %s of job %s could not run", version["versionId"], job_id)
            version.update(state="failed", error="The version could not be built. Try publishing again.")
            await self._finish(user_id, version)

    async def _start_build(self, user_id: int, job_id: str, version: dict[str, Any], video_file: str, val_share: float, seed: int) -> None:
        version_id = version["versionId"]
        # Deleted while it waited (the version, or its job): nothing to build.
        if await asyncio.to_thread(self._repo.get, job_id, version_id) is None:
            self._publishes.pop(version_id, None)
            return
        if version["state"] == "queued":
            version["state"] = "publishing"
            await asyncio.to_thread(self._repo.upsert, entities.version_to_entity(job_id, version))
        await self._build(user_id, job_id, version, video_file, val_share, seed)

    async def import_version(self, job_id: str, *, source: str = "imported", val_share: float = 0.2) -> dict[str, Any]:
        """Freeze a job's current dataset as its next version without the publish checklist, and wait for it.

        For jobs that existed before versions: their reviewed (or trained-on) dataset becomes ``v1`` so models point at something.
        Returns the version (``ready``, or ``failed`` with its error). Raises KeyError for an unknown job.
        """
        job = await self._jobs.get_job(job_id)
        if job is None:
            raise KeyError(job_id)
        dataset = await self.resolve_dataset(job, None)
        number = max((v["number"] for v in await self.list_for_dataset(dataset)), default=0) + 1
        seed = get_tunables().training_split_seed
        version = {
            "versionId": f"dsv_{uuid.uuid4().hex[:12]}", "jobId": job_id, "number": number, "name": f"v{number}",
            "notes": "Imported from the dataset this job had before versions existed.", "createdAt": _now().isoformat(),
            "createdBy": job.user_id or 0, "source": source, "state": "publishing", "split": {"seed": seed, "valShare": val_share},
            "videoEtag": await self._video_etag(job.video_file), "draftFingerprint": "",
            "datasetId": dataset["datasetId"],
        }
        self._register(job.user_id or 0, version, dataset["name"])
        await asyncio.to_thread(self._repo.upsert, entities.version_to_entity(job_id, version))
        await self._build(job.user_id or 0, job_id, version, job.video_file, val_share, seed)
        return version

    async def _video_etag(self, video_file: str) -> str:
        video_repo = self._c.video_repo
        if video_repo is None:
            return ""
        try:
            row = await asyncio.to_thread(video_repo.get, keys.normalize_video_id(video_file))
        except Exception:  # noqa: BLE001 - the pin is recorded when known; a store hiccup must not stop a publish
            return ""
        return str((row or {}).get("blobEtag") or "")

    async def _build(self, user_id: int, job_id: str, version: dict[str, Any], video_file: str, val_share: float, seed: int) -> None:
        version_id = version["versionId"]
        entry = self._publishes.get(version_id)
        if entry is not None:
            entry.update(state="publishing", startedAt=_now().isoformat())
            await self._running_changed(user_id)
        try:
            # The fingerprint of the draft this build is about to capture (a queued publish may start long after it was asked for).
            version["draftFingerprint"] = await self.fingerprint(job_id)
            manifest = await asyncio.to_thread(
                build_version, self._blob,
                dataset_container=self._dataset_container, version_container=self._version_container,
                job_id=job_id, version_id=version_id, number=version["number"], val_share=val_share, seed=seed,
                video_file=video_file, video_etag=version["videoEtag"], workers=get_tunables().publish_copy_workers,
            )
            version.update(
                state="ready", frameCount=manifest["frameCount"], classCounts=manifest["classCounts"],
                split=manifest["split"] | {"seed": seed, "valShare": val_share},
            )
        except NothingToPublish as exc:
            version.update(state="failed", error=str(exc))
            await self._discard_files(job_id, version_id)
        except Exception:  # noqa: BLE001 - recorded on the version; the draft is untouched
            logger.exception("Publishing %s of job %s failed", version_id, job_id)
            version.update(state="failed", error="The version could not be built. Try publishing again.")
            await self._discard_files(job_id, version_id)
        if version["state"] == "ready":
            # Measured after the build succeeded, so a failed measurement can never mark the publish failed or delete its files.
            size = await asyncio.to_thread(self._measure_size, job_id, version_id)
            if size is not None:
                version["sizeBytes"] = size
        await asyncio.to_thread(self._repo.upsert, entities.version_to_entity(job_id, version))
        if version["state"] == "ready":
            await self._start_health(user_id, job_id, version)
        await self._finish(user_id, version)

    async def _start_health(self, user_id: int, job_id: str, version: dict[str, Any]) -> None:
        """Queue the dataset-health check of a version that just became ready. A failure here never touches the publish."""
        try:
            health = self._c.services.get("health")
            if health is not None and get_tunables().health_auto_start:
                await health.start(job_id, version, user_id, automatic=True)
        except Exception:  # noqa: BLE001 - the check is a nicety; the version stays ready
            logger.warning("Could not start the health check of version %s", version["versionId"], exc_info=True)

    def _measure_size(self, job_id: str, version_id: str) -> int | None:
        """The total size of a version's files, or None when they cannot be listed or there are none. Never raises."""
        try:
            blobs = self._blob.list_blobs(self._version_container, keys.version_prefix(job_id, version_id))
        except Exception:  # noqa: BLE001 - the size is a nicety; a listing failure must not touch the version
            logger.warning("Could not list the files of version %s", version_id, exc_info=True)
            return None
        if not blobs:
            return None
        return sum(int(blob["size"]) for blob in blobs)

    def measure_size_later(self, job_id: str, version_id: str) -> None:
        """Measure a version's size in the background, at most one measurement per version id in flight."""
        if version_id in self._measuring:
            return
        self._measuring.add(version_id)
        spawn(self._measure_size_task(job_id, version_id), name=f"version-size-{version_id}")

    async def _measure_size_task(self, job_id: str, version_id: str) -> None:
        try:
            async with self._size_lock:
                size = await asyncio.to_thread(self._measure_size, job_id, version_id)
                if size is not None:
                    await asyncio.to_thread(self._repo.update_size, job_id, version_id, size)
        finally:
            self._measuring.discard(version_id)

    async def _finish(self, user_id: int, version: dict[str, Any]) -> None:
        """A publish ended: it leaves the registry (the row says how it went) and the user is told."""
        entry = self._publishes.pop(version["versionId"], None)
        if entry is None:
            return
        await self._refresh_summary(version["jobId"] if "jobId" in version else None)
        await self._tell(user_id, entry, version)

    async def _refresh_summary(self, job_id: str | None) -> None:
        """A version was published or removed: the job's step and its newest version may have moved."""
        summaries = self._c.services.get("job_summary")
        if summaries is not None and job_id:
            await summaries.refresh(job_id)

    async def _tell(self, user_id: int, entry: dict[str, Any], version: dict[str, Any]) -> None:
        """A publish ended: put it in the user's notifications and tell their browser what is running changed."""
        notifications = self._c.services.get("notifications")
        if notifications is None:
            return
        done = version["state"] == "ready"
        what = " ".join(part for part in (entry["datasetName"], entry["versionName"]) if part)
        try:
            await notifications.notify(
                user_id, type="publish.completed" if done else "publish.failed", level="success" if done else "error",
                title=f"{what} is published" if done else f"Publishing {what} failed",
                body="" if done else (version.get("error") or ""),
                source={"jobId": entry["jobId"], "datasetId": entry["datasetId"], "versionId": entry["versionId"]},
                dedupe_key=f"publish:{entry['versionId']}",
            )
            await notifications.activity_changed(user_id)
        except Exception:  # noqa: BLE001 - telling the user must never undo a publish
            logger.warning("Could not notify about publish %s", entry["versionId"], exc_info=True)

    def publish_activity(self, user_id: int) -> List[dict[str, Any]]:
        """This user's waiting and building publishes, in the shape ``/me/activity`` sends.

        No percent: a publish is a short background step, shown with a spinner, not a progress bar.
        """
        states = {"queued": "QUEUED", "publishing": "RUNNING"}
        out: list[dict[str, Any]] = []
        for entry in self._publishes.values():
            if entry["userId"] != user_id:
                continue
            out.append({
                "runId": entry["versionId"], "jobId": entry["jobId"], "kind": "publish", "state": states[entry["state"]],
                "stage": "queued" if entry["state"] == "queued" else None,
                "queuedAt": entry["queuedAt"], "startedAt": entry["startedAt"], "ended": False, "cancellable": False,
                "datasetId": entry["datasetId"] or None, "versionId": entry["versionId"],
                "datasetName": entry["datasetName"], "versionName": entry["versionName"],
            })
        return out

    async def _discard_files(self, job_id: str, version_id: str) -> None:
        try:
            await asyncio.to_thread(self._blob.delete_prefix, self._version_container, keys.version_prefix(job_id, version_id))
        except Exception:  # noqa: BLE001
            logger.warning("Could not remove the files of failed version %s", version_id, exc_info=True)
        health = self._c.services.get("health")
        if health is not None:
            await health.discard(job_id, version_id)

    # -- delete -------------------------------------------------------------

    async def users_of(self, job_id: str, version_id: str) -> List[str]:
        """What uses a version: every training run started on it. Exports and later tools add theirs here."""
        users: list[str] = []
        training = self._c.services.get("training")
        if training is not None:
            for run in await training.list_runs(job_ids={job_id}):
                if run.get("versionId") == version_id:
                    users.append(f"training run {run['runId']}")
        if self._c.blob_client is not None:
            from occiplab_api import exports

            records = await asyncio.to_thread(
                exports.read_records, self._c.blob_client, self._c.settings.blob.training_container, job_id,
            )
            users += [f"export {r['exportId']}" for r in records if r.get("versionId") == version_id]
        return users

    async def delete(self, job_id: str, version_id: str) -> bool:
        """Remove a version and its files. Raises :class:`VersionInUse` while something uses it; False when it does not exist."""
        return await self.delete_reporting(job_id, version_id) is not None

    async def delete_reporting(self, job_id: str, version_id: str) -> List[str] | None:
        """:meth:`delete`, answering the artifacts that could not be removed (``[]`` when all went), or None when the version does not exist."""
        row = await asyncio.to_thread(self._repo.get, job_id, version_id)
        if row is None:
            return None
        users = await self.users_of(job_id, version_id)
        if users:
            raise VersionInUse(users)
        health = self._c.services.get("health")
        if health is not None:
            await health.cancel_active(job_id, version_id)
        orphaned = await self._remove_evaluations(job_id, version_id=version_id)
        await self._discard_files(job_id, version_id)
        await asyncio.to_thread(self._repo.delete, job_id, version_id)
        await self._refresh_summary(job_id)
        if not await self.list(job_id) and await self._jobs.get_job(job_id) is None:
            # The job is gone and this was its last version: the kept copy of the video is no longer needed.
            try:
                await asyncio.to_thread(self._blob.delete_prefix, self._version_container, f"{job_id}/source/")
            except Exception:  # noqa: BLE001
                logger.warning("Could not remove the kept video of job %s", job_id, exc_info=True)
        if orphaned:
            # The routes answer 204 with no body, so the artifacts a delete could not remove are named where an operator reads them.
            logger.warning("Deleted version %s of job %s; could not remove: %s", version_id, job_id, ", ".join(orphaned))
        return orphaned

    async def _remove_evaluations(self, job_id: str, version_id: str | None = None, keep: set[str] | None = None) -> List[str]:
        """Evaluations of a version (or of every version but ``keep``) are deleted with it; they never block its deletion.

        They are stopped first and their records and files removed. A failure is logged and never stops the delete: a run that
        ends later finds no record and removes its own files. Returns the artifacts that could not be removed, for the caller to
        surface the way a job delete does.

        No route deletes a dataset or an account yet. When one exists it must call this (``remove_for_job`` for every job the
        dataset or account names, versions not kept) before it drops its rows; this is the hook it uses.
        """
        try:
            from occiplab_api.services.evaluation_service import service_for

            service = service_for(self._c)
            if version_id is not None:
                return await service.remove_for_version(job_id, version_id)
            return await service.remove_for_job(job_id, keep)
        except Exception:  # noqa: BLE001
            logger.warning("Could not remove the evaluations of job %s", job_id, exc_info=True)
            return [f"{self._c.settings.blob.training_container}/evaluations/{job_id}/"]

    @staticmethod
    def source_key(job_id: str, video_file: str) -> str:
        return f"{job_id}/source/{video_file}"

    async def keep_published(self, job_id: str, video_file: str) -> set[str]:
        """Prepare a job's deletion so its published data survives. Returns the version ids that are kept.

        Ready versions that belong to a dataset are kept. The source video is copied next to them (training and export read it),
        and each kept version records the copy and its new ETag.
        """
        kept = [v for v in await self.list(job_id) if v.get("datasetId") and v["state"] == "ready"]
        if not kept:
            return set()
        if video_file:
            video_container = self._c.settings.blob.video_container
            source = keys.video_key(job_id, video_file)
            target = self.source_key(job_id, video_file)
            try:
                await asyncio.to_thread(self._blob.copy, video_container, source, self._version_container, target)
                props = await asyncio.to_thread(self._blob.get_properties, self._version_container, target)
            except Exception:  # noqa: BLE001 - the data is still kept; training will say the video is gone
                logger.warning("Could not keep the source video of job %s", job_id, exc_info=True)
                props = None
            if props is not None:
                for version in kept:
                    version = {**version, "videoKey": target, "videoEtag": str(props.get("etag") or "")}
                    await asyncio.to_thread(self._repo.upsert, entities.version_to_entity(job_id, version))
        return {v["versionId"] for v in kept}

    async def delete_unkept(self, job_id: str, kept: set[str]) -> List[str]:
        """Remove the job's versions that are not kept (failed, still publishing, or made before datasets), with their files.

        Returns the evaluation artifacts that could not be removed."""
        orphaned = await self._remove_evaluations(job_id, keep=kept)
        for version in await self.list(job_id):
            if version["versionId"] not in kept:
                await self._discard_files(job_id, version["versionId"])
                await asyncio.to_thread(self._repo.delete, job_id, version["versionId"])
        await self._refresh_summary(job_id)
        return orphaned

    async def delete_by_job(self, job_id: str) -> List[str]:
        """Remove every version of a job with its files (job deletion). Returns the evaluation artifacts that could not be removed."""
        orphaned = await self._remove_evaluations(job_id)
        try:
            await asyncio.to_thread(self._blob.delete_prefix, self._version_container, f"{job_id}/")
        except Exception:  # noqa: BLE001
            logger.warning("Could not remove the versions of job %s", job_id, exc_info=True)
        await asyncio.to_thread(self._repo.delete_by_job, job_id)
        return orphaned


__all__ = ["VersionService", "PublishBlocked", "BadPublishTarget", "VersionInUse", "PublishFacts"]
