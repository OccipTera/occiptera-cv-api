"""The model package of a completed training run, built by the API from what the server holds.

The blobs under a run's prefix are not an authority: a run on a connector machine writes them with a link that
outlives completion. So everything this module serves (the manifest, ``model.json``, the licence files) is built here
with core's builder from the run row, the frozen version's class names, the training contract and core's own licence
files. From the stored package it takes one value, the weights SHA-256 the worker recorded, and only to compare it with
the API's own hash of the bytes now in storage. The weights key is always derived from the run id.

The hash is bounded: one hash per blob version at a time, one per user, two per replica on a thread pool of its own,
a 2 second wait for a slot, a 30 second budget enforced inside the thread, and nothing above 2 GiB. Nothing is written
to storage or to the run row.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any

from cvf_core.blob import keys
from cvf_core.blob.client import BlobModifiedError
from cvf_core.domain.catalog import load_catalog
from cvf_core.domain.licences import effective_licence, effective_tier, licence_files, licence_json
from cvf_core.domain.model_package import (
    MANIFEST_FILE,
    MAX_MANIFEST_BYTES,
    MAX_METRICS,
    PACKAGE_DIR,
    WEIGHTS_BLOB,
    ExportEntry,
    FileEntry,
    build_manifest,
    download_filename,
    model_class_names,
    package_path_ok,
    parse_manifest,
)
from cvf_core.domain.training_contract import Artifact, load_training_contract

logger = logging.getLogger(__name__)

HASH_CHUNK_BYTES = 4 * 1024 * 1024
HASH_MAX_BYTES = 2 * 1024**3
HASH_DEADLINE_SECONDS = 30.0
HASH_SLOT_WAIT_SECONDS = 2.0
HASH_REPLICA_SLOTS = 2
UNAVAILABLE_TTL_SECONDS = 300.0
HASH_CACHE_ENTRIES = 2048

_MAX_EXACT = 2**53
_METRIC_KEY = re.compile(r"[A-Za-z0-9_]{1,40}", re.ASCII)
_SHA256 = re.compile(r"[0-9a-f]{64}", re.ASCII)
_DEFAULT_IMAGE_SIZE = 640
_MAX_IMAGE_SIZE = 16384
_EPOCH = "1970-01-01T00:00:00+00:00"
_MISS = object()


class _StopError(Exception):
    """The hash ran out of time or its request went away."""


class PackageStorageError(Exception):
    """The run record could not be read."""


class WeightsHasher:
    """SHA-256 of a blob version, with the concurrency and time bounds described in the module note."""

    def __init__(
        self,
        *,
        deadline: float = HASH_DEADLINE_SECONDS,
        slot_wait: float = HASH_SLOT_WAIT_SECONDS,
        slots: int = HASH_REPLICA_SLOTS,
        unavailable_ttl: float = UNAVAILABLE_TTL_SECONDS,
        max_bytes: int = HASH_MAX_BYTES,
        chunk_bytes: int = HASH_CHUNK_BYTES,
        entries: int = HASH_CACHE_ENTRIES,
    ) -> None:
        self._deadline = deadline
        self._slot_wait = slot_wait
        self._ttl = unavailable_ttl
        self._max_bytes = max_bytes
        self._chunk = chunk_bytes
        self._entries = entries
        self._executor = ThreadPoolExecutor(max_workers=slots, thread_name_prefix="weights-hash")
        self._slots = asyncio.Semaphore(slots)
        self._done: OrderedDict[tuple[str, str, str], str] = OrderedDict()
        self._failed: OrderedDict[tuple[str, str, str], float] = OrderedDict()
        self._locks: dict[tuple[str, str, str], list[Any]] = {}
        self._users: dict[str, list[Any]] = {}

    # -- cache ---------------------------------------------------------------

    def _lookup(self, ck: tuple[str, str, str]) -> Any:
        digest = self._done.get(ck)
        if digest is not None:
            self._done.move_to_end(ck)
            return digest
        until = self._failed.get(ck)
        if until is not None:
            if until > time.monotonic():
                return None
            del self._failed[ck]
        return _MISS

    def _remember(self, ck: tuple[str, str, str], digest: str | None) -> None:
        if digest is None:
            self._failed[ck] = time.monotonic() + self._ttl
            store: OrderedDict[Any, Any] = self._failed
        else:
            self._done[ck] = digest
            store = self._done
        store.move_to_end(ck)
        while len(store) > self._entries:
            store.popitem(last=False)

    # -- the public call -----------------------------------------------------

    async def digest(
        self, blob: Any, container: str, run_id: str, key: str, size: int, etag: str, user_id: str
    ) -> str | None:
        """The SHA-256 (hex) of the blob version ``etag``, or None when it could not be computed."""
        ck = (run_id, key, etag)
        hit = self._lookup(ck)
        if hit is not _MISS:
            return hit
        if size > self._max_bytes:
            self._remember(ck, None)
            return None
        entry = self._locks.setdefault(ck, [asyncio.Lock(), 0])
        entry[1] += 1
        try:
            async with entry[0]:
                hit = self._lookup(ck)
                if hit is not _MISS:
                    return hit
                return await self._compute(blob, container, run_id, key, size, etag, user_id, ck)
        finally:
            entry[1] -= 1
            if entry[1] == 0 and self._locks.get(ck) is entry:
                del self._locks[ck]

    async def _acquire(self, sem: asyncio.Semaphore, deadline: float) -> bool:
        try:
            await asyncio.wait_for(sem.acquire(), max(0.0, deadline - asyncio.get_running_loop().time()))
            return True
        except TimeoutError:
            return False

    async def _compute(
        self, blob: Any, container: str, run_id: str, key: str, size: int, etag: str, user_id: str,
        ck: tuple[str, str, str],
    ) -> str | None:
        loop = asyncio.get_running_loop()
        give_up = loop.time() + self._slot_wait
        user = self._users.setdefault(user_id, [asyncio.Semaphore(1), 0])
        user[1] += 1

        def leave_user() -> None:
            user[1] -= 1
            if user[1] == 0 and self._users.get(user_id) is user:
                del self._users[user_id]

        started = False
        user_held = slot_held = False
        try:
            user_held = await self._acquire(user[0], give_up)
            if not user_held:
                return None
            slot_held = await self._acquire(self._slots, give_up)
            if not slot_held:
                return None
            cancel = threading.Event()
            future = loop.run_in_executor(
                self._executor, self._hash_blocking, blob, container, key, etag, size, cancel
            )
            started = True

            def finished(_future: Any) -> None:
                # The slots go back only when the thread has returned, even if the request went away.
                self._slots.release()
                user[0].release()
                leave_user()

            future.add_done_callback(finished)
            try:
                outcome = await asyncio.shield(future)
            except asyncio.CancelledError:
                cancel.set()
                raise
            state, digest = outcome
            if state == "ok":
                self._remember(ck, digest)
                return digest
            if state == "failed":
                self._remember(ck, None)
            return None
        finally:
            if not started:
                if slot_held:
                    self._slots.release()
                if user_held:
                    user[0].release()
                leave_user()

    def _hash_blocking(
        self, blob: Any, container: str, key: str, etag: str, size: int, cancel: threading.Event
    ) -> tuple[str, str | None]:
        """Runs in the pool: ("ok", hex), ("modified", None) for a changed or missing blob, or ("failed", None")."""
        stream = None
        try:
            digest = hashlib.sha256()
            if size == 0:
                return "ok", digest.hexdigest()
            stop_at = time.monotonic() + self._deadline
            stream = blob.open_range_stream(container, key, 0, size, chunk_size=self._chunk, etag=etag)
            seen = 0
            for chunk in stream:
                if cancel.is_set() or time.monotonic() > stop_at:
                    raise _StopError
                digest.update(chunk)
                seen += len(chunk)
                if seen > size:
                    return "modified", None
            if seen != size:
                return "modified", None
            return "ok", digest.hexdigest()
        except (BlobModifiedError, FileNotFoundError):
            return "modified", None
        except _StopError:
            logger.warning("A weights hash stopped at its time limit")
            return "failed", None
        except Exception as exc:  # noqa: BLE001 - the answer degrades; the class only is logged
            logger.warning("A weights hash failed (%s)", type(exc).__name__)
            return "failed", None
        finally:
            closer: Callable[[], Any] | None = getattr(getattr(stream, "chunks", None), "close", None)
            if closer is not None:
                try:
                    closer()
                except Exception:  # noqa: BLE001
                    pass


def _plain_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(value) and abs(value) < _MAX_EXACT
    )


def _clean_metrics(raw: Any, allowed: tuple[str, ...]) -> dict[str, Any]:
    """The run's final metrics reduced to the contract's ids with plain finite numbers (the worker's output is unchecked)."""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for metric_id in allowed:
        if len(out) >= MAX_METRICS:
            break
        value = raw.get(metric_id)
        if _METRIC_KEY.fullmatch(metric_id) and _plain_number(value):
            out[metric_id] = value
    return out


def _iso(value: Any) -> str | None:
    if isinstance(value, str) and 0 < len(value) <= 64:
        try:
            datetime.fromisoformat(value)
        except ValueError:
            return None
        return value
    return None


def _image_size(settings: dict[str, Any], model: Any = None) -> int:
    """The size the model trained at: the run's own ``imageSize``, else the catalogue model's ``input_size``, else 640."""
    parameters = settings.get("parameters")
    candidates = [parameters.get("imageSize") if isinstance(parameters, dict) else None, settings.get("imageSize")]
    for value in candidates:
        if isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= _MAX_IMAGE_SIZE:
            return value
    fixed = getattr(model, "input_size", None)
    if isinstance(fixed, int) and not isinstance(fixed, bool) and 1 <= fixed <= _MAX_IMAGE_SIZE:
        return fixed
    return _DEFAULT_IMAGE_SIZE


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


class PackageService:
    """Builds the package a user sees for one completed run."""

    def __init__(self, container: Any, hasher: WeightsHasher | None = None) -> None:
        self._c = container
        self._hasher = hasher or WeightsHasher()

    # -- the run -------------------------------------------------------------

    async def _run(self, run_id: str) -> dict[str, Any] | None:
        """The run row when it is COMPLETED with the model path this API would have recorded, else None."""
        try:
            run = await self._c.services["training"].run_row(run_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Run %s could not be read (%s)", run_id, type(exc).__name__)
            raise PackageStorageError from None
        if run is None or str(run.get("status", "")).upper() != "COMPLETED":
            return None
        container = self._c.settings.blob.training_container
        if run.get("modelPath") != f"blob://{container}/{keys.training_key(run_id, WEIGHTS_BLOB)}":
            return None
        return run

    def _licence(self, run: dict[str, Any], run_id: str) -> tuple[dict[str, bytes], dict[str, Any] | None, str]:
        """The regenerated licence files, the licence record and the tier, from the run's stored model id."""
        model_id = run.get("modelId")
        try:
            files = licence_files(model_id, run_id)
            licence = effective_licence(model_id)
            return files, (licence_json(licence) if licence else None), effective_tier(model_id)
        except Exception as exc:  # noqa: BLE001 - an unknown or unusable model id gives no licence, not an error
            logger.warning("Run %s: licence files unavailable (%s)", run_id, type(exc).__name__)
            return {}, None, "free"

    # -- the stored manifest: one bounded read, one recorded value ------------------

    async def _recorded_sha256(self, blob: Any, container: str, run_id: str) -> str | None:
        key = keys.package_key(run_id, MANIFEST_FILE)
        try:
            raw = await asyncio.to_thread(blob.download_range, container, key, 0, MAX_MANIFEST_BYTES + 1)
        except Exception as exc:  # noqa: BLE001 - missing, unreadable or empty: treated as no package
            if not isinstance(exc, FileNotFoundError):
                logger.warning("Run %s: model.json not read (%s)", run_id, type(exc).__name__)
            return None
        doc = parse_manifest(raw)
        if doc is None or doc.get("runId") != run_id:
            return None
        for entry in doc["files"]:
            if entry["role"] == "weights" and entry["blob"] == WEIGHTS_BLOB:
                recorded = entry["sha256"]
                return recorded if isinstance(recorded, str) and _SHA256.fullmatch(recorded) else None
        return None

    # -- the answer ---------------------------------------------------------------

    async def describe(self, run_id: str, user_id: str) -> dict[str, Any] | None:
        """The package of ``run_id``, or None when the run has no trained model. Bad data degrades the answer."""
        run = await self._run(run_id)
        if run is None:
            return None
        built = await self._build(run, run_id, user_id)
        return None if built is None else built[0]

    async def facts(self, run_id: str) -> dict[str, Any] | None:
        """What the package says about the model's shape, without reading or hashing any weights.

        ``{baseModel, family, task, inputSize, classNames}``, or None when the run has no trained model. These are the same
        values the (synthesised) manifest carries for old runs: the family from the run's settings or its catalog model, the
        input size from its parameters, the class names from the frozen version. A listing of candidates uses this and never
        :meth:`describe`, which hashes.
        """
        run = await self._run(run_id)
        if run is None:
            return None
        contract = load_training_contract()
        raw_settings = run.get("settings")
        settings: dict[str, Any] = raw_settings if isinstance(raw_settings, dict) else {}
        family_id = _text(settings.get("family"))
        if not family_id:
            model = load_catalog().training_model(run.get("modelId"))
            family_id = model.family if model else contract.families[0].id
        family = contract.family(family_id)
        return {
            "baseModel": _text(run.get("modelId")), "family": family_id,
            "task": _text(settings.get("task")) or (family.task if family else "detect"),
            "inputSize": _image_size(settings, load_catalog().training_model(run.get("modelId"))),
            "classNames": await self._class_names(run),
        }

    async def weights_state(self, run_id: str, user_id: str) -> tuple[int, str | None, str] | None:
        """``(size, sha256, checksum)`` of the run's weights now in storage, or None when the blob is gone.

        ``checksum`` is ``verified``, ``computed``, ``mismatch`` or ``unavailable`` exactly as the package shows it, from the
        same bounded hash.
        """
        blob = self._c.blob_client
        if blob is None:
            return None
        container = self._c.settings.blob.training_container
        weights_key = keys.training_key(run_id, WEIGHTS_BLOB)
        try:
            props = await asyncio.to_thread(blob.get_properties, container, weights_key)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Run %s: weights properties not read (%s)", run_id, type(exc).__name__)
            return None
        if props is None:
            return None
        size = int(props["size"])
        recorded = await self._recorded_sha256(blob, container, run_id)
        sha256 = await self._hasher.digest(blob, container, run_id, weights_key, size, str(props["etag"]), user_id)
        if sha256 is None:
            return size, None, "unavailable"
        if recorded is None:
            return size, sha256, "computed"
        return size, sha256, "verified" if recorded == sha256 else "mismatch"

    async def blob_digest(self, run_id: str, key: str, user_id: str) -> tuple[int, str | None] | None:
        """``(size, sha256)`` of one blob of the run, hashed by the API itself (None: the blob is missing).

        The hash is the bounded one the weights use: once per blob version, one at a time per user, two per replica. A
        hash that could not be made answers ``(size, None)``.
        """
        blob = self._c.blob_client
        if blob is None:
            return None
        container = self._c.settings.blob.training_container
        try:
            props = await asyncio.to_thread(blob.get_properties, container, key)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Run %s: blob properties not read (%s)", run_id, type(exc).__name__)
            return None
        if props is None:
            return None
        size = int(props["size"])
        return size, await self._hasher.digest(blob, container, run_id, key, size, str(props["etag"]), user_id)

    async def file(self, run_id: str, name: str, user_id: str) -> tuple[bytes, str, str] | None:
        """``(body, content type, file name)`` of ``model.json`` or one of the regenerated licence files, else None."""
        run = await self._run(run_id)
        if run is None:
            return None
        if name != MANIFEST_FILE:
            licence_text, _, _ = self._licence(run, run_id)
            data = {f"licence/{k}": v for k, v in licence_text.items()}.get(name)
            if data is None:
                return None
            content_type = "application/json" if name.endswith(".json") else "text/plain; charset=utf-8"
            return data, content_type, name.rpartition("/")[2]
        built = await self._build(run, run_id, user_id)
        if built is None or built[1] is None:
            return None
        return built[1], "application/json", MANIFEST_FILE

    async def _build(self, run: dict[str, Any], run_id: str, user_id: str) -> tuple[dict[str, Any], bytes | None] | None:
        try:
            return await self._build_inner(run, run_id, user_id)
        except PackageStorageError:
            raise
        except Exception as exc:  # noqa: BLE001 - nothing the worker wrote may turn into a 500
            logger.warning("Run %s: package not built (%s)", run_id, type(exc).__name__)
            return None

    async def _build_inner(
        self, run: dict[str, Any], run_id: str, user_id: str
    ) -> tuple[dict[str, Any], bytes | None] | None:
        blob = self._c.blob_client
        container = self._c.settings.blob.training_container
        contract = load_training_contract()
        raw_settings = run.get("settings")
        settings: dict[str, Any] = raw_settings if isinstance(raw_settings, dict) else {}
        family_id = _text(settings.get("family"))
        model = load_catalog().training_model(run.get("modelId"))
        if not family_id:
            family_id = model.family if model else contract.families[0].id
        family = contract.family(family_id)
        artifact = family.artifact if family else Artifact()
        task = _text(settings.get("task")) or (family.task if family else "detect")

        licence_text, licence, tier = self._licence(run, run_id)

        # What storage says about the weights now (never what a stored manifest says).
        weights_key = keys.training_key(run_id, WEIGHTS_BLOB)
        props = None
        if blob is not None:
            try:
                props = await asyncio.to_thread(blob.get_properties, container, weights_key)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Run %s: weights properties not read (%s)", run_id, type(exc).__name__)
        if blob is not None and props is None:
            return None
        size = int(props["size"]) if props else 0
        sha256: str | None = None
        recorded: str | None = None
        if props is not None:
            recorded = await self._recorded_sha256(blob, container, run_id)
            sha256 = await self._hasher.digest(blob, container, run_id, weights_key, size, str(props["etag"]), user_id)
        if sha256 is None:
            checksum = "unavailable"
        elif recorded is None:
            checksum = "computed"
        else:
            checksum = "verified" if recorded == sha256 else "mismatch"

        entries = [FileEntry(f"weights/{artifact.weights_file}", WEIGHTS_BLOB, size, sha256 or "", "weights")]
        listed: list[dict[str, Any]] = []
        for name, data in sorted(licence_text.items()):
            path = f"licence/{name}"
            if package_path_ok(path):
                entries.append(
                    FileEntry(path, PACKAGE_DIR + path, len(data), hashlib.sha256(data).hexdigest(), "licence")
                )
                listed.append({"name": path, "size": len(data)})

        manifest: dict[str, Any] | None = None
        body: bytes | None = None
        if sha256 is not None:
            class_names = await self._class_names(run)
            exports = await self._export_entries(run, run_id, user_id)
            manifest = self._manifest(
                run, run_id, settings, family_id, task, artifact, contract, entries, class_names, exports
            )
        if manifest is not None:
            body = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
            listed.insert(0, {"name": MANIFEST_FILE, "size": len(body)})

        answer = {
            "manifest": manifest,
            "source": "package" if recorded is not None else "synthesised",
            "weights": {
                "file": f"weights/{artifact.weights_file}",
                "format": artifact.format,
                "formatLabel": artifact.format_label,
                "size": size,
                "sha256": sha256,
                "recordedSha256": recorded,
                "checksum": checksum,
            },
            "licence": licence,
            "tier": tier,
            "files": listed,
        }
        return answer, body

    def _manifest(
        self, run: dict[str, Any], run_id: str, settings: dict[str, Any], family_id: str, task: str,
        artifact: Artifact, contract: Any, entries: list[FileEntry], class_names: list[str],
        exports: list[ExportEntry] | None = None,
    ) -> dict[str, Any] | None:
        created = _iso(run.get("finishedAt")) or _iso(run.get("startedAt")) or _EPOCH
        common = dict(
            run_id=run_id, base_model=_text(run.get("modelId")), family=family_id, task=task,
            weights_file=artifact.weights_file, weights_format=artifact.format,
            input_size=_image_size(settings, load_catalog().training_model(run.get("modelId"))), job_id=_text(run.get("annotationJobId")),
            version_id=_text(run.get("versionId")), files=entries, created_at=created,
            exports=exports or [],
        )
        metrics = _clean_metrics(run.get("finalMetrics"), contract.metric_ids_for(family_id))
        # A value the rules refuse (a long class name list, say) must not hide the package: retry without them.
        for names, kept in ((class_names, metrics), ([], {})):
            try:
                return build_manifest(class_names=names, metrics=kept, **common)
            except ValueError:
                continue
        logger.warning("Run %s: no manifest could be built", run_id)
        return None

    async def _export_entries(self, run: dict[str, Any], run_id: str, user_id: str) -> list[ExportEntry]:
        """The run's completed exports that checked out against the API's own hash; none when anything goes wrong."""
        try:
            from occiplab_api.services.model_export_service import service_for

            return await service_for(self._c, self).manifest_entries(run, run_id, user_id)
        except Exception as exc:  # noqa: BLE001 - an export problem must not hide the package
            logger.warning("Run %s: exports not listed in the package (%s)", run_id, type(exc).__name__)
            return []

    async def _class_names(self, run: dict[str, Any]) -> list[str]:
        job_id, version_id = _text(run.get("annotationJobId")), _text(run.get("versionId"))
        if not job_id or not version_id:
            return []
        try:
            names = await self._c.services["versions"].class_names(job_id, version_id)
            return model_class_names(names) if isinstance(names, dict) else []
        except Exception as exc:  # noqa: BLE001
            logger.warning("Class names not read (%s)", type(exc).__name__)
            return []


__all__ = ["PackageService", "PackageStorageError", "WeightsHasher", "download_filename"]
