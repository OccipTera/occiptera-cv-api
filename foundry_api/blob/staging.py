"""StagingArea: the single place "blob -> local file for cv2/GPU" happens.

cv2, the GPU workers, and the training prep all need a *local* file. The
uploads volume is no longer the source of truth (blob is); it now holds only
this ephemeral staging cache. Every service that needs a local copy goes
through :class:`StagingArea` — no service does raw ``os.path`` work on
uploaded data anymore.

Layout (under ``<upload_dir>/staging/``):

    staging/videos/{job_id}/{video_file}
    staging/datasets/{job_id}/...

Staging is idempotent (a present, size-verified file is reused) and bounded
by age (``cleanup_expired`` at startup) plus explicit unstaging on delete.
"""

from __future__ import annotations

import logging
import mimetypes
import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from pathlib import PurePosixPath

from foundry_api.blob.client import BlobClient
from foundry_api.blob import keys
from foundry_api.config import Settings

logger = logging.getLogger(__name__)


class StagingArea:
    def __init__(self, client: BlobClient, settings: Settings) -> None:
        self._client = client
        self._settings = settings
        self._root = Path(settings.upload_dir) / "staging"

    @property
    def root(self) -> Path:
        return self._root

    def _videos_dir(self) -> Path:
        return self._root / "videos"

    def _datasets_dir(self) -> Path:
        return self._root / "datasets"

    @staticmethod
    def _child_path(root: Path, *parts: str) -> Path:
        resolved_root = root.resolve()
        target = root.joinpath(*parts).resolve()
        if target == resolved_root or not target.is_relative_to(resolved_root):
            raise ValueError("Staging path escapes its configured root")
        return target

    # -- videos -------------------------------------------------------------

    def stage_video(self, job_id: str, video_file: str) -> Path:
        """Download a job's video blob to the staging area and return its path.

        The blob lives at ``videos/{job_id}/{video_file}``. Idempotent: a
        present file whose size matches the blob is reused. The local path is
        ``staging/videos/{job_id}/{video_file}`` (scoped per job so two jobs'
        videos never collide).
        """
        if (
            not job_id
            or any(part in str(job_id) for part in ("/", "\\", ".."))
            or not self._is_filename(video_file)
        ):
            raise ValueError("Invalid job id or video file")
        dest = self._child_path(self._videos_dir(), str(job_id), video_file)
        container = self._settings.blob.video_container
        key = keys.video_key(job_id, video_file)

        if dest.is_file():
            # Reuse if the staged copy's size matches the blob (or the blob
            # size is unknown — trust the local file).
            blob_size = self._client.get_size(container, key)
            if blob_size is None or dest.stat().st_size == blob_size:
                return dest
            dest.unlink(missing_ok=True)  # stale/partial — re-download

        self._client.download(container, key, dest)
        return dest

    def unstage_video(self, job_id: str, video_file: str) -> None:
        if job_id and video_file:
            if (
                any(part in str(job_id) for part in ("/", "\\", ".."))
                or not self._is_filename(video_file)
            ):
                raise ValueError("Invalid job id or video file")
            self._child_path(self._videos_dir(), str(job_id), video_file).unlink(missing_ok=True)

    @staticmethod
    def _is_filename(value: str) -> bool:
        return bool(value) and value not in {".", ".."} and "/" not in value and "\\" not in value

    def stage_video_legacy(self, video_file: str) -> Path:
        """Download a legacy (job-less) top-level video blob to staging.

        Legacy job-less blobs live at the container top level
        (``videos/{video_file}``) rather than under a job folder. The local
        copy is ``staging/videos/{video_file}``.
        """
        if not self._is_filename(video_file):
            raise ValueError("Invalid video file")
        dest = self._child_path(self._videos_dir(), video_file)
        container = self._settings.blob.video_container
        key = keys.legacy_video_key(video_file)

        if dest.is_file():
            blob_size = self._client.get_size(container, key)
            if blob_size is None or dest.stat().st_size == blob_size:
                return dest
            dest.unlink(missing_ok=True)  # stale/partial — re-download

        self._client.download(container, key, dest)
        return dest

    def unstage_video_legacy(self, video_file: str) -> None:
        if video_file:
            if not self._is_filename(video_file):
                raise ValueError("Invalid video file")
            self._child_path(self._videos_dir(), video_file).unlink(missing_ok=True)

    # -- datasets -----------------------------------------------------------

    def stage_dataset(self, job_id: str) -> Path:
        """Download a job's dataset prefix to the staging area.

        Idempotent per-file: files already present with a matching size are
        skipped. Returns the local dataset directory.
        """
        if not job_id or any(part in job_id for part in ("/", "\\", "..")):
            raise ValueError("Invalid job id")
        container = self._settings.blob.dataset_container
        prefix = keys.dataset_prefix(job_id)
        dest_dir = self._datasets_dir() / str(job_id)
        self.stage_prefix(container, prefix, dest_dir)
        return dest_dir

    def stage_prefix(
        self, container: str, prefix: str, dest_dir: Path, include: Callable[[str], bool] | None = None
    ) -> int:
        """Synchronize a Blob prefix into bounded scratch and return file count.

        ``include`` (a test on the path relative to ``prefix``) limits the copy to
        the files a job really needs; files it skips are neither downloaded nor
        removed locally.
        """
        root = dest_dir.resolve()
        root.mkdir(parents=True, exist_ok=True)
        blobs = self._client.list_blobs(container, prefix)
        remote_names: set[str] = set()
        for blob in blobs:
            name = str(blob["name"])
            if not name.startswith(prefix):
                continue
            relative = PurePosixPath(name[len(prefix):])
            if not relative.parts or relative.is_absolute() or ".." in relative.parts:
                continue
            target = root.joinpath(*relative.parts)
            if not target.resolve().is_relative_to(root):
                continue
            if include is not None and not include(relative.as_posix()):
                continue
            remote_names.add(relative.as_posix())
            modified = blob.get("last_modified")
            remote_mtime = modified.timestamp() if modified is not None else None
            if target.is_file() and target.stat().st_size == blob["size"]:
                if remote_mtime is None or target.stat().st_mtime >= remote_mtime - 1:
                    if remote_mtime is not None:
                        os.utime(target, (remote_mtime, remote_mtime))
                    continue
            self._client.download(container, name, target)
            if remote_mtime is not None:
                os.utime(target, (remote_mtime, remote_mtime))

        if include is None:
            for local in root.rglob("*"):
                if local.is_file() and local.relative_to(root).as_posix() not in remote_names:
                    local.unlink()
        return len(remote_names)

    def publish_directory(
        self,
        container: str,
        prefix: str,
        source_dir: Path,
        *,
        delete_missing: bool = True,
        delete_paths: tuple[str, ...] = (),
    ) -> int:
        """Synchronize a local worker output directory to a Blob prefix.

        ``delete_missing`` (default, used by the GPU workers that own the
        whole dataset) removes remote blobs that are absent locally. API-side
        review flows pass ``False`` so a partially staged local copy can never
        prune the real dataset, and name the few blobs they really want gone
        in ``delete_paths`` (relative to ``prefix``).
        """
        root = source_dir.resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Local artifact directory does not exist: {source_dir}")

        files = [path for path in root.rglob("*") if path.is_file()]
        expected = {
            f"{prefix}{path.relative_to(root).as_posix()}": path
            for path in files
        }
        remote = {
            item["name"]: item
            for item in self._client.list_blobs(container, prefix)
        }

        if delete_missing:
            for name in remote.keys() - expected.keys():
                self._client.delete(container, name)
        for relative in delete_paths:
            name = f"{prefix}{relative}"
            if name in remote and name not in expected:
                self._client.delete(container, name)

        uploaded = 0
        for name, path in expected.items():
            stat = path.stat()
            existing = remote.get(name)
            modified = existing.get("last_modified") if existing else None
            if (
                existing is not None
                and existing["size"] == stat.st_size
                and modified is not None
                and stat.st_mtime <= modified.timestamp()
            ):
                continue
            content_type, _ = mimetypes.guess_type(path.name)
            with path.open("rb") as stream:
                self._client.upload_stream(
                    stream,
                    container,
                    name,
                    content_type=content_type,
                    size_hint=stat.st_size,
                )
            uploaded += 1
        return uploaded

    def publish_file(self, container: str, key: str, source: Path) -> int:
        """Publish one changed file without transferring its sibling artifacts."""
        stat = source.stat()
        content_type, _ = mimetypes.guess_type(source.name)
        with source.open("rb") as stream:
            return self._client.upload_stream(
                stream,
                container,
                key,
                content_type=content_type,
                size_hint=stat.st_size,
            )

    def unstage_dataset(self, job_id: str) -> None:
        dest_dir = self._datasets_dir() / str(job_id)
        if dest_dir.is_dir():
            shutil.rmtree(dest_dir, ignore_errors=True)

    # -- cleanup ------------------------------------------------------------

    def cleanup_expired(self, max_age_hours: int | None = None) -> int:
        """Remove staged files older than ``max_age_hours``. Best-effort.

        Called at startup only (never mid-job). Returns the number of files
        removed. A failure here must not prevent boot.
        """
        hours = max_age_hours if max_age_hours is not None else self._settings.blob.staging_max_age_hours
        cutoff = time.time() - hours * 3600
        removed = 0
        if not self._root.is_dir():
            return 0
        for path in self._root.rglob("*"):
            try:
                if path.is_file() and path.stat().st_mtime < cutoff:
                    path.unlink()
                    removed += 1
            except OSError:
                continue
        # Drop now-empty directories (bottom-up).
        for path in sorted((p for p in self._root.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
            try:
                if not any(path.iterdir()):
                    path.rmdir()
            except OSError:
                continue
        if removed:
            logger.info("Staging cleanup removed %d expired file(s)", removed)
        return removed


__all__ = ["StagingArea"]
