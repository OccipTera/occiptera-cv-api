"""Blob key layout — the single place every blob key is built or parsed.

Keys are **container-relative**: the container name (``source-videos``,
``tracking-datasets``, or ``training-artifacts``) is never part of the key.

The key scheme (plan §2.2, job-anchored):

    {job_id}/{guid}.mp4                        # a job's active video
    {job_id}/{guid}.mp4.jpg                     # the video's first-frame thumbnail
    {job_id}/removed/{guid}.mp4                # a job's replaced videos
    {job_id}/masks/000001_obj1.png             # dataset files
    {job_id}/labels/000001.txt
    {job_id}/previews/000001.jpg
    {job_id}/review/box_overrides.json
    {job_id}/objects.json
    {job_id}/annotations.xml
    {run_id}/input/...                          # prepared training dataset
    {run_id}/models/best.pt

Videos are anchored to their job: the blob key is ``{job_id}/{guid}``
where ``guid`` is a random filename (the ``videos``-table RowKey and the job's
``videoFile``). The original upload filename is display metadata only — it is
never part of the key. A job's active video is always
``{job_id}/{job.video_file}``; a re-upload moves the old blob under
``{job_id}/removed/``.

Legacy rows (pre job-anchoring) stored a bare ``{video_id}`` key at the
container top level and a ``video_path`` on the job.
``normalize_video_id`` reduces a stored path/URL to its bare filename so the
one-time boot migration can relocate those blobs.
"""

from __future__ import annotations

from pathlib import PurePosixPath
from urllib.parse import urlparse

# Sub-folder inside a job's video folder for replaced (superseded) videos.
REMOVED_DIR = "removed"


def video_key(job_id: str, video_file: str) -> str:
    """Container-relative key for a job's active video (``{job_id}/{video_file}``)."""
    return f"{job_id}/{video_file}"


def removed_video_key(job_id: str, video_file: str) -> str:
    """Container-relative key for a job's replaced video (``{job_id}/removed/{video_file}``)."""
    return f"{job_id}/{REMOVED_DIR}/{video_file}"


def thumbnail_key(job_id: str, video_file: str) -> str:
    """Container-relative key for a job's first-frame thumbnail (``{job_id}/{video_file}.jpg``).

    Mirrors :func:`video_key` so the thumbnail is trivially derivable from the
    job's ``video_file`` and dies with the video.
    """
    return f"{job_id}/{video_file}.jpg"


def scrub_key(job_id: str, video_file: str) -> str:
    """Container-relative key for the timeline preview sprite (``{job_id}/{video_file}.sprite.jpg``)."""
    return f"{job_id}/{video_file}.sprite.jpg"


def legacy_video_key(video_id: str) -> str:
    """Container-relative key for a pre job-anchoring upload (``{video_id}``).

    Used only by the boot migration to locate old blobs before moving them.
    """
    return video_id


def dataset_prefix(job_id: str) -> str:
    """Container-relative prefix for a job's dataset (``{job_id}/``)."""
    return f"{job_id}/"


def dataset_key(job_id: str, rel_path: str) -> str:
    """Container-relative key for one dataset file (``{job_id}/{rel_path}``)."""
    rel = rel_path.replace("\\", "/").lstrip("/")
    return f"{job_id}/{rel}"


def version_prefix(job_id: str, version_id: str) -> str:
    """Container-relative prefix of one frozen dataset version (``{job_id}/{version_id}/``)."""
    return f"{job_id}/{version_id}/"


def version_key(job_id: str, version_id: str, rel_path: str) -> str:
    """Container-relative key for one file of a dataset version."""
    rel = rel_path.replace("\\", "/").lstrip("/")
    return f"{job_id}/{version_id}/{rel}"


def training_prefix(run_id: str) -> str:
    """Container-relative prefix for a training run (``{run_id}/``)."""
    return f"{run_id}/"


def training_key(run_id: str, rel_path: str) -> str:
    """Container-relative key for one training artifact (``{run_id}/{rel_path}``)."""
    rel = rel_path.replace("\\", "/").lstrip("/")
    return f"{run_id}/{rel}"


def normalize_video_id(path_or_url: str) -> str:
    """Reduce a stored video reference to its bare filename (the video_id).

    Accepts a bare filename, a local filesystem path (``/opt/uploads/clip.mp4``
    or ``C:\\uploads\\clip.mp4``), or an http(s) URL
    (``http://host/uploads/clip.mp4``). All reduce to the final path segment,
    which is the ``videos`` RowKey and the blob key suffix.
    """
    if not path_or_url:
        return ""
    value = path_or_url.strip()
    if value.startswith(("http://", "https://")):
        value = urlparse(value).path
    # PurePosixPath handles both / and \ separators and strips query/fragments
    # already removed by urlparse.
    name = PurePosixPath(value.replace("\\", "/")).name
    return name



__all__ = [
    "REMOVED_DIR",
    "video_key",
    "removed_video_key",
    "scrub_key",
    "thumbnail_key",
    "legacy_video_key",
    "dataset_prefix",
    "version_prefix",
    "version_key",
    "dataset_key",
    "training_prefix",
    "training_key",
    "normalize_video_id",
]
