"""What a run may read and write through the artifact broker, and who may be asked for it.

The scope is never decided here: it is the workload's declaration (core's ``scope_for`` over its ``artifacts`` templates),
evaluated over the run's **request document** that the API itself wrote, never over anything the worker sends. This module
adds three things: the logical-to-real container mapping, the rule that every job a name points into belongs to the run's
user (a template can narrow access, never widen it beyond what the user could already do), and a short cache per attempt.

Every failure closes: an unknown container, a name outside the scope, a name that is not in normal form, a job the user does
not own, a kind without an artifact declaration all raise :class:`ArtifactScopeError`, and the whole request is refused.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

from cvf_core.auth.ownership import user_owns_job
from cvf_core.domain import workloads
from cvf_core.domain.models import User
from cvf_core.domain.workloads import Scope, scope_for
from cvf_core.settings.tunables import get_tunables
from occiplab_api.dispatch.runs import RunRecord

Mode = Literal["read", "write"]

# The names a worker uses for the containers (the same on every deployment); the API maps them to the configured ones.
LOGICAL_CONTAINERS = ("videos", "datasets", "dataset-versions", "training", "requests")
# Containers whose names start with a job id: the run's user must own that job.
_JOB_SCOPED = frozenset({"videos", "datasets", "dataset-versions"})

MAX_NAMES = 500
MAX_NAME_LENGTH = 1024
SCOPE_CACHE_SECONDS = 60.0


class ArtifactScopeError(Exception):
    """The request names something outside the run's scope (HTTP 403, ``worker.artifact_scope``)."""


def real_container(logical: str, blob_settings: Any) -> str:
    """The configured container for a logical name; anything else is refused."""
    mapping = {
        "videos": blob_settings.video_container,
        "datasets": blob_settings.dataset_container,
        "dataset-versions": blob_settings.dataset_version_container,
        "training": blob_settings.training_container,
        "requests": get_tunables().job_requests_container,
    }
    if logical not in mapping:
        raise ArtifactScopeError("unknown container")
    return str(mapping[logical])


@dataclass
class _Entry:
    scope: Scope
    expires: float
    owned_jobs: dict[str, bool] = field(default_factory=dict)


class ArtifactAccess:
    """Checks names against a run's scope. One per API process; the cache is per attempt and claim."""

    def __init__(self, runs: Any, jobs: Any, datasets: Any = None, *, disabled_mode: bool = False,
                 clock=time.monotonic) -> None:
        self._runs = runs
        self._jobs = jobs
        self._datasets = datasets
        self._disabled = disabled_mode
        self._clock = clock
        self._cache: dict[tuple[str, str, int], _Entry] = {}

    async def _entry(self, run: RunRecord) -> _Entry:
        key = (run.job_id, run.attempt_id, run.dequeue_count)
        now = self._clock()
        entry = self._cache.get(key)
        if entry is not None and entry.expires > now:
            return entry
        descriptor = workloads.descriptor(run.kind)
        if not descriptor.offloadable or descriptor.artifacts is None:
            raise ArtifactScopeError("this kind of run has no artifact scope")
        request = await self._runs.read_request(run)
        # ``run_id`` is the attempt id: a training run reuses its own run id as its attempt id.
        entry = _Entry(scope_for(run.kind, request, run.job_id, run.attempt_id), now + SCOPE_CACHE_SECONDS)
        if len(self._cache) > 2000:  # a runaway guard: keep the newest half
            for stale in sorted(self._cache, key=lambda k: self._cache[k].expires)[:1000]:
                self._cache.pop(stale, None)
        self._cache[key] = entry
        return entry

    async def _user_owns(self, run: RunRecord, entry: _Entry, job_id: str) -> bool:
        cached = entry.owned_jobs.get(job_id)
        if cached is not None:
            return cached
        user = User(user_id=run.user_id, display_name="", email="")
        job = await self._jobs.get_job(job_id)
        if job is not None:
            owned = user_owns_job(user, job, self._disabled)
        else:
            # A job deleted with its data kept (a published dataset still names it): the dataset's owner still has access.
            owned = False
            if self._datasets is not None:
                try:
                    datasets = await self._datasets.list_for_user(user)
                except RuntimeError:  # no dataset repository configured: nothing proves ownership, so refuse
                    datasets = []
                for dataset in datasets:
                    if job_id in dataset.get("sourceJobIds", []):
                        owned = True
                        break
        entry.owned_jobs[job_id] = owned
        return owned

    @staticmethod
    def _validate_names(names: list[str]) -> None:
        if not names or len(names) > MAX_NAMES:
            raise ArtifactScopeError("a request names between 1 and 500 blobs")
        for name in names:
            if not isinstance(name, str) or not name or len(name) > MAX_NAME_LENGTH or "\x00" in name:
                raise ArtifactScopeError("bad name")

    async def check(self, run: RunRecord, logical: str, names: list[str], mode: Mode) -> None:
        """Pass silently when every name is inside the run's scope and its jobs belong to the run's user; raise otherwise."""
        if logical not in LOGICAL_CONTAINERS:
            raise ArtifactScopeError("unknown container")
        self._validate_names(names)
        entry = await self._entry(run)
        for name in names:
            if not entry.scope.allows(logical, name, mode):
                raise ArtifactScopeError("outside the run's scope")
        if logical in _JOB_SCOPED:
            for job_id in {name.split("/", 1)[0] for name in names}:
                if not await self._user_owns(run, entry, job_id):
                    raise ArtifactScopeError("outside the run's scope")

    async def check_prefix(self, run: RunRecord, logical: str, prefix: str) -> Scope:
        """A listing's prefix: it must start inside a job the user owns. The caller keeps only the items the scope allows
        to read, so a listing never reveals a name the run could not also be given a link for."""
        if logical not in LOGICAL_CONTAINERS:
            raise ArtifactScopeError("unknown container")
        self._validate_names([prefix])
        entry = await self._entry(run)
        if logical in _JOB_SCOPED:
            job_id = prefix.split("/", 1)[0]
            if not job_id or not await self._user_owns(run, entry, job_id):
                raise ArtifactScopeError("outside the run's scope")
        return entry.scope


__all__ = [
    "ArtifactAccess", "ArtifactScopeError", "LOGICAL_CONTAINERS", "MAX_NAMES", "SCOPE_CACHE_SECONDS", "real_container",
]
