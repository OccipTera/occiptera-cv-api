"""``/api/v1/me`` and ``/api/v1/auth/config`` — who is calling, and how to sign in.

Replaces ``/api/auth/me``, ``/api/auth/profile`` (the same thing twice),
``/api/auth/mode`` and ``POST /tracking/jobs/{id}/access``. Only public fields of
a user are ever returned.
"""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from fastapi import APIRouter, Depends, Request, Response
from pydantic import Field, StrictBool, ValidationError, field_validator

from cvf_core.domain.models import User
from occiplab_api.activity import epoch_progress, run_view
from occiplab_api.api.schemas import CamelModel, Placement, StrictRequest, placement_view
from occiplab_api.auth.access import require_job_access
from occiplab_api.dependencies import get_current_user, get_job_service

router = APIRouter(prefix="/api/v1", tags=["Me"])


class Me(CamelModel):
    user_id: int
    display_name: str
    email: str | None = None
    status: str
    created_at: str | None = None


class UpdateMe(StrictRequest):
    display_name: str = Field(min_length=1, max_length=200)

    @field_validator("display_name")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("display_name must not be blank")
        return stripped


class AuthConfig(CamelModel):
    """What a browser needs to sign in. Nothing here is secret."""

    mode: str
    authority: str | None = None
    client_id: str | None = None
    scopes: list[str] = Field(default_factory=list)


class TrainingDefaults(StrictRequest):
    epochs: int | None = Field(default=None, ge=1, le=1000)
    batch_size: int | None = Field(default=None, ge=1, le=256)
    image_size: int | None = Field(default=None, ge=32, le=2048)
    preset: Literal["fast", "balanced", "best"] | None = None


# The notification kinds a person can choose to be told about, in the panel.
NotificationKind = Literal[
    "tracking", "quality", "publish", "training", "evaluation", "export", "prediction", "upload"
]


class NotificationChoice(StrictRequest):
    """One notification kind's delivery: the in-app bell and the browser."""

    bell: StrictBool
    browser: StrictBool


def _is_compute_choice(choice: str) -> bool:
    """``cloud``, ``machine``, ``machine:<id>`` or ``machine:<id>:<deviceId>``: the device id is the GPU's uuid."""
    import re

    from occiplab_api.compute.devices import DEVICE_ID_MAX, DEVICE_ID_PATTERN

    if choice in ("cloud", "machine"):
        return True
    if not choice.startswith("machine:"):
        return False
    machine_id, sep, device_id = choice[len("machine:"):].partition(":")
    if not 1 <= len(machine_id) <= 64:
        return False
    return not sep or (len(device_id) <= DEVICE_ID_MAX and re.fullmatch(DEVICE_ID_PATTERN, device_id) is not None)


class Preferences(StrictRequest):
    """Interface choices that follow you between browsers. Every field is optional;
    ``PATCH`` changes only the fields you send."""

    theme: str | None = Field(default=None, pattern="^(light|dark|system)$")
    class_palette: list[str] | None = Field(default=None, max_length=32)
    training_defaults: TrainingDefaults | None = None
    terminal_dock_collapsed: bool | None = None
    # The remembered "where to run" choice per workload kind (the cloud, or one of
    # the user's machines). Keys are offloadable kinds, values "cloud", "machine" (any of
    # them), "machine:<id>" (one machine) or "machine:<id>:<deviceId>" (one GPU of it).
    compute_targets: dict[str, str] | None = None
    side_panel: Literal["open", "collapsed"] | None = None
    # The tools pinned to the side panel: 0 to 3 different ids. An empty list is a
    # real value: it clears the pins (the list sent replaces the saved one).
    pinned_tools: list[Literal["train", "evaluate", "export", "try", "compare"]] | None = Field(default=None, max_length=3)
    run_first: Literal["last", "cloud", "machine"] | None = None
    # Per notification kind, whether the bell and the browser are wanted.
    notifications: dict[NotificationKind, NotificationChoice] | None = None

    @field_validator("pinned_tools")
    @classmethod
    def _pinned_tools(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and len(set(value)) != len(value):
            raise ValueError("pinnedTools ids must be different")
        return value

    @field_validator("class_palette")
    @classmethod
    def _colours(cls, value: list[str] | None) -> list[str] | None:
        import re

        if value is not None and any(not re.fullmatch(r"#[0-9a-fA-F]{6}", c) for c in value):
            raise ValueError("class_palette entries must be #rrggbb colours")
        return value

    @field_validator("compute_targets")
    @classmethod
    def _compute_targets(cls, value: dict[str, str] | None) -> dict[str, str] | None:
        if value is None:
            return value
        from cvf_core.domain import workloads
        from cvf_core.queue.messages import JobKind

        for kind, choice in value.items():
            try:
                job_kind = JobKind(kind)
            except ValueError:
                raise ValueError(f"computeTargets key {kind!r} is not a workload kind") from None
            if not workloads.offloadable(job_kind):
                raise ValueError(f"computeTargets key {kind!r} cannot run on a machine")
            if not _is_compute_choice(choice):
                raise ValueError(
                    f"computeTargets[{kind}] must be 'cloud', 'machine', 'machine:<id>' or 'machine:<id>:<deviceId>'"
                )
        return value


def _me(user: User) -> Me:
    return Me(**user.to_public_dict())


@router.get("/me", response_model=Me, operation_id="me_get", summary="The signed-in user")
async def get_me(user: User = Depends(get_current_user)) -> Me:
    return _me(user)


@router.patch("/me", response_model=Me, operation_id="me_update", summary="Change your display name")
async def update_me(body: UpdateMe, request: Request, user: User = Depends(get_current_user)) -> Me:
    updated = await request.app.state.container.services["user"].update_profile(
        user.user_id, display_name=body.display_name
    )
    return _me(updated)


def clean_preferences(saved: dict[str, Any]) -> dict[str, Any]:
    """Drop the saved values this API version cannot use, so a reader never sees one.

    A rolled-back API reads a newer API's saved fields without failing: unknown
    top-level keys (``activitySeenAt`` among them) go, a broken value goes, and a
    broken entry of ``computeTargets``, ``trainingDefaults`` or ``notifications``
    goes while the good ones stay. Never raises.
    """
    known = {info.alias for info in Preferences.model_fields.values()}
    cleaned: dict[str, Any] = {}
    for key, value in saved.items():
        if key not in known or value is None:
            continue
        if key in ("computeTargets", "trainingDefaults", "notifications"):
            if not isinstance(value, dict):
                continue
            entries: dict[str, Any] = {}
            for entry_key, entry_value in value.items():
                if key == "notifications" and isinstance(entry_value, dict):
                    # Keys other than bell and browser are dropped, not refused.
                    entry_value = {k: v for k, v in entry_value.items() if k in ("bell", "browser")}
                try:
                    Preferences.model_validate({key: {entry_key: entry_value}})
                except ValidationError:
                    continue
                entries[entry_key] = entry_value
            if entries:
                cleaned[key] = entries
            continue
        try:
            Preferences.model_validate({key: value})
        except ValidationError:
            continue
        cleaned[key] = value
    return cleaned


async def saved_preferences(request: Request, user_id: int) -> dict[str, Any]:
    """The caller's saved preferences, cleaned (see :func:`clean_preferences`).

    The one way readers get saved preferences: ``GET``/``PATCH /me/preferences``
    and the routes that read the remembered "where to run" choice.
    """
    saved = await request.app.state.container.services["user"].get_preferences(user_id)
    return clean_preferences(saved)


@router.get("/me/preferences", response_model=Preferences, response_model_exclude_none=True,
            operation_id="me_preferencesGet", summary="Your saved interface preferences")
async def get_preferences(request: Request, user: User = Depends(get_current_user)) -> Preferences:
    return Preferences.model_validate(await saved_preferences(request, user.user_id))


@router.patch("/me/preferences", response_model=Preferences, response_model_exclude_none=True,
              operation_id="me_preferencesUpdate", summary="Change some of your interface preferences")
async def update_preferences(body: Preferences, request: Request,
                             user: User = Depends(get_current_user)) -> Preferences:
    service = request.app.state.container.services["user"]
    saved = await saved_preferences(request, user.user_id)
    patch = body.model_dump(exclude_none=True, by_alias=True)
    merged = {**saved, **patch}
    if "computeTargets" in patch:
        merged["computeTargets"] = {**(saved.get("computeTargets") or {}), **patch["computeTargets"]}
    if "notifications" in patch:
        merged["notifications"] = {**(saved.get("notifications") or {}), **patch["notifications"]}
    return Preferences.model_validate(await service.set_preferences(user.user_id, merged))


@router.put("/me/recent-jobs/{job_id}", status_code=204, dependencies=[Depends(require_job_access)],
            operation_id="me_openJob", summary="Record that you opened a job")
async def open_job(job_id: str, request: Request, user: User = Depends(get_current_user)) -> Response:
    """Moves the job to the top of your recent list. Safe to repeat."""
    await get_job_service(request).mark_accessed(job_id)
    return Response(status_code=204)


@router.get("/auth/config", response_model=AuthConfig, response_model_exclude_none=True, operation_id="auth_config",
            summary="How to sign in (public)")
async def auth_config(request: Request) -> AuthConfig:
    """The sign-in mode and, when sign-in is on, the identity provider details the
    browser needs. Public, because the browser asks before it has a token."""
    auth = request.app.state.container.settings.auth
    if auth.mode != "oidc":
        return AuthConfig(mode=auth.mode)
    scope = auth.required_scope
    audience = (auth.api_audience or "").rstrip("/")
    return AuthConfig(
        mode=auth.mode,
        authority=auth.issuers[0] if auth.issuers else None,
        client_id=auth.client_id,
        scopes=[f"{audience}/{scope}" if audience else scope] if scope else [],
    )


class Activity(CamelModel):
    """One background run, in the same shape ``GET /jobs/{id}/runs`` sends
    (``activity.run_view`` is the single definition of a run on the wire)."""

    run_id: str = ""
    job_id: str
    kind: str
    state: str
    percent: float = 0.0
    stage: str | None = None
    current_frame: int | None = None
    total_frames: int | None = None
    queue_position: int | None = None
    queued_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    ended: bool = False
    cancellable: bool = False
    # For training, export and evaluation: the dataset version the run works on, so "Open" can go to its page. None for other kinds.
    dataset_id: str | None = None
    version_id: str | None = None
    # For a publish: the dataset it goes to and the name of the version it makes.
    dataset_name: str | None = None
    version_name: str | None = None
    # What people call the job this run belongs to.
    job_name: str | None = None
    # Where the run works (None for the cloud) and, for training, the epoch it is at. All optional: an old client ignores them.
    placement: Placement | None = None
    epoch: int | None = None
    total_epochs: int | None = None


class ActivityList(CamelModel):
    items: list[Activity]


def _entry(run: Any, machines: list[Any] | None = None) -> dict[str, Any] | None:
    view = run_view(run)
    if view is None:
        return None
    return {**view, "run_id": run.attempt_id, "placement": placement_view(run, machines)}


async def _epochs(container: Any, run: Any) -> dict[str, Any]:
    """``epoch`` and ``totalEpochs`` of a training run; the total is the API's own figure (the run's settings), the epoch the worker's."""
    if run is None:
        return {}
    row = await container.services["training"].run_row(run.attempt_id)
    settings = (row or {}).get("settings")
    epoch, total = epoch_progress(run, settings.get("epochs") if isinstance(settings, dict) else None)
    return {"epoch": epoch, "total_epochs": total}


async def _with_job_name(request: Request, entry: dict[str, Any]) -> dict[str, Any]:
    jobs = request.app.state.container.services["job"]
    job = await jobs.get_job(entry["jobId"])
    if job is None:
        return entry
    await jobs.ensure_names([job])
    return {**entry, "job_name": jobs.display_name(job)}


async def _with_version(request: Request, entry: dict[str, Any], run: Any = None) -> dict[str, Any]:
    """Add the job's name, and the dataset and version a training, export or evaluation run works on."""
    entry = await _with_job_name(request, entry)
    if entry["kind"] not in ("training", "export", "evaluation"):
        return entry
    container = request.app.state.container
    job_id, run_id = entry["jobId"], entry["run_id"]
    if entry["kind"] == "training":
        entry = {**entry, **await _epochs(container, run)}
    if entry["kind"] == "evaluation":
        # An evaluation's record names its dataset and version itself (the run id is the evaluation id).
        if container.blob_client is None:
            return entry
        from occiplab_api import model_evaluations

        record = await asyncio.to_thread(
            model_evaluations.read_record, container.blob_client, container.settings.blob.training_container, job_id, run_id,
        )
        if not record or not record.get("versionId"):
            return entry
        return {**entry, "version_id": record["versionId"], "dataset_id": record.get("datasetId") or None}
    version_id: str | None = None
    if entry["kind"] == "training":
        for run in await container.services["training"].list_runs(job_ids={job_id}):
            if run["runId"] == run_id:
                version_id = run.get("versionId")
    elif container.blob_client is not None:
        from occiplab_api import exports

        records = await asyncio.to_thread(
            exports.read_records, container.blob_client, container.settings.blob.training_container, job_id,
        )
        version_id = next((r.get("versionId") for r in records if r.get("exportId") == run_id), None)
    if not version_id:
        return entry
    version = await container.services["versions"].get(job_id, version_id)
    return {**entry, "version_id": version_id, "dataset_id": (version or {}).get("datasetId") or None}


@router.get("/me/activity", response_model=ActivityList, operation_id="me_activity",
            summary="Everything of yours that is running in the background")
async def my_activity(request: Request, user: User = Depends(get_current_user)) -> ActivityList:
    """One entry per waiting or running piece of work (tracking, training, quality check, re-anchor, export, publish), across all your jobs.

    Only what is running: what ended is a notification (``GET /me/notifications``). The web app reads this again when the live stream says
    ``activity.changed``, not on a timer."""
    container = request.app.state.container
    runs = container.services.get("runs")
    active = await runs.list_active_runs(user.user_id) if runs is not None else []
    machines = []
    compute = container.services.get("compute")
    if compute is not None and any(r.on_machine for r in active):
        machines = await compute.list_machines(user.user_id)
    items = []
    for run in active:
        entry = _entry(run, machines)
        if entry is not None:
            items.append(await _with_version(request, entry, run))
    # Publishes are background tasks of this API process (not dispatched runs): the version service tracks the waiting and building ones.
    items += [await _with_job_name(request, e) for e in container.services["versions"].publish_activity(user.user_id)]
    return ActivityList(items=[Activity(**e) for e in items])
