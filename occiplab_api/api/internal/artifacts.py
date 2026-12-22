"""The artifact broker routes: signed links for the blobs a run may read or write.

A worker on a user's machine holds no storage credential: every read and write
goes through a short-lived link the API signs for that run only. What a run may
touch is never decided here — the run's workload descriptor says so and the
scope module checks it over the run's request document (written by the API,
never by the worker). These routes take a worker's request, run it through the
check, and answer; a name outside the scope refuses the whole request (403,
``worker.artifact_scope``), and the offending name is never echoed.

The worker never gets delete or list rights: deletes are done by the API for
names the run may write, and a listing returns only the names the run may read.
Excluded from the public OpenAPI like the rest of the worker API.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import Field

from cvf_core.domain.state_machine import TERMINAL
from occiplab_api.api.internal.worker import authorize_run, get_run_service, require_worker
from occiplab_api.api.schemas import CamelModel, StrictRequest
from occiplab_api.compute.artifact_links import LinkIssuer, LinkLimitReached
from occiplab_api.compute.artifact_scope import ArtifactAccess, ArtifactScopeError, real_container
from occiplab_api.compute.run_token import RunTokenClaims
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.dispatch.service import RunNotFound, RunService

logger = logging.getLogger(__name__)

# A listing page: large enough to page a full dataset in a handful of calls, small
# enough to keep one response quick.
MAX_LIST_PAGE = 5000

router = APIRouter(prefix="/internal/v1/worker", include_in_schema=False, tags=["Worker"])


def get_artifact_access(request: Request) -> ArtifactAccess:
    service = request.app.state.container.services.get("artifact_access")
    if service is None:
        raise HTTPException(status_code=503, detail="Machines are not enabled.")
    return service


def get_artifact_links(request: Request) -> LinkIssuer:
    service = request.app.state.container.services.get("artifact_links")
    if service is None:
        raise HTTPException(status_code=503, detail="Machines are not enabled.")
    return service


def get_blob_client(request: Request) -> Any:
    blob = request.app.state.container.blob_client
    if blob is None:
        raise HTTPException(status_code=503, detail="Storage is temporarily unavailable.")
    return blob


class NamesRequest(StrictRequest):
    container: str = Field(min_length=1, max_length=100)
    names: list[str] = Field(min_length=1, max_length=500)


class ListRequest(StrictRequest):
    container: str = Field(min_length=1, max_length=100)
    # Empty lists the whole container; the scope still limits what comes back.
    prefix: str = Field(default="", max_length=1024)
    cursor: str | None = Field(default=None, max_length=1024)


class LinkResponse(CamelModel):
    links: dict[str, str]
    expires_at: str


class DeleteResponse(CamelModel):
    deleted: int


class ListItem(CamelModel):
    name: str
    size: int
    last_modified: str
    etag: str | None = None


class ListResponse(CamelModel):
    items: list[ListItem]
    next: str | None = None


async def _run_for(service: RunService, claims: RunTokenClaims | None,
                   job_id: str, attempt_id: str) -> RunRecord:
    """The run the caller acts on: the token's run, or the run the caller names.

    A run that is gone is a 404 (the same as every other worker route); a run
    that has ended is a 409 — a finished run asks for no more links.
    """
    _, held = await authorize_run(claims, service, job_id, attempt_id, "")
    if held is not None:
        run = held
    else:
        try:
            run = await service.get(job_id, attempt_id)
        except RunNotFound as exc:
            raise HTTPException(status_code=404, detail="Run not found") from exc
    if run.state in TERMINAL:
        raise HTTPException(status_code=409, detail="The run has ended.")
    return run


def _scope_error(exc: ArtifactScopeError) -> HTTPException:
    # The whole request is refused; the reason stays generic so the answer
    # never names the blob the worker asked for.
    logger.info("Artifact request refused by the run's scope")
    return HTTPException(status_code=403, detail="worker.artifact_scope")


@router.post("/jobs/{job_id}/attempts/{attempt_id}/artifacts:read", response_model=LinkResponse)
async def artifacts_read(job_id: str, attempt_id: str, body: NamesRequest, request: Request,
                         claims: RunTokenClaims | None = Depends(require_worker),
                         service: RunService = Depends(get_run_service),
                         access: ArtifactAccess = Depends(get_artifact_access),
                         links: LinkIssuer = Depends(get_artifact_links)) -> LinkResponse:
    run = await _run_for(service, claims, job_id, attempt_id)
    try:
        await access.check(run, body.container, body.names, "read")
    except ArtifactScopeError as exc:
        raise _scope_error(exc) from exc
    container = real_container(body.container, request.app.state.container.settings.blob)
    try:
        link_map, expires_at = await links.sign(f"{job_id}/{attempt_id}", container, body.names, "read")
    except LinkLimitReached as exc:
        raise HTTPException(status_code=429, detail="Too many links for this run.") from exc
    return LinkResponse(links=link_map, expires_at=expires_at)


@router.post("/jobs/{job_id}/attempts/{attempt_id}/artifacts:write", response_model=LinkResponse)
async def artifacts_write(job_id: str, attempt_id: str, body: NamesRequest, request: Request,
                          claims: RunTokenClaims | None = Depends(require_worker),
                          service: RunService = Depends(get_run_service),
                          access: ArtifactAccess = Depends(get_artifact_access),
                          links: LinkIssuer = Depends(get_artifact_links)) -> LinkResponse:
    run = await _run_for(service, claims, job_id, attempt_id)
    try:
        await access.check(run, body.container, body.names, "write")
    except ArtifactScopeError as exc:
        raise _scope_error(exc) from exc
    container = real_container(body.container, request.app.state.container.settings.blob)
    try:
        link_map, expires_at = await links.sign(f"{job_id}/{attempt_id}", container, body.names, "write")
    except LinkLimitReached as exc:
        raise HTTPException(status_code=429, detail="Too many links for this run.") from exc
    return LinkResponse(links=link_map, expires_at=expires_at)


@router.post("/jobs/{job_id}/attempts/{attempt_id}/artifacts:delete", response_model=DeleteResponse)
async def artifacts_delete(job_id: str, attempt_id: str, body: NamesRequest, request: Request,
                           claims: RunTokenClaims | None = Depends(require_worker),
                           service: RunService = Depends(get_run_service),
                           access: ArtifactAccess = Depends(get_artifact_access),
                           blob: Any = Depends(get_blob_client)) -> DeleteResponse:
    run = await _run_for(service, claims, job_id, attempt_id)
    # A worker may delete only what it may write; the delete itself is done by
    # the API, so the worker never holds a delete right.
    try:
        await access.check(run, body.container, body.names, "write")
    except ArtifactScopeError as exc:
        raise _scope_error(exc) from exc
    container = real_container(body.container, request.app.state.container.settings.blob)

    def delete_all() -> int:
        deleted = 0
        for name in body.names:
            # A missing blob is not an error: the run may already have deleted it.
            if blob.delete(container, name):
                deleted += 1
        return deleted

    return DeleteResponse(deleted=await asyncio.to_thread(delete_all))


@router.post("/jobs/{job_id}/attempts/{attempt_id}/artifacts:list", response_model=ListResponse)
async def artifacts_list(job_id: str, attempt_id: str, body: ListRequest, request: Request,
                         claims: RunTokenClaims | None = Depends(require_worker),
                         service: RunService = Depends(get_run_service),
                         access: ArtifactAccess = Depends(get_artifact_access),
                         blob: Any = Depends(get_blob_client)) -> ListResponse:
    run = await _run_for(service, claims, job_id, attempt_id)
    try:
        scope = await access.check_prefix(run, body.container, body.prefix)
    except ArtifactScopeError as exc:
        raise _scope_error(exc) from exc
    container = real_container(body.container, request.app.state.container.settings.blob)
    items = await asyncio.to_thread(blob.list_blobs, container, body.prefix)
    # The listing never reveals a name the run could not also be given a link for.
    kept = [item for item in items if scope.allows(body.container, str(item["name"]), "read")]
    if body.cursor:
        kept = [item for item in kept if str(item["name"]) > body.cursor]
    page = kept[:MAX_LIST_PAGE]
    has_more = len(kept) > MAX_LIST_PAGE
    return ListResponse(
        items=[
            ListItem(
                name=str(item["name"]),
                size=int(item.get("size") or 0),
                last_modified=item["last_modified"].isoformat() if hasattr(item["last_modified"], "isoformat")
                else str(item["last_modified"]),
                etag=item.get("etag"),
            )
            for item in page
        ],
        next=str(page[-1]["name"]) if page and has_more else None,
    )
