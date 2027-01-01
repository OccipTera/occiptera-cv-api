"""DatasetRecordService: the named, published datasets that versions belong to.

A dataset is a small record (name, owner, source jobs). Its versions are ordinary version rows that carry its id; they stay
filed under the job that made them, so files and version ids never move. Named apart from ``DatasetService``, which serves the
files of a job's draft.
"""

from __future__ import annotations

import asyncio
import re
import uuid
from datetime import datetime, timezone
from typing import Any

from cvf_core.auth.ownership import user_owns_job
from occiplab_api.config.container import Container
from occiplab_api.storage import entities

_GUID_STEM = re.compile(r"^[0-9a-fA-F-]{24,}$")
MAX_NAME = 80


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class _Owner:
    """Just enough of a job for :func:`user_owns_job`: the owning user id."""

    def __init__(self, user_id: int) -> None:
        self.user_id = user_id


class DatasetRecordService:
    def __init__(self, container: Container) -> None:
        self._c = container

    @property
    def _repo(self):
        if self._c.dataset_repo is None:
            raise RuntimeError("dataset repository is not configured")
        return self._c.dataset_repo

    # -- ownership -----------------------------------------------------------

    def owned_by(self, dataset: dict[str, Any], user: Any) -> bool:
        """Same rule as jobs: the owner, or anyone in ``disabled`` mode for an unowned record."""
        disabled = self._c.settings.auth.mode == "disabled"
        return user_owns_job(user, _Owner(int(dataset.get("ownerUserId", 0) or 0)), disabled)

    # -- queries -------------------------------------------------------------

    async def get(self, dataset_id: str) -> dict[str, Any] | None:
        row = await asyncio.to_thread(self._repo.get, dataset_id)
        return entities.dataset_from_entity(row) if row else None

    async def list_for_user(self, user: Any) -> list[dict[str, Any]]:
        """The caller's datasets, newest first."""
        rows = await asyncio.to_thread(self._repo.list_all)
        found = [entities.dataset_from_entity(r) for r in rows]
        found = [d for d in found if self.owned_by(d, user)]
        found.sort(key=lambda d: d["updatedAt"] or d["createdAt"], reverse=True)
        return found

    async def for_job(self, job_id: str, owner_user_id: int) -> dict[str, Any] | None:
        """The dataset a job publishes to: the one that lists it as a source."""
        rows = await asyncio.to_thread(self._repo.list_all)
        for row in rows:
            data = entities.dataset_from_entity(row)
            if data["ownerUserId"] == owner_user_id and job_id in data["sourceJobIds"]:
                return data
        return None

    # -- commands ------------------------------------------------------------

    @staticmethod
    def clean_name(name: str | None) -> str:
        return " ".join((name or "").split())[:MAX_NAME]

    async def suggest_name(self, video_file: str, owner_user_id: int) -> str:
        """A name from the video's file name; a number when that name is only a generated id."""
        stem = (video_file or "").rsplit("/", 1)[-1].rsplit(".", 1)[0].strip()
        if stem and not _GUID_STEM.match(stem):
            return self.clean_name(stem.replace("_", " ")) or stem[:MAX_NAME]
        rows = await asyncio.to_thread(self._repo.list_all)
        mine = [r for r in rows if int(r.get("ownerUserId", 0) or 0) == owner_user_id]
        return f"Dataset {len(mine) + 1}"

    async def create(self, owner_user_id: int, name: str, source_job_ids: list[str]) -> dict[str, Any]:
        now = _now()
        record = {
            "datasetId": f"ds_{uuid.uuid4().hex[:12]}", "ownerUserId": int(owner_user_id), "name": self.clean_name(name),
            "createdAt": now, "updatedAt": now, "sourceJobIds": list(source_job_ids),
        }
        await asyncio.to_thread(self._repo.upsert, entities.dataset_to_entity(record))
        return record

    async def save(self, dataset: dict[str, Any]) -> dict[str, Any]:
        dataset = {**dataset, "updatedAt": _now()}
        await asyncio.to_thread(self._repo.upsert, entities.dataset_to_entity(dataset))
        return dataset

    async def rename(self, dataset_id: str, name: str) -> dict[str, Any] | None:
        dataset = await self.get(dataset_id)
        if dataset is None:
            return None
        return await self.save({**dataset, "name": self.clean_name(name)})

    async def add_source_job(self, dataset_id: str, job_id: str) -> dict[str, Any] | None:
        dataset = await self.get(dataset_id)
        if dataset is None:
            return None
        if job_id in dataset["sourceJobIds"]:
            return dataset
        return await self.save({**dataset, "sourceJobIds": [*dataset["sourceJobIds"], job_id]})

    async def forget_job(self, job_id: str) -> None:
        """A job was deleted without its published data: drop it from every dataset's sources, and drop datasets left with none."""
        for row in await asyncio.to_thread(self._repo.list_all):
            data = entities.dataset_from_entity(row)
            if job_id not in data["sourceJobIds"]:
                continue
            remaining = [j for j in data["sourceJobIds"] if j != job_id]
            if remaining:
                await self.save({**data, "sourceJobIds": remaining})
            else:
                await self.delete(data["datasetId"])

    async def delete(self, dataset_id: str) -> None:
        record = await self.get(dataset_id)
        await asyncio.to_thread(self._repo.delete, dataset_id)
        summaries = self._c.services.get("job_summary")
        if summaries is not None and record is not None:
            # The jobs that published to it no longer have that dataset to show.
            await summaries.refresh_many(record["sourceJobIds"])


__all__ = ["DatasetRecordService"]
