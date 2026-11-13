"""Repository for training tables: ``trainingruns`` + ``jobtraining``.

``trainingruns`` holds one row per run (the pollable status + chart series).
``jobtraining`` holds the job -> training linkage (last run id + completed)
so the stepper's Train gate can answer "has this job been trained?" without
scanning every run.
"""

from __future__ import annotations

from typing import Any

from azure.core.exceptions import HttpResponseError
from azure.data.tables import TableClient

from foundry_api.storage.table_client import (
    TABLE_JOB_TRAINING,
    TABLE_TRAINING_RUNS,
    TableClientFactory,
    entity_etag,
    etag_update_kwargs,
)


class TrainingRepository:
    def __init__(self, factory: TableClientFactory) -> None:
        self._factory = factory
        self._runs_client: TableClient = factory.get(TABLE_TRAINING_RUNS)
        self._link_client: TableClient = factory.get(TABLE_JOB_TRAINING)

    # -- trainingruns -------------------------------------------------------

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        try:
            entity = self._factory.execute(
                lambda: self._runs_client.get_entity(
                    partition_key="runs", row_key=str(run_id)
                )
            )
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 404:
                return None
            raise
        row = dict(entity)
        etag = entity_etag(entity)
        if etag is not None:
            row["etag"] = etag
        return row

    def list_runs(self) -> list[dict[str, Any]]:
        entities = self._factory.execute(
            lambda: list(self._runs_client.query_entities("PartitionKey eq 'runs'"))
        )
        return [dict(e) for e in entities]

    def upsert_run(self, entity: dict[str, Any]) -> None:
        existing = self.get_run(entity["RowKey"])
        if existing is None:
            self._factory.execute(lambda: self._runs_client.create_entity(entity))
            return
        self._factory.execute(
            lambda: self._runs_client.update_entity(entity=entity, **etag_update_kwargs(existing))
        )

    def delete_run(self, run_id: str) -> None:
        try:
            self._factory.execute(
                lambda: self._runs_client.delete_entity(
                    partition_key="runs", row_key=str(run_id)
                )
            )
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 404:
                return
            raise

    # -- jobtraining --------------------------------------------------------

    def get_link(self, job_id: str) -> dict[str, Any] | None:
        try:
            entity = self._factory.execute(
                lambda: self._link_client.get_entity(
                    partition_key=str(job_id), row_key="training"
                )
            )
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 404:
                return None
            raise
        row = dict(entity)
        etag = entity_etag(entity)
        if etag is not None:
            row["etag"] = etag
        return row

    def upsert_link(self, entity: dict[str, Any]) -> None:
        existing = self.get_link(entity["PartitionKey"])
        if existing is None:
            self._factory.execute(lambda: self._link_client.create_entity(entity))
            return
        self._factory.execute(
            lambda: self._link_client.update_entity(entity=entity, **etag_update_kwargs(existing))
        )

    def delete_link(self, job_id: str) -> None:
        try:
            self._factory.execute(
                lambda: self._link_client.delete_entity(
                    partition_key=str(job_id), row_key="training"
                )
            )
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 404:
                return
            raise


__all__ = ["TrainingRepository"]
