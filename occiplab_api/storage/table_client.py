"""Azure Table Storage client factory + retry policy.

Owns the only ``TableServiceClient`` instance for the process and hands out
per-table ``TableClient`` handles. A small retry wrapper re-attempts transient
errors (429 / 5xx / connection resets) with exponential backoff, configured
from ``StorageSettings``.

The azure-data-tables SDK is **synchronous**; callers (services) invoke these
through ``asyncio.to_thread`` so the event loop is never blocked.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

from azure.core import MatchConditions
from azure.core.exceptions import (
    ClientAuthenticationError,
    HttpResponseError,
    IncompleteReadError,
    ServiceRequestError,
)
from azure.data.tables import TableClient, TableServiceClient

from occiplab_api.config import StorageSettings

logger = logging.getLogger(__name__)


def entity_etag(entity: Any) -> str | None:
    """Return the ETag of a table entity, or ``None`` when absent.

    The azure-data-tables SDK stores the ETag in the entity's ``_metadata``
    instance attribute (NOT as a dict key), so ``entity.get("etag")`` always
    returns ``None``. Reading it from the wrong place silently degrades every
    optimistic-concurrency update to an unconditional write.
    """
    if entity is None:
        return None
    metadata = getattr(entity, "_metadata", None)
    if isinstance(metadata, dict) and metadata.get("etag") is not None:
        return metadata["etag"]
    if isinstance(entity, dict):
        return entity.get("etag")
    return None


def etag_update_kwargs(entity: Any) -> dict[str, Any]:
    """Keyword args for ``update_entity`` that enforce optimistic concurrency.

    Passing an ETag without ``MatchConditions.IfNotModified`` makes the SDK
    raise ``ValueError`` (an ETag is not allowed on an unconditional op). When
    no ETag is available the update is unconditional (a create-or-first-write).
    """
    etag = entity_etag(entity)
    if etag is None:
        return {}
    return {"etag": etag, "match_condition": MatchConditions.IfNotModified}


# Table names are fixed by the data model. Centralizing them here
# means the rest of the codebase never hardcodes a table name.
TABLE_TRACKING_JOBS = "TrackingJobs"
# Quality-check findings and the reviewer's decisions, one row per job. It was called "JobReannotations" (the old
# word for quality review); rows are copied over at start-up (storage/migrations.py) and the old table is read as a
# fallback until it is dropped on purpose.
TABLE_JOB_REANNOTATION = "QualityIssues"
LEGACY_TABLE_JOB_REANNOTATION = "JobReannotations"
TABLE_JOB_REVIEW = "JobReviews"
TABLE_TRAINING_RUNS = "TrainingRuns"
TABLE_JOB_TRAINING = "JobTraining"
TABLE_VIDEOS = "Videos"
TABLE_APP_COUNTERS = "AppCounters"
# Jobs endpoint decomposition:
# objects, classes and steps moved out of the TrackingJobs row into their own
# tables (one row per object / per class / per job respectively).
TABLE_JOB_OBJECTS = "JobObjects"
TABLE_JOB_CLASSES = "JobClasses"
TABLE_JOB_STEPS = "JobSteps"
TABLE_DATASET_VERSIONS = "DatasetVersions"
# Named, published datasets (design: docs/design/published-datasets): versions belong to one of these.
TABLE_DATASETS = "Datasets"
# Authentication: internal users and
# the external-identity -> user mapping.
TABLE_USERS = "Users"
TABLE_USER_IDENTITIES = "UserIdentities"
# Centralized logging: the archive
# index. One row per archived log segment; retrieval is always per-job.
TABLE_LOG_ARCHIVES = "LogArchives"
# Durable dispatch: one row per dispatched attempt of a job.
TABLE_JOB_RUNS = "JobRuns"
# The waiting line of a pool's machine runs: one row per queued machine run, so a pool's line is a single-partition read.
TABLE_LOCAL_WORK = "LocalWork"
# What happened, per user: the notification panel. PartitionKey = user id, RowKey = newest first.
TABLE_NOTIFICATIONS = "Notifications"
# Local compute: the pools (one personal pool per user), the paired machines
# (connectors) and the one-time pairing codes.
TABLE_COMPUTE_POOLS = "ComputePools"
TABLE_CONNECTORS = "Connectors"
TABLE_PAIRING_CODES = "PairingCodes"

ALL_TABLES = (
    TABLE_TRACKING_JOBS,
    TABLE_JOB_REANNOTATION,
    TABLE_JOB_REVIEW,
    TABLE_TRAINING_RUNS,
    TABLE_JOB_TRAINING,
    TABLE_VIDEOS,
    TABLE_APP_COUNTERS,
    TABLE_JOB_OBJECTS,
    TABLE_JOB_CLASSES,
    TABLE_JOB_STEPS,
    TABLE_DATASET_VERSIONS,
    TABLE_DATASETS,
    TABLE_USERS,
    TABLE_USER_IDENTITIES,
    TABLE_LOG_ARCHIVES,
    TABLE_JOB_RUNS,
    TABLE_LOCAL_WORK,
    TABLE_NOTIFICATIONS,
    TABLE_COMPUTE_POOLS,
    TABLE_CONNECTORS,
    TABLE_PAIRING_CODES,
)



def _is_transient(exc: Exception) -> bool:
    """True for errors worth retrying (throttling / server / network)."""
    if isinstance(exc, (ServiceRequestError, IncompleteReadError, ConnectionError, TimeoutError)):
        return True
    if isinstance(exc, HttpResponseError):
        status = getattr(exc, "status_code", None)
        return status is not None and (status == 429 or status >= 500)
    return False


# The SDK's pipeline-level TablesRetryPolicy defaults to retry_connect=3 with
# exponential backoff, so a dead store (e.g. Azurite not running) stalls every
# request behind stacked retries. Disable the SDK's internal retries — the
# outer ``execute()`` wrapper is the single retry authority for this app.
# (These are client kwargs consumed by TablesRetryPolicy; ``transport_config``
# only governs the urllib3 transport and does NOT cap the pipeline policy.)
_CLIENT_RETRY_KWARGS: dict[str, int | float] = {
    "retry_total": 0,
    "retry_backoff_factor": 0.0,
}


class TableClientFactory:
    """Lazily creates and caches per-table ``TableClient`` handles."""

    def __init__(self, settings: StorageSettings) -> None:
        self._settings = settings
        self._credential = None
        if settings.auth_mode == "managed_identity":
            from azure.identity import DefaultAzureCredential

            self._credential = DefaultAzureCredential()
            self._service_client = TableServiceClient(
                endpoint=settings.account_url,
                credential=self._credential,
                retry_total=_CLIENT_RETRY_KWARGS["retry_total"],
                retry_backoff_factor=_CLIENT_RETRY_KWARGS["retry_backoff_factor"],
            )
        elif settings.connection_string:
            self._service_client = TableServiceClient.from_connection_string(
                settings.connection_string,
                retry_total=_CLIENT_RETRY_KWARGS["retry_total"],
                retry_backoff_factor=_CLIENT_RETRY_KWARGS["retry_backoff_factor"],
            )
        elif settings.auth_mode == "disabled":
            raise ValueError("Table Storage is disabled for this process")
        else:
            raise ValueError(
                "Table connection string is required in connection_string mode"
            )
        self._retry_max = max(1, settings.retry_max_attempts)
        self._retry_backoff = settings.retry_backoff_seconds
        self._clients: dict[str, TableClient] = {}

    def service_client(self) -> TableServiceClient:
        return self._service_client

    def get(self, table_name: str) -> TableClient:
        """Return (creating on first use) the ``TableClient`` for a table."""
        client = self._clients.get(table_name)
        if client is None:
            # Child clients reuse the service client's pipeline (transport +
            # policies), so the retry caps set above apply to them too.
            client = self._service_client.get_table_client(table_name)
            self._clients[table_name] = client
        return client

    def ensure_tables(self, names: tuple[str, ...] = ALL_TABLES) -> None:
        """Idempotently create every table (a no-op when it already exists)."""
        for name in names:
            try:
                self._service_client.create_table(name)
                logger.info("Created table %s", name)
            except HttpResponseError as exc:
                # 409 Conflict means the table already exists — expected.
                if getattr(exc, "status_code", None) == 409:
                    continue
                raise
            except Exception:  # noqa: BLE001 - surface unexpected create failures
                logger.exception("Failed to create table %s", name)
                raise

    def execute(self, operation: Callable[[], Any]) -> Any:
        """Run a synchronous table operation with bounded transient retries.

        The SDK already retries some transient errors internally; this wrapper
        adds a small outer loop for the cases it does not cover, with
        exponential backoff. Non-transient errors (e.g. 404, 409) propagate
        immediately.
        """
        attempt = 0
        while True:
            try:
                return operation()
            except ClientAuthenticationError:
                # Not retryable — bad credentials. Surface immediately.
                raise
            except Exception as exc:  # noqa: BLE001 - classify then retry/raise
                if not _is_transient(exc) or attempt >= self._retry_max:
                    raise
                delay = self._retry_backoff * (2 ** attempt)
                logger.warning(
                    "Transient table error (attempt %d/%d): %s — retrying in %.2fs",
                    attempt + 1,
                    self._retry_max,
                    exc,
                    delay,
                )
                time.sleep(delay)
                attempt += 1


__all__ = [
    "TableClientFactory",
    "entity_etag",
    "etag_update_kwargs",
    "TABLE_TRACKING_JOBS",
    "TABLE_JOB_REANNOTATION",
    "LEGACY_TABLE_JOB_REANNOTATION",
    "TABLE_JOB_REVIEW",
    "TABLE_TRAINING_RUNS",
    "TABLE_JOB_TRAINING",
    "TABLE_VIDEOS",
    "TABLE_DATASETS",
    "TABLE_APP_COUNTERS",
    "TABLE_JOB_OBJECTS",
    "TABLE_JOB_CLASSES",
    "TABLE_JOB_STEPS",
    "TABLE_DATASET_VERSIONS",
    "TABLE_USERS",
    "TABLE_USER_IDENTITIES",
    "TABLE_LOG_ARCHIVES",
    "TABLE_JOB_RUNS",
    "TABLE_LOCAL_WORK",
    "TABLE_NOTIFICATIONS",
    "TABLE_COMPUTE_POOLS",
    "TABLE_CONNECTORS",
    "TABLE_PAIRING_CODES",
    "ALL_TABLES",
]
