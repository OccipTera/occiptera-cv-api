"""Dependency container: wires settings -> table client -> repos -> services.

``build_container(settings)`` is the single composition root. Production
calls it once at startup with ``load_settings()``; tests build their own
container with fake repositories so no Azurite is needed for unit tests.

The container is a plain object graph (no framework). FastAPI dependencies
read it off ``request.app.state.container``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from foundry_api.blob import BlobClient, StagingArea
from foundry_api.cache import Cache, NullCache
from foundry_api.config import Settings
from foundry_api.storage.repositories import (
    ClassRepository,
    CounterRepository,
    DatasetRepository,
    DatasetVersionRepository,
    JobRepository,
    LogArchiveRepository,
    NotificationRepository,
    ObjectRepository,
    ReannotationRepository,
    ReviewRepository,
    RunRepository,
    StepsRepository,
    TrainingRepository,
    UserIdentitiesRepository,
    UserRepository,
    VideoRepository,
)
from foundry_api.storage.table_client import TableClientFactory


@dataclass
class Container:
    """Holds the wired repositories and services for the running app."""

    settings: Settings
    table_factory: TableClientFactory | None = None
    # False when storage is injected (tests): startup then creates no containers or CORS rules.
    provision_storage: bool = True
    # Blob storage (None when fakes are injected in tests).
    blob_client: BlobClient | None = None
    staging: StagingArea | None = None
    job_repo: JobRepository | None = None
    reannotation_repo: ReannotationRepository | None = None
    review_repo: ReviewRepository | None = None
    training_repo: TrainingRepository | None = None
    video_repo: VideoRepository | None = None
    counter_repo: CounterRepository | None = None
    # Jobs-endpoint decomposition: per-entity tables (objects/classes/steps).
    object_repo: ObjectRepository | None = None
    class_repo: ClassRepository | None = None
    steps_repo: StepsRepository | None = None
    # Frozen dataset versions (design contract section 5).
    version_repo: DatasetVersionRepository | None = None
    # What happened, per user (the notification panel).
    notification_repo: NotificationRepository | None = None
    # Named, published datasets (versions belong to one).
    dataset_repo: DatasetRepository | None = None
    # Authentication: internal users + external-identity mappings.
    user_repo: UserRepository | None = None
    user_identity_repo: UserIdentitiesRepository | None = None
    # Centralized logging (plan CENTRALIZED-LOGGING-PLAN.md §3.9): the
    # archive index (None when fakes are injected in unit tests).
    log_archive_repo: LogArchiveRepository | None = None
    # Durable dispatch runs (plan 03).
    run_repo: RunRepository | None = None
    # Stage 2 cache (NullCache when cache.enabled=false or in tests).
    cache: Cache = field(default_factory=NullCache)
    # Services (populated by build_container).
    services: dict[str, Any] = field(default_factory=dict)
    # Durable dispatch queue (None when dispatch is not configured).
    job_queue: Any = None
    # Realtime (plan 04): the event publisher and the SSE fan-out hub, or None.
    events: Any = None
    realtime_hub: Any = None


def build_container(
    settings: Settings,
    table_factory: TableClientFactory | None = None,
    *,
    blob_client: BlobClient | None = None,
    staging: StagingArea | None = None,
    job_repo: JobRepository | None = None,
    reannotation_repo: ReannotationRepository | None = None,
    review_repo: ReviewRepository | None = None,
    training_repo: TrainingRepository | None = None,
    video_repo: VideoRepository | None = None,
    counter_repo: CounterRepository | None = None,
    object_repo: ObjectRepository | None = None,
    class_repo: ClassRepository | None = None,
    steps_repo: StepsRepository | None = None,
    version_repo: DatasetVersionRepository | None = None,
    notification_repo: NotificationRepository | None = None,
    dataset_repo: DatasetRepository | None = None,
    user_repo: UserRepository | None = None,
    user_identity_repo: UserIdentitiesRepository | None = None,
    log_archive_repo: LogArchiveRepository | None = None,
    run_repo: RunRepository | None = None,
    job_queue: Any = None,
    stream_backend: Any = None,
    cache: Cache | None = None,
) -> Container:
    """Build the container, wiring repositories (or accepting fakes) + services.

    When a repository is passed explicitly (tests), it is used as-is and the
    table factory is not required. Otherwise a real ``TableClientFactory`` is
    created from the settings.
    """
    if table_factory is None and job_repo is None:
        table_factory = TableClientFactory(settings.storage)

    # Repositories not injected explicitly (tests pass fakes) are constructed
    # from the table factory.
    if job_repo is None and table_factory is not None:
        job_repo = JobRepository(table_factory)
    if reannotation_repo is None and table_factory is not None:
        reannotation_repo = ReannotationRepository(table_factory)
    if review_repo is None and table_factory is not None:
        review_repo = ReviewRepository(table_factory)
    if training_repo is None and table_factory is not None:
        training_repo = TrainingRepository(table_factory)
    if video_repo is None and table_factory is not None:
        video_repo = VideoRepository(table_factory)
    if counter_repo is None and table_factory is not None:
        counter_repo = CounterRepository(table_factory)
    if object_repo is None and table_factory is not None:
        object_repo = ObjectRepository(table_factory)
    if class_repo is None and table_factory is not None:
        class_repo = ClassRepository(table_factory)
    if steps_repo is None and table_factory is not None:
        steps_repo = StepsRepository(table_factory)
    if version_repo is None and table_factory is not None:
        version_repo = DatasetVersionRepository(table_factory)
    if notification_repo is None and table_factory is not None:
        notification_repo = NotificationRepository(table_factory)
    if dataset_repo is None and table_factory is not None:
        dataset_repo = DatasetRepository(table_factory)
    if user_repo is None and table_factory is not None:
        user_repo = UserRepository(table_factory)
    if user_identity_repo is None and table_factory is not None:
        user_identity_repo = UserIdentitiesRepository(table_factory)
    if log_archive_repo is None and table_factory is not None:
        log_archive_repo = LogArchiveRepository(table_factory)
    if run_repo is None and table_factory is not None:
        run_repo = RunRepository(table_factory)

    # Stage 2 cache: an explicit injection wins (tests); otherwise build from
    # settings — RedisCache when enabled, NullCache (pure no-op) when not.
    if cache is None:
        if settings.cache.enabled:
            from foundry_api.cache import RedisCache

            cache = RedisCache(settings.cache)
        else:
            cache = NullCache()

    # Blob storage: an explicit injection wins (tests pass a FakeBlobClient);
    # otherwise build the real client from settings. Construction is lazy —
    # no network I/O until the first operation — so this is safe in tests.
    if blob_client is None:
        from foundry_api.blob import build_blob_client

        blob_client = build_blob_client(settings)
    if staging is None:
        staging = StagingArea(blob_client, settings)

    container = Container(
        settings=settings,
        table_factory=table_factory,
        blob_client=blob_client,
        staging=staging,
        job_repo=job_repo,
        reannotation_repo=reannotation_repo,
        review_repo=review_repo,
        training_repo=training_repo,
        video_repo=video_repo,
        counter_repo=counter_repo,
        object_repo=object_repo,
        class_repo=class_repo,
        steps_repo=steps_repo,
        version_repo=version_repo,
        notification_repo=notification_repo,
        dataset_repo=dataset_repo,
        user_repo=user_repo,
        user_identity_repo=user_identity_repo,
        log_archive_repo=log_archive_repo,
        run_repo=run_repo,
        cache=cache,
    )

    # Wire the services. Imported here to avoid a circular import at module
    # load time (services import the container type for typing only).
    from foundry_api.auth import UserService
    from foundry_api.services import (
        DatasetRecordService,
        DatasetService,
        JobClassesService,
        JobObjectsService,
        JobService,
        QualityService,
        ReviewService,
        TrackingService,
        TrainingService,
        VersionService,
        VideoService,
    )
    from foundry_api.services.notification_service import NotificationService

    # Creation order respects constructor dependencies: job + dataset first
    # (used by every other service), then the per-entity services (objects,
    # classes, steps — used by the job service's cascade and by tracking/
    # QC/review/training), then quality (used by tracking), then the rest.
    container.services["job"] = JobService(container)
    container.services["dataset"] = DatasetService(container)
    container.services["objects"] = JobObjectsService(container)
    container.services["classes"] = JobClassesService(container)
    container.services["quality"] = QualityService(container)
    container.services["tracking"] = TrackingService(container)
    container.services["review"] = ReviewService(container)
    container.services["training"] = TrainingService(container)
    container.services["versions"] = VersionService(container)
    container.services["notifications"] = NotificationService(container)
    container.services["datasets"] = DatasetRecordService(container)
    container.services["video"] = VideoService(container)
    from foundry_api.services.video_upload_service import VideoUploadService

    container.services["video_uploads"] = VideoUploadService(container)
    # Authentication (plan AUTH-USER-MANAGEMENT-PLAN.md): internal user
    # identity. Wired last — it depends only on the user/identity/counter
    # repositories, which are already constructed above.
    container.services["user"] = UserService(container)
    # Realtime logs/progress (plan 04): wired only when enabled (or a backend
    # is injected by tests). Redis being down degrades live updates, not jobs.
    if stream_backend is None and settings.realtime_enabled:
        if settings.realtime_backend == "memory":
            # No Redis: the streams live in this process, so run a single API replica (workers report through the API,
            # which is the only publisher). Events are lost on a restart; clients fall back to reading the stored state.
            from foundry_api.realtime.streams import InMemoryStreams

            stream_backend = InMemoryStreams()
        else:
            from foundry_api.realtime.streams import RedisStreams

            stream_backend = RedisStreams.from_settings(
                settings.cache.host, settings.cache.port, settings.cache.db,
                ssl=settings.cache.ssl, password=settings.cache.password,
            )
    if stream_backend is not None:
        from foundry_api.config.tunables import get_tunables
        from foundry_api.realtime.hub import RealtimeHub
        from foundry_api.realtime.publisher import EventPublisher

        t = get_tunables()
        container.events = EventPublisher(
            stream_backend, key_prefix=t.realtime_key_prefix, stream_maxlen=t.realtime_stream_maxlen,
            user_stream_maxlen=t.realtime_user_stream_maxlen, retention_seconds=t.realtime_retention_seconds,
        )
        container.realtime_hub = RealtimeHub(stream_backend, queue_size=t.realtime_subscriber_queue)
        if container.log_archive_repo is not None and container.blob_client is not None:
            from foundry_api.realtime.archive import LogArchive

            archive = LogArchive(
                stream_backend, container.log_archive_repo, container.blob_client,
                settings.blob.logs_container, t.realtime_key_prefix,
            )
            container.services["log_archive"] = archive
            container.events.on_terminal = archive.schedule

    # Durable dispatch (plan 03): wired only when a queue is configured, so
    # deployments that have not enabled it keep the legacy path untouched.
    if job_queue is None:
        job_queue = _build_job_queue(settings)
    if run_repo is not None and job_queue is not None and blob_client is not None:
        from foundry_api.config.tunables import get_tunables
        from foundry_api.dispatch.service import RunService

        container.services["runs"] = RunService(
            run_repo, job_queue, blob_client, get_tunables().job_requests_container
        )
        container.job_queue = job_queue
        container.services["tracking"].register_run_listener()
        container.services["training"].register_run_listener()
        container.services["video_uploads"].register_run_listener()
        container.services["quality"].register_run_listener()
        # One hook for every run that ends: the person is told (plan 20).
        container.services["runs"].add_observer(container.services["notifications"].on_run_ended)
    return container


def _build_job_queue(settings: Settings):
    from foundry_api.config.tunables import get_tunables

    if not (settings.queue_connection_string or settings.queue_account_url):
        return None
    from foundry_api.dispatch.job_queue import AzureJobQueue

    credential = None
    if not settings.queue_connection_string:
        from azure.identity import DefaultAzureCredential

        credential = DefaultAzureCredential()
    return AzureJobQueue(
        connection_string=settings.queue_connection_string or None,
        account_url=settings.queue_account_url or None,
        credential=credential,
        prefix=get_tunables().dispatch_queue_prefix,
    )


__all__ = ["Container", "build_container"]
