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

from cvf_core.blob import BlobClient, StagingArea
from occiplab_api.cache import Cache, NullCache
from occiplab_api.config import Settings
from occiplab_api.storage.repositories import (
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
from occiplab_api.storage.table_client import TableClientFactory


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
    # Centralized logging: the
    # archive index (None when fakes are injected in unit tests).
    log_archive_repo: LogArchiveRepository | None = None
    # Durable dispatch runs.
    run_repo: RunRepository | None = None
    # Stage 2 cache (NullCache when cache.enabled=false or in tests).
    cache: Cache = field(default_factory=NullCache)
    # Services (populated by build_container).
    services: dict[str, Any] = field(default_factory=dict)
    # Durable dispatch queue (None when dispatch is not configured).
    job_queue: Any = None
    # Realtime: the event publisher and the SSE fan-out hub, or None.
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
    local_work_repo: Any = None,
    compute_pool_repo: Any = None,
    connector_repo: Any = None,
    pairing_code_repo: Any = None,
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
            from occiplab_api.cache import RedisCache

            cache = RedisCache(settings.cache)
        else:
            cache = NullCache()

    # Blob storage: an explicit injection wins (tests pass a FakeBlobClient);
    # otherwise build the real client from settings. Construction is lazy —
    # no network I/O until the first operation — so this is safe in tests.
    if blob_client is None:
        from cvf_core.blob import build_blob_client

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
    from occiplab_api.auth import UserService
    from occiplab_api.services import (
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
    from occiplab_api.services.notification_service import NotificationService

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
    from occiplab_api.services.job_summary import JobSummaryService

    container.services["job_summary"] = JobSummaryService(container)
    from occiplab_api.services.health_service import HealthService

    container.services["health"] = HealthService(container)
    from occiplab_api.services.version_images_service import VersionImagesService

    container.services["version_images"] = VersionImagesService(container)
    container.services["notifications"] = NotificationService(container)
    container.services["datasets"] = DatasetRecordService(container)
    container.services["video"] = VideoService(container)
    from occiplab_api.services.video_upload_service import VideoUploadService

    container.services["video_uploads"] = VideoUploadService(container)
    # Authentication: internal user
    # identity. Wired last — it depends only on the user/identity/counter
    # repositories, which are already constructed above.
    container.services["user"] = UserService(container)
    # Realtime logs/progress: wired only when enabled (or a backend
    # is injected by tests). Redis being down degrades live updates, not jobs.
    if stream_backend is None and settings.realtime_enabled:
        if settings.realtime_backend == "memory":
            # No Redis: the streams live in this process, so run a single API replica (workers report through the API,
            # which is the only publisher). Events are lost on a restart; clients fall back to reading the stored state.
            from occiplab_api.realtime.streams import InMemoryStreams

            stream_backend = InMemoryStreams()
        else:
            from occiplab_api.realtime.streams import RedisStreams

            stream_backend = RedisStreams.from_settings(
                settings.cache.host, settings.cache.port, settings.cache.db,
                ssl=settings.cache.ssl, password=settings.cache.password,
            )
    if stream_backend is not None:
        from cvf_core.settings.tunables import get_tunables
        from occiplab_api.realtime.hub import RealtimeHub
        from occiplab_api.realtime.publisher import EventPublisher

        t = get_tunables()
        container.events = EventPublisher(
            stream_backend, key_prefix=t.realtime_key_prefix, stream_maxlen=t.realtime_stream_maxlen,
            user_stream_maxlen=t.realtime_user_stream_maxlen, retention_seconds=t.realtime_retention_seconds,
        )
        container.realtime_hub = RealtimeHub(stream_backend, queue_size=t.realtime_subscriber_queue)
        if container.log_archive_repo is not None and container.blob_client is not None:
            from occiplab_api.realtime.archive import LogArchive

            archive = LogArchive(
                stream_backend, container.log_archive_repo, container.blob_client,
                settings.blob.logs_container, t.realtime_key_prefix,
            )
            container.services["log_archive"] = archive
            container.events.on_terminal = archive.schedule

    # Durable dispatch: wired only when a queue is configured, so
    # deployments that have not enabled it keep the legacy path untouched.
    if job_queue is None:
        job_queue = _build_job_queue(settings)
    if run_repo is not None and job_queue is not None and blob_client is not None:
        from cvf_core.settings.tunables import get_tunables
        from occiplab_api.dispatch.service import RunService

        # Local compute: the pool wake-up. Redis when it is configured (the
        # signal must reach other API replicas); in-process otherwise (the
        # fallback re-read in the long poll covers the gap).
        compute_signal: Any = None
        if settings.compute_machines_enabled:
            from occiplab_api.compute.signal import PoolSignal, RedisPoolSignal

            if settings.cache.enabled:
                compute_signal = RedisPoolSignal(_redis_client_for(settings.cache))
            else:
                compute_signal = PoolSignal()

        # The waiting line and the compute service need the table repositories;
        # tests inject fakes, production builds them from the table factory.
        if local_work_repo is not None or table_factory is not None:
            from occiplab_api.compute.line import LocalWorkLine
            from occiplab_api.storage.repositories.local_work_repository import LocalWorkRepository

            line_repo = local_work_repo
            if line_repo is None:
                assert table_factory is not None  # the branch above guarantees one of the two
                line_repo = LocalWorkRepository(table_factory)
            line = LocalWorkLine(line_repo, signal=compute_signal.publish if compute_signal is not None else None)
            container.services["runs"] = RunService(
                run_repo, job_queue, blob_client, get_tunables().job_requests_container, line=line
            )
            container.services["compute_signal"] = compute_signal
            if settings.compute_machines_enabled:
                from occiplab_api.compute.service import ComputeService
                from occiplab_api.storage.repositories.compute_pool_repository import ComputePoolRepository
                from occiplab_api.storage.repositories.connector_repository import ConnectorRepository
                from occiplab_api.storage.repositories.pairing_code_repository import PairingCodeRepository

                # The repositories are built from the table factory only when a fake was not
                # injected for them (tests); the factory itself is built lazily, so a test that
                # injects all three never touches table storage settings.
                def _compute_repo(injected, build):
                    if injected is not None:
                        return injected
                    nonlocal table_factory
                    if table_factory is None:
                        table_factory = TableClientFactory(settings.storage)
                    return build(table_factory)

                container.services["compute"] = ComputeService(
                    pool_repo=_compute_repo(compute_pool_repo, ComputePoolRepository),
                    connector_repo=_compute_repo(connector_repo, ConnectorRepository),
                    pairing_repo=_compute_repo(pairing_code_repo, PairingCodeRepository),
                    runs=container.services["runs"],
                    line=line,
                    line_repo=line_repo,
                )
                # The artifact broker: what a run may read and write, and the signed links it is given.
                from occiplab_api.compute.artifact_links import (
                    LinkIssuer,
                    MemoryLinkCounter,
                    RedisLinkCounter,
                )
                from occiplab_api.compute.artifact_scope import ArtifactAccess

                container.services["artifact_access"] = ArtifactAccess(
                    container.services["runs"], container.services["job"], container.services.get("datasets"),
                    disabled_mode=settings.auth.mode == "disabled",
                )
                container.services["artifact_links"] = LinkIssuer(
                    blob_client,
                    settings.blob_connector_account_url or settings.blob.public_account_url,
                    RedisLinkCounter(_redis_client_for(settings.cache)) if settings.cache.enabled else MemoryLinkCounter(),
                )
                # The private store of signed runtime bundles: what a connector downloads, and the key to each code layer.
                from occiplab_api.compute.bundle_store import BundleStore

                container.services["bundle_store"] = BundleStore(blob_client, container.services["artifact_links"])
        else:
            container.services["runs"] = RunService(
                run_repo, job_queue, blob_client, get_tunables().job_requests_container
            )
            container.services["compute_signal"] = compute_signal
        container.job_queue = job_queue
        container.services["tracking"].register_run_listener()
        container.services["training"].register_run_listener()
        container.services["video_uploads"].register_run_listener()
        container.services["quality"].register_run_listener()
        # One hook for every run that ends: the person is told.
        container.services["runs"].add_observer(container.services["notifications"].on_run_ended)
        # A health check that ends after its version was deleted leaves no report behind.
        container.services["health"].register_run_observer()
    return container


def _redis_client_for(cache_settings):
    """The async Redis client the pool signal publishes to (the cache's Redis)."""
    import redis.asyncio as aioredis
    from redis.backoff import NoBackoff
    from redis.retry import Retry

    from cvf_core.settings.tunables import get_tunables

    t = get_tunables()
    return aioredis.Redis(
        host=cache_settings.host,
        port=cache_settings.port,
        db=cache_settings.db,
        ssl=cache_settings.ssl,
        password=cache_settings.password,
        decode_responses=True,
        max_connections=t.redis_pool_size,
        socket_connect_timeout=t.redis_connect_timeout_seconds,
        socket_timeout=t.redis_socket_timeout_seconds,
        retry=Retry(NoBackoff(), retries=0),  # type: ignore[arg-type]
    )


def _build_job_queue(settings: Settings):
    from cvf_core.settings.tunables import get_tunables

    if not (settings.queue_connection_string or settings.queue_account_url):
        return None
    from cvf_core.queue.job_queue import AzureJobQueue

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
