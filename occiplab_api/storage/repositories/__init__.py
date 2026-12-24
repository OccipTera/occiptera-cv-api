"""One repository per table.

Each exposes a small explicit method set — no generic "execute anything" DAO.
All methods are synchronous; services call them via ``asyncio.to_thread``.
"""

from occiplab_api.storage.repositories.class_repository import ClassRepository
from occiplab_api.storage.repositories.counter_repository import CounterRepository
from occiplab_api.storage.repositories.dataset_repository import DatasetRepository
from occiplab_api.storage.repositories.job_repository import JobRepository
from occiplab_api.storage.repositories.log_archive_repository import (
    LogArchiveRepository,
)
from occiplab_api.storage.repositories.notification_repository import NotificationRepository
from occiplab_api.storage.repositories.object_repository import ObjectRepository
from occiplab_api.storage.repositories.reannotation_repository import ReannotationRepository
from occiplab_api.storage.repositories.review_repository import ReviewRepository
from occiplab_api.storage.repositories.run_repository import RunRepository
from occiplab_api.storage.repositories.steps_repository import StepsRepository
from occiplab_api.storage.repositories.training_repository import TrainingRepository
from occiplab_api.storage.repositories.user_identity_repository import (
    UserIdentitiesRepository,
)
from occiplab_api.storage.repositories.user_repository import UserRepository
from occiplab_api.storage.repositories.version_repository import DatasetVersionRepository
from occiplab_api.storage.repositories.video_repository import VideoRepository

__all__ = [
    "NotificationRepository",
    "RunRepository",
    "JobRepository",
    "ReannotationRepository",
    "ReviewRepository",
    "TrainingRepository",
    "VideoRepository",
    "CounterRepository",
    "ObjectRepository",
    "ClassRepository",
    "StepsRepository",
    "DatasetVersionRepository",
    "DatasetRepository",
    "UserRepository",
    "UserIdentitiesRepository",
    "LogArchiveRepository",
]
