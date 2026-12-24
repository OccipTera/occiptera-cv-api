"""Service layer: one service per aggregate.

Commands and queries live on the same service classes (one service per
aggregate) but are distinct methods. Routes never touch repositories or table
entities directly — only services do.
"""

from occiplab_api.services.dataset_record_service import DatasetRecordService
from occiplab_api.services.dataset_service import DatasetService
from occiplab_api.services.job_classes_service import JobClassesService
from occiplab_api.services.job_objects_service import JobObjectsService
from occiplab_api.services.job_service import JobService
from occiplab_api.services.notification_service import NotificationService
from occiplab_api.services.quality_service import QualityService
from occiplab_api.services.review_service import ReviewService
from occiplab_api.services.tracking_service import TrackingService
from occiplab_api.services.training_service import TrainingService
from occiplab_api.services.version_service import VersionService
from occiplab_api.services.video_service import VideoService

__all__ = [
    "NotificationService",
    "VersionService",
    "DatasetRecordService",
    "JobService",
    "JobObjectsService",
    "JobClassesService",
    "TrackingService",
    "QualityService",
    "ReviewService",
    "TrainingService",
    "DatasetService",
    "VideoService",
]
