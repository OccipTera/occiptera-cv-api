"""Service layer: one service per aggregate (plan §3.2).

Commands and queries live on the same service classes (one service per
aggregate) but are distinct methods. Routes never touch repositories or table
entities directly — only services do.
"""

from foundry_api.services.dataset_service import DatasetService
from foundry_api.services.job_classes_service import JobClassesService
from foundry_api.services.job_objects_service import JobObjectsService
from foundry_api.services.job_service import JobService
from foundry_api.services.job_steps_service import JobStepsService
from foundry_api.services.quality_service import QualityService
from foundry_api.services.review_service import ReviewService
from foundry_api.services.tracking_service import TrackingService
from foundry_api.services.training_service import TrainingService
from foundry_api.services.video_service import VideoService

__all__ = [
    "JobService",
    "JobObjectsService",
    "JobClassesService",
    "JobStepsService",
    "TrackingService",
    "QualityService",
    "ReviewService",
    "TrainingService",
    "DatasetService",
    "VideoService",
]
