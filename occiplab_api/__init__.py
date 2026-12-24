from pathlib import Path

from cvf_core.settings import register_service

# The service's own defaults (and the label it reads from the settings store): registered before any setting is read.
register_service(Path(__file__).parent / "appsettings.json", "api")

from cvf_core.domain.models import (
    BoundingBox,
    ObjectTrack,
    Reanchor,
    TrackingJob,
    TrackingJobStatus,
)

__all__ = [
    "BoundingBox",
    "ObjectTrack",
    "Reanchor",
    "TrackingJob",
    "TrackingJobStatus",
]
