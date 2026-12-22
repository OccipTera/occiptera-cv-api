"""Q12 Fix 4: GET /jobs/{id} must read the objects list at most once per request.

When both ``objects`` and ``workflow`` are requested, the route used to call the
objects service ``list`` twice (once for the objects part, once for the
workflow's object count). This proves the list is read exactly once, so the
count reuses the same read.
"""

from fastapi.testclient import TestClient

from cvf_core.domain.models import ObjectTrack, TrackingJob, TrackingJobStatus
from occiplab_api.storage import entities

VALID_OBJECT = {
    "object_id": 1, "class_id": 0, "class_name": "player", "start_frame": 0, "start_time": 0.0,
    "initial_bbox": {"x1": 10, "y1": 10, "x2": 50, "y2": 60},
}


def test_objects_list_is_read_once_when_objects_and_workflow_are_included(fake_container):
    from occiplab_api.main import app

    # Seed a job with two objects so the objects part is non-empty. The
    # maintained ``objectsCount`` column is left at 0 so the workflow part must
    # fall back to reading the objects list for its count (the bug scenario).
    job = TrackingJob(
        job_id="job-q12", video_file="clip.mp4", output_dir="x", objects=[],
        status=TrackingJobStatus.COMPLETED, draft=False,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00",
    )
    fake_container.job_repo.upsert(entities.job_to_entity(job))
    for object_id in (1, 2):
        fake_container.object_repo.upsert(
            entities.object_to_entity("job-q12", ObjectTrack.from_dict(dict(VALID_OBJECT, object_id=object_id)))
        )

    # Wrap the objects service list with a counting wrapper.
    objects_service = fake_container.services["objects"]
    calls = {"n": 0}
    real_list = objects_service.list

    async def counting_list(job_id):
        calls["n"] += 1
        return await real_list(job_id)

    objects_service.list = counting_list

    with TestClient(app) as client:
        res = client.get("/api/v1/jobs/job-q12", params={"include": "objects,workflow"})

    assert res.status_code == 200, res.text
    body = res.json()
    # Both parts are present and correct.
    assert [o["object_id"] for o in body["objects"]] == [1, 2]
    assert body["workflow"] is not None
    # The objects list was read exactly once, not once per part.
    assert calls["n"] == 1, f"objects list was read {calls['n']} times, expected 1"
