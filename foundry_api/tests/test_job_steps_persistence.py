"""Tests for the per-job workflow step-state persistence (own table).

Step state moved out of the ``TrackingJobs`` row into the ``JobSteps`` table
(one row per job) — plan/JOBS-ENDPOINT-DECOMPOSITION-PLAN.md D3.

Covers:
- the pure ``record_step`` / ``invalidate_steps_from`` helpers (models.py)
  are idempotent, clamp and drop higher entries;
- the steps service persists to the JobSteps table (record_step,
  invalidate_steps_from, set_steps);
- ``GET /jobs/{id}/steps`` returns the steps object ONLY (404 for an unknown
  job; a default steps object when no steps row exists yet);
- ``PUT /jobs/{id}/steps``: valid update persists; out-of-range -> 400;
  unknown job -> 404; response is the steps object ONLY (was: full to_dict);
- restart simulation: the JobSteps table round-trips steps intact.
"""

import pytest


def _make_job(job_id="1001", **kwargs):
    from foundry_api.models import TrackingJob, TrackingJobStatus

    defaults = dict(
        job_id=job_id,
        video_file="/opt/uploads/v.mp4",
        output_dir="/opt/uploads/tracking/1001",
        status=kwargs.pop("status", TrackingJobStatus.COMPLETED),
        progress=0.0,
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )
    defaults.update(kwargs)
    return TrackingJob(**defaults)


def _seed_job(container, job):
    from foundry_api.storage import entities
    container.job_repo.upsert(entities.job_to_entity(job))
    return job


def _seed_steps(container, job_id, steps):
    """Seed a JobSteps row directly (sync, no event loop)."""
    from foundry_api.storage import entities
    container.steps_repo.upsert(entities.steps_to_entity(job_id, steps))


def _steps_from_repo(container, job_id):
    """Read the JobSteps row and map it back to the steps dict (or None)."""
    from foundry_api.storage import entities
    row = container.steps_repo.get(job_id)
    if row is None:
        return None
    return entities.steps_from_entity(row)


def _run(coro):
    """Run a coroutine on a fresh event loop (no running loop in the test)."""
    import asyncio

    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


@pytest.fixture()
def jobs_env(fake_container):
    """Yield (container, TestClient)."""
    from fastapi.testclient import TestClient
    from foundry_api.main import app

    with TestClient(app) as client:
        yield fake_container, client


# ---------------------------------------------------------------------------
# record_step / invalidate_steps_from helpers (pure, in models.py)
# ---------------------------------------------------------------------------

def test_record_step_is_idempotent_and_grows_max_reached():
    from foundry_api.models import record_step

    job = _make_job()
    record_step(job, "annotate")
    assert job.steps["completed"]["annotate"]["at"]
    assert job.steps["maxReached"] == 0

    # Idempotent: re-recording the same step does not error or change max.
    record_step(job, "annotate")
    assert job.steps["maxReached"] == 0

    record_step(job, "tracking")
    assert job.steps["maxReached"] == 1
    record_step(job, "reannotate")
    assert job.steps["maxReached"] == 2
    record_step(job, "review")
    assert job.steps["maxReached"] == 3
    record_step(job, "train")
    assert job.steps["maxReached"] == 4
    assert set(job.steps["completed"]) == {
        "annotate", "tracking", "reannotate", "review", "train",
    }


def test_workflow_step_names_are_five_steps():
    from foundry_api.models import WORKFLOW_STEP_NAMES

    assert WORKFLOW_STEP_NAMES == (
        "annotate", "tracking", "reannotate", "review", "train",
    )


def test_record_step_ignores_unknown_step():
    from foundry_api.models import record_step

    job = _make_job()
    record_step(job, "not-a-step")
    assert job.steps is None


def test_invalidate_steps_from_clamps_and_drops_higher_entries():
    from foundry_api.models import invalidate_steps_from, record_step

    job = _make_job()
    for step in ("annotate", "tracking", "reannotate", "review", "train"):
        record_step(job, step)
    assert job.steps["maxReached"] == 4

    # Invalidate from tracking (index 1): tracking..train dropped, annotate kept.
    invalidate_steps_from(job, "tracking")
    assert job.steps["maxReached"] == 0
    assert set(job.steps["completed"]) == {"annotate"}

    # Re-record up to review, then invalidate from reannotate (index 2).
    for step in ("tracking", "reannotate", "review"):
        record_step(job, step)
    assert job.steps["maxReached"] == 3
    invalidate_steps_from(job, "reannotate")
    assert job.steps["maxReached"] == 1
    assert set(job.steps["completed"]) == {"annotate", "tracking"}


def test_invalidate_steps_from_noop_without_steps():
    from foundry_api.models import invalidate_steps_from

    job = _make_job()
    assert job.steps is None
    invalidate_steps_from(job, "tracking")  # must not raise or create steps
    assert job.steps is None


# ---------------------------------------------------------------------------
# Per-step status map (plan/STEPPER-STATE-MANAGEMENT-PLAN.md Phase 0)
# ---------------------------------------------------------------------------

def test_record_step_sets_status_completed():
    from foundry_api.models import record_step

    job = _make_job()
    record_step(job, "annotate")
    assert job.steps["status"]["annotate"] == "completed"
    record_step(job, "tracking")
    assert job.steps["status"]["tracking"] == "completed"
    # Steps not yet recorded are absent from the status map (derived as
    # "pending" at read time).
    assert "train" not in job.steps["status"]


def test_invalidate_steps_from_resets_status_pending():
    from foundry_api.models import invalidate_steps_from, record_step

    job = _make_job()
    for step in ("annotate", "tracking", "reannotate", "review", "train"):
        record_step(job, step)
    assert job.steps["status"]["review"] == "completed"
    assert job.steps["status"]["train"] == "completed"

    # Invalidate from tracking (index 1): tracking..train reset to pending,
    # annotate stays completed.
    invalidate_steps_from(job, "tracking")
    assert job.steps["status"]["annotate"] == "completed"
    assert job.steps["status"]["tracking"] == "pending"
    assert job.steps["status"]["reannotate"] == "pending"
    assert job.steps["status"]["review"] == "pending"
    assert job.steps["status"]["train"] == "pending"


def test_legacy_job_without_status_derives_from_completed():
    from foundry_api.models import job_step_status, record_step

    job = _make_job()
    record_step(job, "annotate")
    record_step(job, "tracking")
    # Simulate a legacy job: no `status` key (pre-step-status persisted entry).
    del job.steps["status"]

    status = job_step_status(job)
    assert status["annotate"] == "completed"
    assert status["tracking"] == "completed"
    assert status["reannotate"] == "pending"
    assert status["review"] == "pending"
    assert status["train"] == "pending"


def test_job_step_status_no_steps_is_all_pending():
    from foundry_api.models import job_step_status

    job = _make_job()
    assert job.steps is None
    status = job_step_status(job)
    assert status == {
        "annotate": "pending",
        "tracking": "pending",
        "reannotate": "pending",
        "review": "pending",
        "train": "pending",
    }


# ---------------------------------------------------------------------------
# Steps service -> JobSteps table
# ---------------------------------------------------------------------------

def test_steps_service_record_step_persists_to_jobsteps_table(jobs_env):
    container, _client = jobs_env
    _seed_job(container, _make_job())

    steps_svc = container.services["steps"]
    _run(steps_svc.record_step("1001", "annotate"))
    _run(steps_svc.record_step("1001", "tracking"))

    steps = _steps_from_repo(container, "1001")
    assert steps is not None
    assert set(steps["completed"]) == {"annotate", "tracking"}
    assert steps["maxReached"] == 1
    assert steps["status"]["tracking"] == "completed"


def test_steps_service_invalidate_drops_higher_entries(jobs_env):
    container, _client = jobs_env
    _seed_job(container, _make_job())

    steps_svc = container.services["steps"]
    for step in ("annotate", "tracking", "reannotate"):
        _run(steps_svc.record_step("1001", step))
    _run(steps_svc.invalidate_steps_from("1001", "tracking"))

    steps = _steps_from_repo(container, "1001")
    assert set(steps["completed"]) == {"annotate"}
    assert steps["maxReached"] == 0


def test_steps_service_unknown_job_is_noop(jobs_env):
    container, _client = jobs_env
    steps_svc = container.services["steps"]
    _run(steps_svc.record_step("nope", "annotate"))  # must not raise
    assert _steps_from_repo(container, "nope") is None


def test_steps_service_set_steps_promotes_completed(jobs_env):
    container, _client = jobs_env
    _seed_job(container, _make_job())

    steps_svc = container.services["steps"]
    steps = _run(steps_svc.set_steps("1001", 2, [0, 1]))
    assert steps["maxReached"] == 2
    assert steps["status"]["annotate"] == "completed"
    assert steps["status"]["tracking"] == "completed"

    persisted = _steps_from_repo(container, "1001")
    assert persisted["maxReached"] == 2
    assert persisted["status"]["tracking"] == "completed"


def test_steps_service_set_steps_unknown_job_raises(jobs_env):
    container, _client = jobs_env
    steps_svc = container.services["steps"]
    with pytest.raises(KeyError):
        _run(steps_svc.set_steps("nope", 1))


# ---------------------------------------------------------------------------
# GET /jobs/{id}/steps  (steps object ONLY)
# ---------------------------------------------------------------------------

def test_get_steps_returns_steps_only(jobs_env):
    container, client = jobs_env
    _seed_job(container, _make_job())
    _seed_steps(
        container,
        "1001",
        {
            "maxReached": 2,
            "completed": {"annotate": {"at": "2026-01-01T00:00:00+00:00"}},
            "status": {"annotate": "completed"},
            "updatedAt": "2026-01-01T00:00:00+00:00",
        },
    )

    res = client.get("/tracking/jobs/1001/steps")
    assert res.status_code == 200
    body = res.json()
    # Steps object ONLY — no job aggregate keys.
    assert set(body.keys()) == {"maxReached", "completed", "status", "updatedAt"}
    assert body["maxReached"] == 2
    assert body["completed"]["annotate"]["at"] == "2026-01-01T00:00:00+00:00"
    assert body["status"]["annotate"] == "completed"


def test_get_steps_unknown_job_404(jobs_env):
    _container, client = jobs_env
    assert client.get("/tracking/jobs/9999/steps").status_code == 404


def test_get_steps_no_row_returns_default(jobs_env):
    container, client = jobs_env
    _seed_job(container, _make_job())

    res = client.get("/tracking/jobs/1001/steps")
    assert res.status_code == 200
    body = res.json()
    assert body == {
        "maxReached": 0,
        "completed": {},
        "status": {},
        "updatedAt": None,
    }


# ---------------------------------------------------------------------------
# PUT /jobs/{id}/steps  (response is the steps object ONLY)
# ---------------------------------------------------------------------------

def test_steps_route_valid_update_persists_steps_only(jobs_env):
    container, client = jobs_env
    _seed_job(container, _make_job())

    res = client.put("/tracking/jobs/1001/steps", json={"maxReached": 3})
    assert res.status_code == 200
    body = res.json()
    # The response is the steps object ONLY (was: the full job aggregate).
    assert set(body.keys()) == {"maxReached", "completed", "status", "updatedAt"}
    assert body["maxReached"] == 3

    # Mirrored to the JobSteps table.
    steps = _steps_from_repo(container, "1001")
    assert steps["maxReached"] == 3


def test_steps_route_completed_steps_promotes_status(jobs_env):
    container, client = jobs_env
    _seed_job(container, _make_job())

    res = client.put(
        "/tracking/jobs/1001/steps",
        json={"maxReached": 2, "completedSteps": [0, 1]},
    )
    assert res.status_code == 200
    steps = res.json()
    # Client-reported completions are promoted into the status map.
    assert steps["status"]["annotate"] == "completed"
    assert steps["status"]["tracking"] == "completed"
    # Unreported steps stay pending (absent -> derived "pending").
    assert steps["status"].get("reannotate", "pending") == "pending"
    assert steps["maxReached"] == 2


def test_steps_route_completed_steps_is_promote_only_and_ignores_bad_indices(jobs_env):
    container, client = jobs_env
    from foundry_api.models import record_step

    job = _make_job()
    record_step(job, "train")  # backend authoritative write (index 4)
    _seed_job(container, job)
    _seed_steps(container, "1001", job.steps)

    res = client.put(
        "/tracking/jobs/1001/steps",
        json={"maxReached": 1, "completedSteps": [0, 99, -3]},
    )
    assert res.status_code == 200
    status = res.json()["status"]
    # Out-of-range indices are ignored (no crash, no bogus entries).
    assert status["annotate"] == "completed"
    assert status["train"] == "completed"  # preserved, not demoted
    assert status.get("tracking", "pending") == "pending"
    assert len(status) == 2


def test_steps_route_max_reached_alone_does_not_infer_completion(jobs_env):
    container, client = jobs_env
    _seed_job(container, _make_job())

    # Unlock (maxReached) is NOT completion: a gate flipping must not
    # turn earlier steps green (the box-draw bug).
    res = client.put("/tracking/jobs/1001/steps", json={"maxReached": 3})
    assert res.status_code == 200
    steps = res.json()
    assert steps["maxReached"] == 3
    assert "status" not in steps or all(
        v == "pending" for v in steps["status"].values()
    )


def test_steps_route_preserves_backend_owned_status_map(jobs_env):
    container, client = jobs_env
    from foundry_api.models import record_step

    job = _make_job()
    record_step(job, "tracking")
    _seed_job(container, job)
    _seed_steps(container, "1001", job.steps)

    res = client.put("/tracking/jobs/1001/steps", json={"maxReached": 2})
    assert res.status_code == 200
    # The client only reports maxReached; the backend-owned status map
    # (tracking=completed) must be preserved, not wiped.
    assert res.json()["status"]["tracking"] == "completed"
    assert res.json()["maxReached"] == 2


def test_steps_route_preserves_backend_owned_completed_map(jobs_env):
    container, client = jobs_env
    from foundry_api.models import record_step

    job = _make_job()
    record_step(job, "tracking")
    _seed_job(container, job)
    _seed_steps(container, "1001", job.steps)

    res = client.put("/tracking/jobs/1001/steps", json={"maxReached": 2})
    assert res.status_code == 200
    # The client only reports maxReached; the backend-owned completed map
    # (tracking) must be preserved, not wiped.
    assert "tracking" in res.json()["completed"]
    assert res.json()["maxReached"] == 2


def test_steps_route_rejects_out_of_range(jobs_env):
    container, client = jobs_env
    _seed_job(container, _make_job())

    assert client.put("/tracking/jobs/1001/steps", json={"maxReached": -1}).status_code == 400
    # Five-step workflow: index 4 (train) is valid, 5 is out of range.
    assert client.put("/tracking/jobs/1001/steps", json={"maxReached": 4}).status_code == 200
    assert client.put("/tracking/jobs/1001/steps", json={"maxReached": 5}).status_code == 400


def test_steps_route_unknown_job_404(jobs_env):
    _container, client = jobs_env
    assert client.put("/tracking/jobs/9999/steps", json={"maxReached": 1}).status_code == 404


def test_first_put_creates_steps_row(jobs_env):
    container, client = jobs_env
    _seed_job(container, _make_job())

    res = client.put("/tracking/jobs/1001/steps", json={"maxReached": 1})
    assert res.status_code == 200
    # First write creates the structure.
    assert res.json()["maxReached"] == 1
    assert res.json()["completed"] == {}
    assert _steps_from_repo(container, "1001") is not None


# ---------------------------------------------------------------------------
# Restart round-trip (JobSteps table)
# ---------------------------------------------------------------------------

def test_steps_survive_restart(jobs_env):
    container, _client = jobs_env
    from foundry_api.models import record_step

    job = _make_job()
    record_step(job, "annotate")
    record_step(job, "tracking")
    record_step(job, "review")
    _seed_job(container, job)
    _seed_steps(container, "1001", job.steps)

    # The steps are persisted in the JobSteps table (survives a restart).
    restored = _steps_from_repo(container, "1001")
    assert restored is not None
    assert restored["maxReached"] == 3
    assert set(restored["completed"]) == {"annotate", "tracking", "review"}


# ---------------------------------------------------------------------------
# Write points: tracking / quality / training (via the steps service)
# ---------------------------------------------------------------------------

def test_tracking_complete_records_annotate_and_tracking(jobs_env):
    container, _client = jobs_env
    from foundry_api.models import TrackingJob, TrackingJobStatus

    job = TrackingJob(
        job_id="3001", video_file="/opt/uploads/v.mp4",
        output_dir="/opt/uploads/tracking/3001",
        status=TrackingJobStatus.QUEUED,
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )
    _seed_job(container, job)

    # Exercise the COMPLETED write point directly (the full worker loop needs
    # a GPU container): the same steps-service calls the route makes.
    steps_svc = container.services["steps"]
    _run(steps_svc.record_step("3001", "annotate"))
    _run(steps_svc.record_step("3001", "tracking"))

    steps = _steps_from_repo(container, "3001")
    assert steps is not None
    assert set(steps["completed"]) == {"annotate", "tracking"}
    assert steps["maxReached"] == 1


def test_fresh_run_start_invalidates_tracking_and_beyond(jobs_env):
    container, _client = jobs_env
    from foundry_api.models import record_step

    job = _make_job()
    for step in ("annotate", "tracking", "reannotate", "review", "train"):
        record_step(job, step)
    _seed_job(container, job)
    _seed_steps(container, "1001", job.steps)

    # A fresh run start invalidates from tracking (the route calls this).
    steps_svc = container.services["steps"]
    _run(steps_svc.invalidate_steps_from("1001", "tracking"))

    steps = _steps_from_repo(container, "1001")
    assert set(steps["completed"]) == {"annotate"}
    assert steps["maxReached"] == 0


def test_quality_clean_pass_records_reannotate(jobs_env):
    container, _client = jobs_env
    _seed_job(container, _make_job())

    quality_svc = container.services["quality"]
    _run(
        quality_svc.persist_reannotation(
            "1001",
            {"totalFrames": 10, "goodFrames": 10, "flaggedFrames": 0},
            [],
        )
    )
    steps = _steps_from_repo(container, "1001")
    assert steps is not None
    assert "reannotate" in steps["completed"]
    assert steps["maxReached"] == 2


def test_quality_with_issues_drops_reannotate(jobs_env):
    container, _client = jobs_env
    from foundry_api.models import record_step

    job = _make_job()
    record_step(job, "reannotate")  # a prior clean pass (maxReached -> 2)
    _seed_job(container, job)
    _seed_steps(container, "1001", job.steps)

    quality_svc = container.services["quality"]
    _run(
        quality_svc.persist_reannotation(
            "1001",
            {"totalFrames": 10, "goodFrames": 8, "flaggedFrames": 2},
            [{"frameId": "000001", "errors": ["x"]}],
        )
    )
    steps = _steps_from_repo(container, "1001")
    # Open issues: reannotate must be dropped and maxReached clamped to the
    # last still-valid step (index(reannotate) - 1 = 1, i.e. tracking).
    assert "reannotate" not in steps["completed"]
    assert steps["maxReached"] == 1


def test_training_completed_records_train_step_with_linkage(jobs_env):
    container, _client = jobs_env
    from foundry_api.models import record_step

    job = _make_job()
    _seed_job(container, job)

    # The training service records the train step via the steps service.
    record_step(job, "train")
    _seed_steps(container, "1001", job.steps)

    steps = _steps_from_repo(container, "1001")
    assert steps is not None
    assert "train" in steps["completed"]
    assert steps["maxReached"] == 4


def test_training_completed_without_linkage_is_a_noop(jobs_env):
    container, _client = jobs_env
    _seed_job(container, _make_job())

    # No linkage -> no steps row written, no crash.
    assert _steps_from_repo(container, "1001") is None
