"""Tests for the auth pipeline + user-scoping (plan
AUTH-FULL-PIPELINE-AND-USER-SCOPING-PLAN.md).

Covers:
- the pipeline middleware: public allowlist stays open, protected routes
  401 without a valid identity (OIDC mode), 403 for a suspended account,
  and 200 with ``request.state.user`` populated (disabled mode).
- ownership: a job's owner can read/write it; another user gets 404 (not
  403, so job ids are not enumerable); list endpoints are scoped to the
  caller; unowned (legacy) jobs are visible in disabled mode only.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from foundry_api.config.container import build_container as _real_build_container
from foundry_api.models import TrackingJob, TrackingJobStatus
from foundry_api.storage import entities


# ---------------------------------------------------------------------------
# Pipeline: public allowlist + 401/403/200 matrix
# ---------------------------------------------------------------------------

def test_public_allowlist_stays_open(fake_container):
    with TestClient(_full_app(fake_container)) as client:
        assert client.get("/").status_code == 200
        assert client.get("/api/auth/mode").status_code == 200
        assert client.get("/frames/health").status_code == 200
        assert client.get("/models").status_code == 200
        assert client.get("/training/models").status_code == 200


def test_disabled_mode_resolves_dev_user_on_protected_route(fake_container):
    with TestClient(_full_app(fake_container)) as client:
        res = client.get("/tracking/jobs")
    assert res.status_code == 200
    # The dev identity was resolved to an internal user (a Users row exists).
    assert any(
        fake_container.user_repo.get(user_id) is not None
        for user_id in range(1000, 1010)
    )


def test_oidc_mode_401_without_token(monkeypatch, fake_container):
    monkeypatch.setenv("AUTH_MODE", "oidc")
    monkeypatch.setenv("AUTH_ISSUERS", "https://login.example.com/tenant/v2.0")
    monkeypatch.setenv("AUTH_CLIENT_ID", "client-123")
    from foundry_api.config import load_settings
    import foundry_api.config.container as container_module

    settings = load_settings()
    assert settings.auth.mode == "oidc"
    # The fake_container fixture patched build_container to a disabled-mode
    # lambda; use the real builder (captured at import time) so the app
    # boots in oidc mode sharing the same fake repos.
    container = _real_build_container(
        settings,
        blob_client=fake_container.blob_client,
        staging=fake_container.staging,
        job_repo=fake_container.job_repo,
        reannotation_repo=fake_container.reannotation_repo,
        review_repo=fake_container.review_repo,
        training_repo=fake_container.training_repo,
        video_repo=fake_container.video_repo,
        counter_repo=fake_container.counter_repo,
        object_repo=fake_container.object_repo,
        class_repo=fake_container.class_repo,
        steps_repo=fake_container.steps_repo,
        user_repo=fake_container.user_repo,
        user_identity_repo=fake_container.user_identity_repo,
    )
    monkeypatch.setattr(container_module, "build_container", lambda s: container)
    import foundry_api.main as main_module

    monkeypatch.setattr(main_module, "build_container", lambda s: container)
    with TestClient(main_module.app) as client:
        # Public route stays open.
        assert client.get("/api/auth/mode").status_code == 200
        # Protected route without a token -> 401.
        assert client.get("/tracking/jobs").status_code == 401
        assert client.get("/api/auth/me").status_code == 401


def test_suspended_account_gets_403(fake_container):
    from foundry_api.auth.service import USER_STATUS_SUSPENDED

    with TestClient(_full_app(fake_container)) as client:
        # Resolve the dev user, then suspend it.
        assert client.get("/api/auth/me").status_code == 200
        user_id = client.get("/api/auth/me").json()["user_id"]
        row = fake_container.user_repo.get(user_id)
        row["status"] = USER_STATUS_SUSPENDED
        fake_container.user_repo.update(row)
        # The service caches resolved users; this test edits the table directly.
        fake_container.services["user"]._user_cache.clear()

        res = client.get("/tracking/jobs")
        assert res.status_code == 403
        assert res.json() == {"detail": "Account suspended"}


def _full_app(container):
    """The real app (all routers + the auth pipeline middleware) wired to
    the given container. The ``fake_container`` fixture already patches
    ``build_container`` for the app's lifespan; this just returns the app."""
    import foundry_api.main as main_module

    return main_module.app


# ---------------------------------------------------------------------------
# Ownership: per-job gate + list scoping
# ---------------------------------------------------------------------------

def _seed_job(container, job_id: str, user_id: int, status=TrackingJobStatus.COMPLETED) -> None:
    job = TrackingJob(
        job_id=job_id,
        video_file="v.mp4",
        output_dir=f"blob://datasets/{job_id}/",
        objects=[],
        status=status,
        created_at="2026-11-14T00:00:00+00:00",
        updated_at="2026-11-14T00:00:00+00:00",
        user_id=user_id,
    )
    container.job_repo.upsert(entities.job_to_entity(job))


def test_owner_can_read_foreign_user_cannot(fake_container):
    """The owner sees their job; another user gets 404 (not 403)."""
    from foundry_api.auth.service import USER_ID_BASE

    owner_id = USER_ID_BASE  # 1000 — the dev user resolved by the pipeline
    foreign_id = USER_ID_BASE + 5
    _seed_job(fake_container, "job-owner", owner_id)
    _seed_job(fake_container, "job-foreign", foreign_id)

    with TestClient(_full_app(fake_container)) as client:
        # The dev user (owner_id) sees their job.
        assert client.get("/tracking/jobs/job-owner").status_code == 200
        # The foreign job is 404 — indistinguishable from a missing job.
        res = client.get("/tracking/jobs/job-foreign")
        assert res.status_code == 404
        assert res.json()["detail"] == "Job not found"
        # Sub-resources of the foreign job are 404 too.
        assert client.get("/tracking/jobs/job-foreign/objects").status_code == 404
        assert client.get("/tracking/jobs/job-foreign/classes").status_code == 404
        assert client.get("/tracking/jobs/job-foreign/steps").status_code == 404


def test_list_endpoints_scoped_to_caller(fake_container):
    from foundry_api.auth.service import USER_ID_BASE

    owner_id = USER_ID_BASE
    foreign_id = USER_ID_BASE + 5
    _seed_job(fake_container, "job-mine", owner_id)
    _seed_job(fake_container, "job-theirs", foreign_id)

    with TestClient(_full_app(fake_container)) as client:
        # Job list: only the caller's jobs.
        res = client.get("/tracking/jobs")
        assert res.status_code == 200
        ids = {item["job_id"] for item in res.json()["items"]}
        assert ids == {"job-mine"}

        # Stats: scoped to the caller's jobs.
        stats = client.get("/tracking/jobs/stats")
        assert stats.status_code == 200
        assert stats.json()["jobs"] == 1


def test_unowned_jobs_visible_in_disabled_mode(fake_container):
    """Unowned (user_id=0) jobs are visible in disabled mode — the dev user
    is the only user, so legacy rows stay usable (no data migration)."""
    _seed_job(fake_container, "job-legacy", 0)
    with TestClient(_full_app(fake_container)) as client:
        res = client.get("/tracking/jobs")
        assert res.status_code == 200
        ids = {item["job_id"] for item in res.json()["items"]}
        assert "job-legacy" in ids
        # Per-job access works too.
        assert client.get("/tracking/jobs/job-legacy").status_code == 200


def test_create_job_stamps_owner(fake_container):
    from foundry_api.auth.service import USER_ID_BASE

    with TestClient(_full_app(fake_container)) as client:
        res = client.post("/tracking/jobs/allocate-id")
        assert res.status_code == 200
        job_id = res.json()["jobId"]
        row = fake_container.job_repo.get(job_id)
        assert row is not None
        assert row["userId"] == USER_ID_BASE


def test_media_url_mints_sas_for_owner_only(fake_container):
    from foundry_api.auth.service import USER_ID_BASE

    _seed_job(fake_container, "job-media", USER_ID_BASE)
    # Point the job at a real (fake-blob) video so the key resolves.
    row = fake_container.job_repo.get("job-media")
    row["videoFile"] = "abc.mp4"
    fake_container.job_repo.upsert(row)

    with TestClient(_full_app(fake_container)) as client:
        res = client.get("/tracking/jobs/job-media/media-url", params={"kind": "video"})
        assert res.status_code == 200
        assert res.json()["url"].startswith("fake://blob/")

        # A draft job with no video is 404.
        _seed_job(fake_container, "job-novideo", USER_ID_BASE)
        row2 = fake_container.job_repo.get("job-novideo")
        row2["videoFile"] = ""
        fake_container.job_repo.upsert(row2)
        assert (
            client.get("/tracking/jobs/job-novideo/media-url").status_code == 404
        )

        # A foreign job's media is 404.
        _seed_job(fake_container, "job-other", USER_ID_BASE + 9)
        row3 = fake_container.job_repo.get("job-other")
        row3["videoFile"] = "x.mp4"
        fake_container.job_repo.upsert(row3)
        assert (
            client.get("/tracking/jobs/job-other/media-url").status_code == 404
        )
