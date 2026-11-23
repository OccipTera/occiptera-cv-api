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

from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from foundry_api.config.container import build_container as _real_build_container
from foundry_api.storage import entities

# ---------------------------------------------------------------------------
# Pipeline: public allowlist + 401/403/200 matrix
# ---------------------------------------------------------------------------

def test_oidc_mode_401_without_token(monkeypatch, fake_container):
    monkeypatch.setenv("AUTH_MODE", "oidc")
    monkeypatch.setenv("AUTH_ISSUERS", "https://login.example.com/tenant/v2.0")
    monkeypatch.setenv("AUTH_CLIENT_ID", "client-123")
    import foundry_api.config.container as container_module
    from foundry_api.config import load_settings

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
        assert client.get("/api/v1/auth/config").status_code == 200
        # Protected route without a token -> 401.
        assert client.get("/api/v1/jobs").status_code == 401
        assert client.get("/api/v1/me").status_code == 401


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


# ---------------------------------------------------------------------------
# The same rules through /api/v1
# ---------------------------------------------------------------------------

def _full_app(container):
    """The real app (all routers + the auth pipeline middleware) wired to the given container."""
    import foundry_api.main as main_module

    return main_module.app


def _seed_job(container, job_id: str, user_id: int, status=TrackingJobStatus.COMPLETED) -> None:
    job = TrackingJob(
        job_id=job_id, video_file="v.mp4", output_dir=f"blob://datasets/{job_id}/", objects=[], status=status,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00", user_id=user_id,
    )
    container.job_repo.upsert(entities.job_to_entity(job))


def test_public_allowlist_stays_open(fake_container):
    with TestClient(_full_app(fake_container)) as client:
        assert client.get("/").status_code == 200
        assert client.get("/api/v1/auth/config").status_code == 200
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 200


def test_disabled_mode_resolves_dev_user_on_protected_route(fake_container):
    with TestClient(_full_app(fake_container)) as client:
        res = client.get("/api/v1/jobs")
    assert res.status_code == 200
    assert any(fake_container.user_repo.get(user_id) is not None for user_id in range(1000, 1010))


def test_suspended_account_gets_403(fake_container):
    from foundry_api.auth.service import USER_STATUS_SUSPENDED

    with TestClient(_full_app(fake_container)) as client:
        user_id = client.get("/api/v1/me").json()["userId"]
        row = fake_container.user_repo.get(user_id)
        row["status"] = USER_STATUS_SUSPENDED
        fake_container.user_repo.update(row)
        fake_container.services["user"]._user_cache.clear()
        res = client.get("/api/v1/jobs")
        assert res.status_code == 403
        assert res.json() == {"detail": "Account suspended"}


def test_owner_can_read_foreign_user_cannot(fake_container):
    """The owner sees their job; another user gets 404 (not 403)."""
    from foundry_api.auth.service import USER_ID_BASE

    _seed_job(fake_container, "job-owner", USER_ID_BASE)
    _seed_job(fake_container, "job-foreign", USER_ID_BASE + 5)
    with TestClient(_full_app(fake_container)) as client:
        assert client.get("/api/v1/jobs/job-owner").status_code == 200
        assert client.get("/api/v1/jobs/job-foreign").status_code == 404
        # Sub-resources of the foreign job are 404 too.
        assert client.get("/api/v1/jobs/job-foreign/annotations").status_code == 404
        assert client.get("/api/v1/jobs/job-foreign/quality-issues").status_code == 404
        assert client.get("/api/v1/jobs/job-foreign/tracking-runs").status_code == 404


def test_list_is_scoped_to_the_caller(fake_container):
    from foundry_api.auth.service import USER_ID_BASE

    _seed_job(fake_container, "job-mine", USER_ID_BASE)
    _seed_job(fake_container, "job-theirs", USER_ID_BASE + 5)
    with TestClient(_full_app(fake_container)) as client:
        body = client.get("/api/v1/jobs").json()
        assert {item["jobId"] for item in body["items"]} == {"job-mine"}
        assert body["stats"]["jobs"] == 1


def test_unowned_jobs_visible_in_disabled_mode(fake_container):
    """Unowned (user_id=0) jobs are visible in disabled mode: the dev user is the only user."""
    _seed_job(fake_container, "job-legacy", 0)
    with TestClient(_full_app(fake_container)) as client:
        assert "job-legacy" in {item["jobId"] for item in client.get("/api/v1/jobs").json()["items"]}
        assert client.get("/api/v1/jobs/job-legacy").status_code == 200


def test_create_job_stamps_owner(fake_container):
    from foundry_api.auth.service import USER_ID_BASE

    with TestClient(_full_app(fake_container)) as client:
        res = client.post("/api/v1/jobs", json={"classes": []})
        assert res.status_code == 201
        row = fake_container.job_repo.get(res.json()["jobId"])
        assert row is not None and row["userId"] == USER_ID_BASE


def test_media_links_only_for_the_owner(fake_container):
    from foundry_api.auth.service import USER_ID_BASE

    _seed_job(fake_container, "job-media", USER_ID_BASE)
    row = fake_container.job_repo.get("job-media")
    row["videoFile"] = "abc.mp4"
    fake_container.job_repo.upsert(row)
    _seed_job(fake_container, "job-novideo", USER_ID_BASE)
    row = fake_container.job_repo.get("job-novideo")
    row["videoFile"] = ""
    fake_container.job_repo.upsert(row)
    _seed_job(fake_container, "job-other", USER_ID_BASE + 9)

    with TestClient(_full_app(fake_container)) as client:
        media = client.get("/api/v1/jobs/job-media", params={"include": "media"}).json()["media"]
        # An API path, not a storage link.
        assert media["videoUrl"] == "/api/v1/jobs/job-media/video"
        assert client.get("/api/v1/jobs/job-novideo", params={"include": "media"}).json().get("media") is None
        assert client.get("/api/v1/jobs/job-other", params={"include": "media"}).status_code == 404
