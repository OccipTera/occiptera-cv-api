"""Plan 05: /api/v1/me, /api/v1/auth/config and the recent-jobs command."""

import dataclasses

import pytest
from fastapi.testclient import TestClient

from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from foundry_api.config import AuthSettings
from foundry_api.storage import entities


@pytest.fixture()
def client(fake_container):
    from foundry_api.main import app

    with TestClient(app) as c:
        yield c, fake_container


def test_me_returns_public_fields_only_in_camel_case(client):
    c, _ = client
    body = c.get("/api/v1/me").json()
    assert set(body) == {"userId", "displayName", "email", "status", "createdAt"}
    assert body["status"] == "active" and body["userId"] >= 1000


def test_me_can_be_renamed_and_blank_names_are_refused(client):
    c, _ = client
    assert c.patch("/api/v1/me", json={"displayName": "  Renamed Dev  "}).json()["displayName"] == "Renamed Dev"
    assert c.get("/api/v1/me").json()["displayName"] == "Renamed Dev"
    assert c.patch("/api/v1/me", json={"displayName": "   "}).status_code == 422
    assert c.patch("/api/v1/me", json={"displayName": "x", "status": "suspended"}).status_code == 422


def test_auth_config_in_local_mode_is_just_the_mode(client):
    c, _ = client
    res = c.get("/api/v1/auth/config")
    assert res.status_code == 200 and res.json() == {"mode": "disabled", "scopes": []}


def test_auth_config_is_public_and_tells_a_browser_how_to_sign_in(fake_container, monkeypatch):
    from foundry_api.main import app

    auth = AuthSettings(
        mode="oidc", issuers=("https://login.microsoftonline.com/t/v2.0",), client_id="client-123",
        dev_user="local-dev", require_production=False, jwks_host_override="",
        api_audience="api://cvf-api", required_scope="access_as_user",
    )
    monkeypatch.setattr(fake_container, "settings", dataclasses.replace(fake_container.settings, auth=auth))
    with TestClient(app) as c:
        # No token at all: the browser needs this before it can sign in.
        res = c.get("/api/v1/auth/config")
        assert res.status_code == 200
        assert res.json() == {
            "mode": "oidc", "authority": "https://login.microsoftonline.com/t/v2.0",
            "clientId": "client-123", "scopes": ["api://cvf-api/access_as_user"],
        }
        # Everything else still needs a token.
        assert c.get("/api/v1/me").status_code == 401


def test_opening_a_job_moves_it_to_the_top_and_is_owner_only(client):
    from foundry_api.auth.service import USER_ID_BASE

    c, container = client
    for job_id, user in (("2001", USER_ID_BASE), ("2002", USER_ID_BASE), ("2003", USER_ID_BASE + 8)):
        container.job_repo.upsert(entities.job_to_entity(TrackingJob(
            job_id=job_id, video_file="v.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
            created_at=f"2026-11-14T00:00:0{job_id[-1]}+00:00", updated_at="2026-11-14T00:00:00+00:00", user_id=user,
        )))
    first = [i["jobId"] for i in c.get("/api/v1/jobs").json()["items"]]
    oldest = first[-1]
    assert c.put(f"/api/v1/me/recent-jobs/{oldest}").status_code == 204
    assert c.put(f"/api/v1/me/recent-jobs/{oldest}").status_code == 204  # safe to repeat
    assert c.get("/api/v1/jobs").json()["items"][0]["jobId"] == oldest
    assert c.put("/api/v1/me/recent-jobs/2003").status_code == 404
    assert c.put("/api/v1/me/recent-jobs/nope").status_code == 404
