"""An unhandled error is a problem+json 500 the web app can read.

Regression: the catch-all ran outside the CORS middleware, so a cross-origin
browser could not read the response and showed only "Failed to fetch".
"""

import asyncio
import logging

import pytest
from fastapi.testclient import TestClient

from occiplab_api.api.hardening import UnhandledErrorMiddleware
from occiplab_api.config import load_settings


@pytest.fixture()
def client(fake_container, monkeypatch):
    from occiplab_api.main import app

    def boom(*_args, **_kwargs):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(fake_container.job_repo, "get", boom)
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def _fail(client, origin):
    return client.post(
        "/api/v1/jobs/1001/video-uploads",
        json={"fileName": "clip.mp4", "sizeBytes": 10},
        headers={"Origin": origin, "X-Forwarded-Proto": "https"},
    )


def test_an_allowed_origin_can_read_the_500(client, caplog):
    origin = load_settings().cors_origins[0]
    with caplog.at_level(logging.ERROR, logger="occiplab_api.main"):
        res = _fail(client, origin)

    assert res.status_code == 500
    assert res.headers["content-type"].startswith("application/problem+json")
    body = res.json()
    assert body["code"] == "internal_error" and body["traceId"]
    assert "secret detail" not in res.text
    assert res.headers["access-control-allow-origin"] == origin
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.headers["referrer-policy"] == "no-referrer"
    assert res.headers["cache-control"] == "no-store"
    assert "max-age" in res.headers["strict-transport-security"]
    logged = [r for r in caplog.records if body["traceId"] in r.getMessage()]
    assert len(logged) == 1 and logged[0].exc_info


def test_another_origin_gets_no_cors_header(client):
    res = _fail(client, "https://evil.example")
    assert res.status_code == 500 and res.json()["code"] == "internal_error"
    assert "access-control-allow-origin" not in res.headers


def test_an_error_after_the_response_started_is_raised_again():
    sent = []

    async def half_answered(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        raise RuntimeError("mid-stream")

    async def send(message):
        sent.append(message)

    def respond(scope, exc):  # pragma: no cover - must not be used
        raise AssertionError("a started response cannot be replaced")

    middleware = UnhandledErrorMiddleware(half_answered, respond=respond)
    with pytest.raises(RuntimeError, match="mid-stream"):
        asyncio.run(middleware({"type": "http"}, None, send))
    assert [m["type"] for m in sent] == ["http.response.start"]
