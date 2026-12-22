"""Ticketed video reads have their own per-user rate limit; everything else keeps the read limit."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from occiplab_api.api.hardening import RateLimitMiddleware
from occiplab_api.services import playback_ticket

SECRET = "s" * 32


def _client(read=2, video=4, **kwargs) -> TestClient:
    app = FastAPI()
    app.state.container = SimpleNamespace(settings=SimpleNamespace(video_ticket_secret=SECRET))
    app.add_middleware(RateLimitMiddleware, read_per_minute=read, write_per_minute=0, video_per_minute=video, **kwargs)

    @app.get("/api/v1/jobs/{job_id}/video")
    async def video_route(job_id: str):
        return {"ok": True}

    @app.get("/api/v1/jobs/{job_id}/video/frames")
    async def frames(job_id: str):
        return {"ok": True}

    @app.get("/items")
    async def items():
        return {"ok": True}

    return TestClient(app)


def _url(job="1001", user=7, signed=SECRET, issued=None, ticket_job=None):
    ticket = playback_ticket.issue(signed, ticket_job or job, "clip.mp4", user, now=issued)
    return f"/api/v1/jobs/{job}/video?ticket={ticket}"


def _codes(client, url, count):
    return [client.get(url).status_code for _ in range(count)]


def test_a_genuine_ticket_gets_the_video_limit():
    client = _client()
    url = _url()
    assert _codes(client, url, 5) == [200, 200, 200, 200, 429]
    assert client.head(url).status_code == 429


def test_a_playback_ticket_gets_the_video_limit_too():
    client = _client()
    ticket = playback_ticket.issue(SECRET, "1001", "clip.mp4", 7, rendition="playback")
    assert _codes(client, f"/api/v1/jobs/1001/video?ticket={ticket}", 5) == [200, 200, 200, 200, 429]


def test_the_limit_is_per_user_across_their_jobs_and_tickets():
    client = _client()
    assert _codes(client, _url(job="1001"), 3) == [200] * 3
    assert _codes(client, _url(job="1002"), 2) == [200, 429]
    assert _codes(client, _url(user=8), 4) == [200] * 4


def test_video_reads_do_not_spend_the_read_limit():
    client = _client()
    assert _codes(client, _url(), 5)[-1] == 429
    assert _codes(client, "/items", 3) == [200, 200, 429]


def test_tickets_that_do_not_verify_stay_under_the_address_read_limit():
    old = datetime.now(timezone.utc) - timedelta(hours=1)
    for url in (
        _url(signed="x" * 32),
        _url(issued=old),
        _url(ticket_job="1002"),
        "/api/v1/jobs/1001/video?ticket=rubbish",
        "/api/v1/jobs/1001/video?ticket=" + "a" * 5000,
    ):
        assert _codes(_client(), url, 3) == [200, 200, 429], url


def test_forged_tickets_cannot_spend_a_users_video_limit():
    client = _client()
    assert _codes(client, _url(signed="x" * 32), 10)[-1] == 429
    assert _codes(client, _url(), 4) == [200] * 4


def test_other_routes_ignore_a_ticket():
    client = _client()
    ticket = _url().split("?")[1]
    assert _codes(client, f"/items?{ticket}", 3) == [200, 200, 429]
    assert _codes(_client(), f"/api/v1/jobs/1001/video/frames?{ticket}", 3) == [200, 200, 429]


def test_without_a_video_limit_the_read_limit_applies():
    app_client = _client(video=None)
    assert _codes(app_client, _url(), 3) == [200, 200, 429]


def test_the_application_uses_the_tunable():
    from occiplab_api import main

    configured = next(m for m in main.app.user_middleware if m.cls is RateLimitMiddleware)
    assert configured.kwargs["video_per_minute"] == 6000


def test_the_application_passes_the_read_and_write_tunables():
    from cvf_core.settings.tunables import get_tunables
    from occiplab_api import main

    configured = next(m for m in main.app.user_middleware if m.cls is RateLimitMiddleware)
    tunables = get_tunables()
    assert configured.kwargs["read_per_minute"] == tunables.rate_limit_read_per_minute
    assert configured.kwargs["write_per_minute"] == tunables.rate_limit_write_per_minute
