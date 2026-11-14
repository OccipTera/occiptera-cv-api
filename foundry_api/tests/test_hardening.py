"""Plan 08 platform hardening: headers, body limit, rate limit, CORS lists."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from foundry_api.api.hardening import BodySizeLimitMiddleware, RateLimitMiddleware, SecurityHeadersMiddleware
from foundry_api.api.problem import install_problem_handlers


def _app(**limits) -> FastAPI:
    app = FastAPI()
    install_problem_handlers(app)
    app.add_middleware(RateLimitMiddleware, read_per_minute=limits.get("read", 0), write_per_minute=limits.get("write", 0))
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=limits.get("body", 0))
    app.add_middleware(SecurityHeadersMiddleware)

    @app.get("/items")
    async def items():
        return {"ok": True}

    @app.post("/items")
    async def create(payload: dict):
        return {"size": len(str(payload))}

    @app.get("/health/live")
    async def live():
        return {"status": "ok"}

    return app


def test_security_headers_present():
    res = TestClient(_app()).get("/items")
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.headers["referrer-policy"] == "no-referrer"
    assert res.headers["cache-control"] == "no-store"
    assert "strict-transport-security" not in res.headers  # plain http


def test_hsts_only_over_tls():
    res = TestClient(_app()).get("/items", headers={"x-forwarded-proto": "https"})
    assert "max-age" in res.headers["strict-transport-security"]


def test_oversized_body_is_413_problem():
    client = TestClient(_app(body=100))
    ok = client.post("/items", json={"a": "x"})
    assert ok.status_code == 200
    big = client.post("/items", json={"a": "x" * 500})
    assert big.status_code == 413
    assert big.headers["content-type"].startswith("application/problem+json")
    assert big.json()["code"] == "request.too_large"


def test_rate_limit_returns_429_with_retry_after():
    client = TestClient(_app(read=3))
    assert [client.get("/items").status_code for _ in range(3)] == [200, 200, 200]
    limited = client.get("/items")
    assert limited.status_code == 429
    assert int(limited.headers["retry-after"]) >= 1
    assert limited.json()["code"] == "rate_limited"
    # Probes are never limited, and the write bucket is separate.
    assert client.get("/health/live").status_code == 200
    assert client.post("/items", json={}).status_code == 200


def test_zero_disables_the_limit():
    client = TestClient(_app(read=0))
    assert all(client.get("/items").status_code == 200 for _ in range(50))
