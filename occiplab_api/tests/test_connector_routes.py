"""The connector route table: every /connector/v1 route but pair requires the
connector's credential, and the public OpenAPI carries no /connector/v1 path."""

from __future__ import annotations

from fastapi import FastAPI

from occiplab_api.api.connector.auth import require_connector
from occiplab_api.api.connector.router import build_router
from occiplab_api.api.problem import install_problem_handlers
from occiplab_api.auth.pipeline import _is_public


def _calls(dependant):
    seen = []
    stack = list(dependant.dependencies)
    while stack:
        dep = stack.pop()
        seen.append(dep.call)
        stack.extend(dep.dependencies)
    return seen


def _connector_routes():
    """Every effective /connector/v1 route, whether FastAPI has flattened it or still holds the router lazily."""
    app = FastAPI()
    install_problem_handlers(app)
    app.include_router(build_router())
    out = []
    for route in app.routes:
        flattened = route.effective_route_contexts() if hasattr(route, "effective_route_contexts") else [route]
        for item in flattened:
            if hasattr(item, "dependant") and getattr(item, "path", "").startswith("/connector/v1/"):
                out.append(item)
    return out


def test_there_are_connector_routes_to_check():
    assert len(_connector_routes()) >= 6


def test_every_connector_route_but_pair_requires_the_connector_credential():
    missing = [
        f"{sorted(r.methods or [])} {r.path}"
        for r in _connector_routes()
        if r.path != "/connector/v1/pair" and require_connector not in _calls(r.dependant)
    ]
    assert not missing, "connector routes without require_connector:\n" + "\n".join(missing)


def test_pair_is_the_only_connector_route_without_the_credential():
    open_routes = [r.path for r in _connector_routes() if require_connector not in _calls(r.dependant)]
    assert open_routes == ["/connector/v1/pair"]


def test_the_pipeline_treats_connector_routes_as_non_user():
    assert _is_public("/connector/v1/pair")
    assert _is_public("/connector/v1/heartbeat")
    assert _is_public("/connector/v1/assignments:next")
    assert _is_public("/connector/v1/bundles/tracking")
    # And a user token is never enough: the middleware lets them through to the
    # route's own dependency, which only accepts the connector's credential.
    assert not _is_public("/api/v1/compute/pairing-codes")


def test_the_public_openapi_has_no_connector_path():
    from occiplab_api.export_openapi import build_schema

    schema = build_schema(public=True)
    connector_paths = [p for p in schema["paths"] if p.startswith("/connector/")]
    assert connector_paths == []


def test_the_full_openapi_has_no_connector_path_either():
    from occiplab_api.export_openapi import build_schema

    schema = build_schema(public=False)
    connector_paths = [p for p in schema["paths"] if p.startswith("/connector/")]
    assert connector_paths == []


def test_the_middleware_is_registered_on_the_real_app():
    from occiplab_api.main import app

    middleware = [m.cls.__name__ for m in app.user_middleware]
    assert "AuthPipelineMiddleware" in middleware
