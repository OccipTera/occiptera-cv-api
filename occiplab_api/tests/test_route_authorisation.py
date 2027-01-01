"""Every /api/v1 route is behind a signed-in user, and job/run routes check ownership.

The guarantee comes from the route table, not from each handler
remembering to check. Add a route without the right dependency and this fails.
"""

from occiplab_api.auth.access import require_job_access, require_run_access, require_video_access
from occiplab_api.dependencies import get_current_user

# Routes that are deliberately open. Keep this list short and justified.
OPEN = {"/api/v1/auth/config"}  # the browser asks how to sign in before it has a token


def _calls(dependant):
    seen = []
    stack = list(dependant.dependencies)
    while stack:
        dep = stack.pop()
        seen.append(dep.call)
        stack.extend(dep.dependencies)
    return seen


def _v1_routes():
    """Every effective /api/v1 route, whether FastAPI has flattened it or still holds the router lazily."""
    from occiplab_api.main import app

    for route in app.routes:
        flattened = route.effective_route_contexts() if hasattr(route, "effective_route_contexts") else [route]
        for item in flattened:
            path = getattr(item, "path", "")
            if hasattr(item, "dependant") and path.startswith("/api/v1/"):
                yield item


def test_there_are_v1_routes_to_check():
    assert len(list(_v1_routes())) >= 25


def test_every_v1_route_requires_a_signed_in_user():
    missing = [
        f"{sorted(r.methods or [])} {r.path}"
        for r in _v1_routes()
        if r.path not in OPEN and get_current_user not in _calls(r.dependant) and require_video_access not in _calls(r.dependant)
    ]
    assert not missing, "routes without a user dependency:\n" + "\n".join(missing)


def test_every_job_route_checks_that_the_caller_owns_the_job():
    missing = [
        f"{sorted(r.methods or [])} {r.path}"
        for r in _v1_routes()
        if "{job_id}" in r.path and require_job_access not in _calls(r.dependant) and require_video_access not in _calls(r.dependant)
    ]
    assert not missing, "job routes without require_job_access:\n" + "\n".join(missing)


def test_every_training_run_route_checks_that_the_caller_owns_the_run():
    missing = [
        f"{sorted(r.methods or [])} {r.path}"
        for r in _v1_routes()
        if "{run_id}" in r.path and "/tracking-runs/" not in r.path and "/jobs/{job_id}/runs/" not in r.path
        and require_run_access not in _calls(r.dependant)
    ]
    assert not missing, "training-run routes without require_run_access:\n" + "\n".join(missing)


def test_every_generic_job_run_route_checks_that_the_caller_owns_the_job():
    """The generic run routes (``/jobs/{job_id}/runs/...``, any kind of run) are checked against the job's owner."""
    missing = [
        f"{sorted(r.methods or [])} {r.path}"
        for r in _v1_routes()
        if "/jobs/{job_id}/runs" in r.path and require_job_access not in _calls(r.dependant)
    ]
    assert not missing, "generic run routes without require_job_access:\n" + "\n".join(missing)


def test_the_app_serves_only_versioned_internal_and_health_routes():
    """The first client's unversioned routes (/tracking, /training, /datasets, /quality-check, ...) are gone."""
    from occiplab_api.main import app

    allowed = ("/api/v1/", "/internal/v1/", "/health/")
    docs = {"/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect", "/"}
    stray = sorted(
        {route.path for route in app.routes if hasattr(route, "path")
         and not route.path.startswith(allowed) and route.path not in docs}
    )
    assert stray == [], f"routes outside /api/v1, /internal/v1 and /health: {stray}"


def test_every_dataset_route_checks_that_the_caller_owns_the_dataset():
    from occiplab_api.auth.access import require_dataset_access

    missing = [
        f"{sorted(r.methods or [])} {r.path}"
        for r in _v1_routes()
        if "{dataset_id}" in r.path and require_dataset_access not in _calls(r.dependant)
    ]
    assert not missing, "dataset routes without require_dataset_access:\n" + "\n".join(missing)


def test_the_all_runs_list_is_scoped_to_the_signed_in_user():
    """``GET /api/v1/runs`` has no job or run id in its path: it asks the table for the caller's rows only, and needs a user."""
    routes = [r for r in _v1_routes() if r.path == "/api/v1/runs"]
    assert [sorted(r.methods or []) for r in routes] == [["GET"]]
    assert get_current_user in _calls(routes[0].dependant)
