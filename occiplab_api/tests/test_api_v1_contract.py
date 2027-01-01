"""Contract rules every /api/v1 route must keep.

Checked across the whole route table, so a new route is covered without anyone
remembering to add a test:

* reading never writes (no GET changes storage),
* every list has an upper limit,
* every error is ``application/problem+json`` with a code and a trace id, and
  never shows a stack trace.
"""

import re

import pytest
from fastapi.testclient import TestClient

from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from occiplab_api.storage import entities

JOB = "1001"
# Streams never end under a test client; they are covered by the realtime tests.
STREAMS = {"/api/v1/jobs/{job_id}/events", "/api/v1/me/job-updates"}
# Writing the signed-in user's own row on first sight is the sign-in pipeline, not the route.
USER_TABLES = {"user_repo", "user_identity_repo"}


@pytest.fixture()
def env(fake_container):
    from occiplab_api.auth.service import USER_ID_BASE
    from occiplab_api.main import app

    fake_container.job_repo.upsert(entities.job_to_entity(TrackingJob(
        job_id=JOB, video_file="clip.mp4", output_dir=f"blob://d/{JOB}/", objects=[],
        status=TrackingJobStatus.COMPLETED, created_at="2026-11-14T00:00:00+00:00",
        updated_at="2026-11-14T00:00:00+00:00", user_id=USER_ID_BASE,
    )))
    with TestClient(app) as client:
        client.get("/api/v1/me")  # the signed-in user exists before we start counting writes
        yield client, fake_container


def _routes():
    from occiplab_api.main import app

    for route in app.routes:
        flattened = route.effective_route_contexts() if hasattr(route, "effective_route_contexts") else [route]
        for item in flattened:
            if getattr(item, "path", "").startswith("/api/v1/") and hasattr(item, "dependant"):
                yield item


def _fill(path: str) -> str:
    return re.sub(r"\{[a-z_]+\}", lambda m: JOB if m.group(0) == "{job_id}" else "x", path)


WRITE_NAMES = ("upsert", "create", "delete", "update", "put", "merge", "upload", "copy", "move", "set_hash", "add")


def _only_the_card_summary(label: str, args: tuple) -> bool:
    """The one write a read may make: the job list and the job page save a job's card summary (step, latest version) on its own row.

    It is additive columns only, made once per job and remade only when the job changes; it never touches what the job holds.
    """
    from occiplab_api.storage.entities import SUMMARY_COLUMNS

    if label not in ("job_repo.upsert", "job_repo.update_existing") or not args or not isinstance(args[0], dict):
        return False
    return set(args[0]) <= {"PartitionKey", "RowKey", *SUMMARY_COLUMNS}


def _spy_on_writes(container):
    """Wrap every write-looking method on the storage objects; return the list of calls."""
    calls: list[str] = []

    def wrap(owner_name, owner):
        for name in dir(owner):
            if name.startswith("_") or not any(name.startswith(w) or name.endswith(w) for w in WRITE_NAMES):
                continue
            original = getattr(owner, name, None)
            if not callable(original):
                continue

            def spy(*args, __orig=original, __label=f"{owner_name}.{name}", **kwargs):
                if not _only_the_card_summary(__label, args):
                    calls.append(__label)
                return __orig(*args, **kwargs)

            try:
                setattr(owner, name, spy)
            except (AttributeError, TypeError):
                pass

    for attr in ("job_repo", "video_repo", "object_repo", "class_repo", "steps_repo", "review_repo",
                 "reannotation_repo", "training_repo", "run_repo", "counter_repo", "blob_client"):
        owner = getattr(container, attr, None)
        if owner is not None and attr not in USER_TABLES:
            wrap(attr, owner)
    return calls


def test_no_get_route_writes_anything(env):
    client, container = env
    writes = _spy_on_writes(container)
    checked = 0
    for route in _routes():
        if "GET" not in (route.methods or set()) or route.path in STREAMS:
            continue
        client.get(_fill(route.path))
        checked += 1
    assert checked >= 15
    assert not writes, f"GET requests wrote to storage: {sorted(set(writes))}"
    # The spy itself works: a deliberate write is seen.
    container.job_repo.upsert(container.job_repo.get(JOB))
    assert "job_repo.upsert" in writes


def test_every_list_endpoint_has_an_upper_limit(env):
    missing = []
    for route in _routes():
        if "GET" not in (route.methods or set()):
            continue
        for param in route.dependant.query_params:
            if param.name != "limit":
                continue
            constraints = " ".join(str(m) for m in getattr(param.field_info, "metadata", []))
            if "Le(" not in constraints and "le=" not in constraints:
                missing.append(route.path)
    assert not missing, f"limit has no upper bound on: {missing}"


def test_oversized_limits_are_refused_or_clamped(env):
    client, _ = env
    for path in ("/api/v1/jobs", f"/api/v1/jobs/{JOB}/quality-issues", f"/api/v1/jobs/{JOB}/dataset/files",
                 f"/api/v1/jobs/{JOB}/logs"):
        res = client.get(path, params={"limit": 10_000_000})
        assert res.status_code in (200, 404, 422, 503), path
        if res.status_code == 200:
            body = res.json()
            items = body.get("items", [])
            assert len(items) <= 1000, path


ERRORS = [
    ("GET", "/api/v1/jobs/missing-job", None, 404),
    ("GET", "/api/v1/no-such-route", None, 404),
    ("DELETE", "/api/v1/me", None, 405),
    ("PATCH", f"/api/v1/jobs/{JOB}", {"datasetPath": "x"}, 428),
    ("PUT", f"/api/v1/jobs/{JOB}/annotations", {"objects": []}, 428),
    ("POST", "/api/v1/jobs", {"classes": "nope"}, 422),
    ("POST", f"/api/v1/jobs/{JOB}/reanchors", {"items": []}, 422),
    ("PATCH", f"/api/v1/jobs/{JOB}/quality-issues", {"action": "explode"}, 422),
    ("GET", f"/api/v1/jobs/{JOB}/dataset/files/content?path=a", None, 404),
]


@pytest.mark.parametrize("method,path,body,status", ERRORS)
def test_every_error_is_problem_json_with_a_code_and_trace_id_and_no_stack_trace(env, method, path, body, status):
    client, _ = env
    res = client.request(method, path, json=body)
    assert res.status_code == status, res.text
    assert res.headers["content-type"].startswith("application/problem+json")
    payload = res.json()
    assert payload["status"] == status and payload["code"] and payload["traceId"]
    assert "Traceback" not in res.text and ".py" not in res.text


CODED = [
    ("GET", "/api/v1/jobs/missing-job", None, 404, "job.not_found"),
    ("GET", "/api/v1/jobs/missing-job/review/frames?from=0&count=1", None, 404, "job.not_found"),
    ("PATCH", f"/api/v1/jobs/{JOB}", {"datasetPath": "x"}, 428, "precondition.required"),
    ("PATCH", f"/api/v1/jobs/{JOB}", {"datasetPath": "x"}, 412, "precondition.failed"),
    ("GET", f"/api/v1/jobs/{JOB}/dataset", None, 404, "dataset.not_found"),
    ("GET", f"/api/v1/jobs/{JOB}/dataset/files/content?path=masks/x.png", None, 404, "dataset.file_not_found"),
    ("GET", f"/api/v1/jobs/{JOB}", "bad-include", 400, "request.invalid_include"),
    ("GET", "/api/v1/training-runs/nope", None, 404, "run.not_found"),
]


@pytest.mark.parametrize("method,path,body,status,code", CODED)
def test_the_errors_clients_act_on_have_stable_codes(env, method, path, body, status, code):
    client, _ = env
    headers = {"If-Match": 'W/"stale"'} if status == 412 else {}
    if body == "bad-include":
        res = client.get(path, params={"include": "bogus"})
    else:
        res = client.request(method, path, json=body, headers=headers)
    assert res.status_code == status and res.json()["code"] == code, res.text


def test_the_documented_error_codes_match_the_rules():
    from pathlib import Path

    from occiplab_api.api.problem import CODE_RULES

    # The repository root in both layouts: the monorepo and the API's own repository.
    root = next(p for p in Path(__file__).resolve().parents if (p / "docs" / "openapi.v1.json").is_file())
    text = (root / "docs" / "api.md").read_text(encoding="utf-8")
    for _status, _phrase, code, _meaning in CODE_RULES:
        assert f"`{code}`" in text
