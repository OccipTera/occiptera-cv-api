"""Plan 05: GET/POST /api/v1/jobs (cursor list with stats, one-call draft create)."""

import pytest
from fastapi.testclient import TestClient

from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from foundry_api.storage import entities


def seed(c, job_id, user_id=None, status=TrackingJobStatus.COMPLETED, draft=False):
    from foundry_api.auth.service import USER_ID_BASE

    job = TrackingJob(
        job_id=job_id, video_file=f"{job_id}.mp4", output_dir="x", objects=[], status=status, draft=draft,
        created_at=f"2026-11-14T00:00:{int(job_id) % 60:02d}+00:00", updated_at="2026-11-14T00:00:00+00:00",
        user_id=user_id if user_id is not None else USER_ID_BASE,
    )
    c.job_repo.upsert(entities.job_to_entity(job))


@pytest.fixture()
def env(fake_container):
    from foundry_api.main import app

    with TestClient(app) as client:
        yield client, fake_container


def test_cursor_pages_through_all_jobs_once(env):
    client, c = env
    for i in range(1, 6):
        seed(c, str(2000 + i))
    seen, cursor = [], None
    while True:
        res = client.get("/api/v1/jobs", params={"limit": 2, **({"cursor": cursor} if cursor else {})})
        assert res.status_code == 200
        body = res.json()
        assert body["total"] == 5
        seen += [i["jobId"] for i in body["items"]]
        cursor = body.get("nextCursor")
        if not cursor:
            break
    assert sorted(seen) == [str(2000 + i) for i in range(1, 6)]


def test_first_page_carries_stats_and_cards_are_camel_case(env):
    client, c = env
    seed(c, "2001")
    body = client.get("/api/v1/jobs").json()
    assert body["stats"] is not None and "jobs" in body["stats"]
    card = body["items"][0]
    assert card["jobId"] == "2001" and "objectsCount" in card and "createdAt" in card


def test_running_jobs_get_a_live_block(env):
    client, c = env
    seed(c, "2002", status=TrackingJobStatus.TRACKING)
    card = client.get("/api/v1/jobs").json()["items"][0]
    assert card["live"]["stage"] == "tracking"


def test_other_users_jobs_are_not_listed(env):
    from foundry_api.auth.service import USER_ID_BASE

    client, c = env
    seed(c, "2001")
    seed(c, "2003", USER_ID_BASE + 5)
    assert [i["jobId"] for i in client.get("/api/v1/jobs").json()["items"]] == ["2001"]


@pytest.mark.parametrize("params", [{"status": "bogus"}, {"limit": 0}, {"cursor": "not-a-cursor"}])
def test_bad_query_is_a_client_error(env, params):
    client, _ = env
    assert client.get("/api/v1/jobs", params=params).status_code in (400, 422)


def test_create_makes_a_draft_with_classes_in_one_call(env):
    client, c = env
    res = client.post("/api/v1/jobs", json={"classes": [{"name": "car"}, {"name": "bus", "color": "#f00"}]})
    assert res.status_code == 201
    job_id = res.json()["jobId"]
    assert res.json()["draft"] is True and res.headers["location"] == f"/api/v1/jobs/{job_id}"
    detail = client.get(f"/api/v1/jobs/{job_id}", params={"include": "classes"}).json()
    assert [k["name"] for k in detail["classes"]] == ["car", "bus"]


def test_create_without_a_body_field_makes_an_empty_draft_and_rejects_unknown_fields(env):
    client, _ = env
    assert client.post("/api/v1/jobs", json={}).status_code == 201
    assert client.post("/api/v1/jobs", json={"nope": 1}).status_code == 422


STALE = {"If-Match": 'W/"stale"'}


def test_get_returns_an_etag_and_patch_needs_it(env):
    client, c = env
    seed(c, "2001")
    got = client.get("/api/v1/jobs/2001")
    etag = got.headers["etag"]
    assert got.json()["job"]["datasetPath"] is None
    assert client.patch("/api/v1/jobs/2001", json={"datasetPath": "a/b"}).status_code == 428
    assert client.patch("/api/v1/jobs/2001", json={"datasetPath": "a/b"}, headers=STALE).status_code == 412
    ok = client.patch("/api/v1/jobs/2001", json={"datasetPath": "a/b"}, headers={"If-Match": etag})
    assert ok.status_code == 200 and ok.headers["etag"] != etag
    after = client.get("/api/v1/jobs/2001")
    assert after.json()["job"]["datasetPath"] == "a/b" and after.headers["etag"] == ok.headers["etag"]
    # The old validator no longer matches: a second writer using it is refused.
    assert client.patch("/api/v1/jobs/2001", json={"datasetPath": "c"}, headers={"If-Match": etag}).status_code == 412


def test_patch_can_clear_the_dataset_path_and_rejects_unknown_fields(env):
    client, c = env
    seed(c, "2001")

    def etag():
        return client.get("/api/v1/jobs/2001").headers["etag"]

    client.patch("/api/v1/jobs/2001", json={"datasetPath": "x"}, headers={"If-Match": etag()})
    client.patch("/api/v1/jobs/2001", json={"datasetPath": None}, headers={"If-Match": etag()})
    assert client.get("/api/v1/jobs/2001").json()["job"]["datasetPath"] is None
    assert client.patch("/api/v1/jobs/2001", json={"nope": 1}, headers={"If-Match": etag()}).status_code == 422


def test_delete_removes_the_job_and_honours_if_match(env):
    client, c = env
    seed(c, "2001")
    assert client.delete("/api/v1/jobs/2001", headers=STALE).status_code == 412
    assert client.delete("/api/v1/jobs/2001").status_code == 200
    assert client.get("/api/v1/jobs/2001").status_code == 404


def test_other_users_job_cannot_be_patched_or_deleted(env):
    from foundry_api.auth.service import USER_ID_BASE

    client, c = env
    seed(c, "2003", USER_ID_BASE + 5)
    assert client.patch("/api/v1/jobs/2003", json={}, headers={"If-Match": "*"}).status_code == 404
    assert client.delete("/api/v1/jobs/2003").status_code == 404
