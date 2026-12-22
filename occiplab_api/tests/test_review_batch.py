"""The review batch route: ``GET /api/v1/jobs/{jobId}/review/frames``.

One request answers a range of frames (at most ``REVIEW_BATCH_MAX_FRAMES``):
the index and the overrides document are read once per batch, not once per
frame, and the picture URLs it hands out carry the file's ETag (``v``) so the
browser can cache each picture.
"""

import pytest
from fastapi.testclient import TestClient

from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from occiplab_api.storage import entities

V1 = "/api/v1/jobs/job-a/review"
CONTENT = "/api/v1/jobs/job-a/dataset/files/content"


@pytest.fixture(autouse=True)
def _clear_docs_cache():
    """The review documents cache is module-level state: keep tests independent."""
    from occiplab_api.services import review_service

    review_service._DOCS_CACHE.clear()
    yield
    review_service._DOCS_CACHE.clear()


def _seed_job(c, job_id, user_id):
    c.job_repo.upsert(entities.job_to_entity(TrackingJob(
        job_id=job_id, video_file="v.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        draft=False, created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00",
        user_id=user_id,
    )))


@pytest.fixture()
def indexed(fake_container):
    """A published dataset that carries a review index; staging must not be used."""
    from pathlib import Path

    from cvf_core.domain.review_index import write_review_index
    from occiplab_api.auth.service import USER_ID_BASE
    from occiplab_api.tests.test_training_routes import _make_dataset

    c = fake_container
    dataset_dir = _make_dataset(c, Path(c.settings.upload_dir), "job-a")
    write_review_index(dataset_dir)
    c.staging.publish_directory(c.settings.blob.dataset_container, "job-a/", dataset_dir)

    def forbidden(*_a, **_k):
        raise AssertionError("review must not stage the dataset when an index exists")

    c.staging.stage_dataset = forbidden
    c.staging.stage_prefix = forbidden
    _seed_job(c, "job-a", USER_ID_BASE)

    from occiplab_api.main import app

    with TestClient(app) as client:
        yield client, c


@pytest.fixture()
def legacy(fake_container):
    """A published dataset without a review index: the legacy staging path."""
    from pathlib import Path

    from occiplab_api.auth.service import USER_ID_BASE
    from occiplab_api.tests.test_training_routes import _make_dataset

    c = fake_container
    _make_dataset(c, Path(c.settings.upload_dir), "job-a")
    _seed_job(c, "job-a", USER_ID_BASE)

    from occiplab_api.main import app

    with TestClient(app) as client:
        yield client, c


# ---------------------------------------------------------------------------
# The batch answers each frame what the single route answers
# ---------------------------------------------------------------------------

def test_the_batch_answers_each_frame_what_the_single_route_answers(indexed):
    client, _ = indexed
    assert client.put(f"{V1}/overrides", json={"frames": {"000000": {"1": [50, 60, 30, 40]}}}).status_code == 200
    batch = client.get(f"{V1}/frames", params={"from": 0, "count": 2}).json()
    assert [entry["frame"] for entry in batch["frames"]] == [0, 1]
    for entry in batch["frames"]:
        single = client.get(f"{V1}/frames/{entry['frame']}").json()
        assert entry["boxes"] == single["boxes"]
        assert entry["overrides"] == single["overrides"]
        assert entry["imageUrl"] == single["imageUrl"]
    assert batch["frames"][0]["overrides"] == {"1": [50.0, 60.0, 30.0, 40.0]}


def test_the_batch_works_on_a_legacy_dataset(legacy):
    client, _ = legacy
    batch = client.get(f"{V1}/frames", params={"from": 0, "count": 2}).json()
    assert [entry["frame"] for entry in batch["frames"]] == [0, 1]
    assert batch["frames"][0]["boxes"][0] == {"objectId": 1, "bbox": [10, 20, 30, 40]}
    for entry in batch["frames"]:
        single = client.get(f"{V1}/frames/{entry['frame']}").json()
        assert entry["boxes"] == single["boxes"]
        assert entry["overrides"] == single["overrides"]


def test_a_range_over_the_end_yields_only_what_exists(indexed):
    client, _ = indexed
    assert client.get(f"{V1}/frames", params={"from": 5, "count": 3}).json() == {"frames": []}
    body = client.get(f"{V1}/frames", params={"from": 1, "count": 10}).json()
    assert [entry["frame"] for entry in body["frames"]] == [1]


# ---------------------------------------------------------------------------
# Bad ranges are refused
# ---------------------------------------------------------------------------

def test_bad_ranges_are_refused(indexed):
    client, _ = indexed
    assert client.get(f"{V1}/frames", params={"from": 0, "count": 0}).status_code == 422
    assert client.get(f"{V1}/frames", params={"from": -1, "count": 1}).status_code == 422
    assert client.get(f"{V1}/frames", params={"from": 0}).status_code == 422  # count missing
    assert client.get(f"{V1}/frames").status_code == 422  # both missing
    above = client.get(f"{V1}/frames", params={"from": 0, "count": 65})  # the default limit is 64
    assert above.status_code == 422
    assert above.headers["content-type"].startswith("application/problem+json")


def test_a_lowered_batch_limit_is_honoured(indexed, monkeypatch):
    from cvf_core.settings import tunables

    client, _ = indexed
    monkeypatch.setenv("REVIEW_BATCH_MAX_FRAMES", "1")
    tunables.reset_tunables_cache()
    try:
        assert client.get(f"{V1}/frames", params={"from": 0, "count": 1}).status_code == 200
        assert client.get(f"{V1}/frames", params={"from": 0, "count": 2}).status_code == 422
    finally:
        monkeypatch.undo()
        tunables.reset_tunables_cache()


# ---------------------------------------------------------------------------
# Ownership
# ---------------------------------------------------------------------------

def test_the_batch_route_is_owner_only_and_unknown_jobs_are_404(fake_container):
    from occiplab_api.auth.service import USER_ID_BASE

    c = fake_container
    _seed_job(c, "mine", USER_ID_BASE)
    _seed_job(c, "theirs", USER_ID_BASE + 3)
    from occiplab_api.main import app

    with TestClient(app) as client:
        assert client.get("/api/v1/jobs/theirs/review/frames", params={"from": 0, "count": 1}).status_code == 404
        assert client.get("/api/v1/jobs/nope/review/frames", params={"from": 0, "count": 1}).status_code == 404
        # A job the caller owns but that has no dataset yet is also a 404.
        assert client.get("/api/v1/jobs/mine/review/frames", params={"from": 0, "count": 1}).status_code == 404


# ---------------------------------------------------------------------------
# The cache: one download per change, not per request
# ---------------------------------------------------------------------------

def test_two_batches_download_the_overrides_document_once(indexed):
    from cvf_core.blob import keys
    from occiplab_api.services.review_service import OVERRIDES_KEY

    client, c = indexed
    assert client.put(f"{V1}/overrides", json={"frames": {"000001": {"1": [5, 6, 7, 8]}}}).status_code == 200
    c.blob_client.calls.clear()  # count only what the batches read
    client.get(f"{V1}/frames", params={"from": 0, "count": 2})
    client.get(f"{V1}/frames", params={"from": 0, "count": 2})
    overrides = [
        call for call in c.blob_client.calls
        if call.startswith("download_bytes") and keys.dataset_key("job-a", OVERRIDES_KEY) in call
    ]
    assert len(overrides) == 1


def test_a_save_shows_up_in_the_next_batch(indexed):
    client, _ = indexed
    client.get(f"{V1}/frames", params={"from": 0, "count": 2})  # warm the cache
    client.put(f"{V1}/overrides", json={"frames": {"000001": {"1": [5, 6, 7, 8]}}})
    batch = client.get(f"{V1}/frames", params={"from": 0, "count": 2}).json()
    assert batch["frames"][1]["overrides"] == {"1": [5.0, 6.0, 7.0, 8.0]}


def test_the_second_batch_costs_n_plus_two_property_reads(indexed):
    client, c = indexed
    client.get(f"{V1}/frames", params={"from": 0, "count": 2})  # warm the cache
    c.blob_client.calls.clear()
    client.get(f"{V1}/frames", params={"from": 0, "count": 2})
    calls = c.blob_client.calls
    # Two pictures + the index + the overrides document: all property reads, no download, no get_size.
    assert len(calls) == 4
    assert all(call.startswith("get_properties") for call in calls)


# ---------------------------------------------------------------------------
# The picture route: one storage call, ETag caching
# ---------------------------------------------------------------------------

def test_a_picture_request_is_one_storage_call(indexed):
    client, c = indexed
    c.blob_client.calls.clear()
    res = client.get(CONTENT, params={"path": "previews/000000.jpg"})
    assert res.status_code == 200
    assert len(c.blob_client.calls) == 1
    assert c.blob_client.calls[0].startswith("open_range_stream")


def test_a_matching_if_none_match_is_a_304_without_reading(indexed):
    client, c = indexed
    res = client.get(CONTENT, params={"path": "previews/000000.jpg"})
    etag = res.headers["etag"]
    c.blob_client.calls.clear()
    cond = client.get(CONTENT, params={"path": "previews/000000.jpg"}, headers={"If-None-Match": etag})
    assert cond.status_code == 304
    assert cond.headers["etag"] == etag
    assert len(c.blob_client.calls) == 1
    assert c.blob_client.calls[0].startswith("get_properties")


def test_a_non_matching_if_none_match_is_a_200(indexed):
    client, _ = indexed
    res = client.get(CONTENT, params={"path": "previews/000000.jpg"}, headers={"If-None-Match": '"stale"'})
    assert res.status_code == 200
    assert res.content


def test_the_immutable_header_only_when_v_matches(indexed):
    client, _ = indexed
    res = client.get(CONTENT, params={"path": "previews/000000.jpg"})
    etag = res.headers["etag"].strip('"')
    assert res.headers["cache-control"] == "private, max-age=60"  # no v
    fresh = client.get(CONTENT, params={"path": "previews/000000.jpg", "v": etag})
    assert fresh.headers["cache-control"] == "private, max-age=31536000, immutable"
    stale = client.get(CONTENT, params={"path": "previews/000000.jpg", "v": "stale"})
    assert stale.headers["cache-control"] == "private, max-age=60"


def test_a_rewritten_picture_changes_the_urls_v(indexed):
    from cvf_core.blob import keys

    client, c = indexed
    first = client.get(f"{V1}/frames/0").json()["imageUrl"]
    c.blob_client.upload_bytes(
        b"\xff\xd8\xff rewritten", c.settings.blob.dataset_container,
        keys.dataset_key("job-a", "previews/000000.jpg"),
    )
    second = client.get(f"{V1}/frames/0").json()["imageUrl"]
    assert first != second


def test_an_empty_file_is_a_200_with_an_empty_body(indexed):
    from cvf_core.blob import keys

    client, c = indexed
    c.blob_client.upload_bytes(b"", c.settings.blob.dataset_container, keys.dataset_key("job-a", "labels/empty.txt"))
    res = client.get(CONTENT, params={"path": "labels/empty.txt"})
    assert res.status_code == 200
    assert res.content == b""
    assert "etag" not in res.headers
    assert res.headers["cache-control"] == "private, max-age=60"


def test_a_file_too_large_to_preview_is_413(indexed):
    from cvf_core.blob import keys

    client, c = indexed
    c.blob_client.upload_bytes(
        b"x" * (11 * 1024 * 1024), c.settings.blob.dataset_container,
        keys.dataset_key("job-a", "labels/huge.txt"),
    )
    assert client.get(CONTENT, params={"path": "labels/huge.txt"}).status_code == 413


def test_a_storage_outage_is_a_503_with_and_without_if_none_match(indexed):
    client, c = indexed
    c.blob_client.healthy = False
    for headers in ({}, {"If-None-Match": '"any"'}):
        res = client.get(CONTENT, params={"path": "previews/000000.jpg"}, headers=headers)
        assert res.status_code == 503, res.text
