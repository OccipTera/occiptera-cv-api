"""The workspace tells the page about the timeline preview sprite only when the media check made one."""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

LAYOUT = {"cols": 10, "rows": 10, "count": 100, "tileWidth": 160, "tileHeight": 90, "intervalSeconds": 2.5}


@pytest.fixture()
def client(fake_container):
    from foundry_api.main import app

    with TestClient(app) as test_client:
        yield test_client, fake_container


def _job_with_video(test_client, container, scrub: dict | None) -> str:
    from foundry_api.blob import keys
    from foundry_api.storage import entities

    job_id = test_client.post("/api/v1/jobs", json={"classes": []}).json()["jobId"]
    bucket = container.settings.blob.video_container
    container.blob_client.upload_bytes(b"video", bucket, keys.video_key(job_id, "abc.mp4"))
    if scrub:
        container.blob_client.upload_bytes(b"\xff\xd8sprite\xff\xd9", bucket, keys.scrub_key(job_id, "abc.mp4"))
    row = entities.video_to_entity(
        "abc.mp4", size_bytes=5, width=1280, height=720, fps=25.0, frame_count=6250,
        uploaded_at="2026-11-14T00:00:00+00:00", job_ids=[job_id], job_id=job_id, status="ready",
    )
    row["scrub"] = json.dumps(scrub) if scrub else ""
    container.video_repo.upsert(row)
    job = container.services["job"].get_live(job_id)
    job.video_file = "abc.mp4"
    asyncio.run(container.services["job"].persist(job))
    return job_id


def test_a_video_with_previews_exposes_the_layout_and_an_api_path_to_the_sprite(client):
    test_client, container = client
    job_id = _job_with_video(test_client, container, LAYOUT)
    body = test_client.get(f"/api/v1/jobs/{job_id}", params={"include": "video,media"}).json()
    assert body["video"]["scrub"] == LAYOUT
    # An API path, not a storage link: the sprite is read through the scrub route with sign-in.
    assert body["media"]["scrubUrl"] == f"/api/v1/jobs/{job_id}/scrub"
    assert "sig=" not in body["media"]["scrubUrl"] and "devstoreaccount" not in body["media"]["scrubUrl"]


def test_a_video_without_previews_has_neither_the_layout_nor_the_link(client):
    test_client, container = client
    job_id = _job_with_video(test_client, container, None)
    body = test_client.get(f"/api/v1/jobs/{job_id}", params={"include": "video,media"}).json()
    assert "scrub" not in body["video"]
    assert "scrubUrl" not in body["media"] and "videoUrl" in body["media"]


def test_a_damaged_layout_in_the_row_is_ignored_instead_of_breaking_the_page(client):
    test_client, container = client
    job_id = _job_with_video(test_client, container, LAYOUT)
    row = container.video_repo.get("abc.mp4")
    row["scrub"] = "{not json"
    container.video_repo.upsert(row)
    response = test_client.get(f"/api/v1/jobs/{job_id}", params={"include": "video,media"})
    assert response.status_code == 200
    assert "scrub" not in response.json()["video"] and "scrubUrl" not in response.json()["media"]


def test_the_sprite_key_sits_beside_the_thumbnail():
    from foundry_api.blob import keys

    assert keys.scrub_key("1001", "abc.mp4") == "1001/abc.mp4.sprite.jpg"
