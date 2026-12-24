"""Q21: the playback rendition of the video ticket — issuing it, the route that serves the copy, and the deletes that remove it."""

import asyncio

import pytest
from fastapi.testclient import TestClient

from cvf_core.blob import keys
from cvf_core.queue.messages import JobKind
from occiplab_api.auth.service import USER_ID_BASE
from occiplab_api.services import playback_ticket as pt
from occiplab_api.storage import entities

VIDEO = b"0123456789" * 100
COPY = b"abcdefghij" * 90  # a different length than VIDEO: the fake ETag is md5(size-mtime), so the two differ
OTHER_USER = USER_ID_BASE + 9


@pytest.fixture()
def client(fake_container):
    from occiplab_api.main import app

    fake_container.services["video_uploads"].register_run_listener()
    with TestClient(app) as test_client:
        yield test_client, fake_container


def _job(test_client, container, name: str = "abc.mp4") -> str:
    job_id = test_client.post("/api/v1/jobs", json={"classes": []}).json()["jobId"]
    container.blob_client.upload_bytes(VIDEO, container.settings.blob.video_container, keys.video_key(job_id, name))
    job = container.services["job"].get_live(job_id)
    job.video_file = name
    asyncio.run(container.services["job"].persist(job))
    return job_id


def _ready_copy(container, job_id: str, name: str = "abc.mp4") -> None:
    """The Videos row says the copy is ready, and the copy's bytes are in the video container."""
    row = entities.video_to_entity(
        name, size_bytes=len(COPY), width=640, height=360, fps=30.0, frame_count=90,
        uploaded_at="2026-11-14T00:00:00+00:00", job_ids=[job_id], job_id=job_id,
    )
    row.update({"playbackState": "ready", "playbackKey": keys.playback_copy_key(job_id, name), "playbackEtag": "copy-etag"})
    container.video_repo.upsert(row)
    container.blob_client.upload_bytes(COPY, container.settings.blob.video_container, keys.playback_copy_key(job_id, name))


def _ticket(test_client, job_id: str, **body) -> dict:
    res = test_client.post(f"/api/v1/jobs/{job_id}/video-ticket", json=body or None)
    assert res.status_code == 200, res.text
    return res.json()


def _get(test_client, job_id: str, ticket: str, **headers):
    return test_client.get(f"/api/v1/jobs/{job_id}/video", params={"ticket": ticket},
                           headers={name.replace("_", "-"): value for name, value in headers.items()})


# -- issuing the ticket ---------------------------------------------------------

@pytest.mark.parametrize("row", [None, {"playbackState": "pending"}, {"playbackState": "ready", "playbackKey": "1/other.mp4.playback.mp4"}])
def test_a_playback_ticket_before_the_copy_is_ready_is_409(client, row):
    test_client, container = client
    job_id = _job(test_client, container)
    if row is not None:
        container.video_repo.upsert({**entities.video_to_entity(
            "abc.mp4", size_bytes=len(VIDEO), width=640, height=360, fps=30.0, frame_count=90,
            uploaded_at="2026-11-14T00:00:00+00:00", job_ids=[job_id], job_id=job_id), **row})
    res = test_client.post(f"/api/v1/jobs/{job_id}/video-ticket", json={"rendition": "playback"})
    assert res.status_code == 409, res.text
    assert res.json()["code"] == "video.playback_not_ready"


def test_a_source_ticket_is_issued_without_a_body_or_an_explicit_rendition(client):
    test_client, container = client
    job_id = _job(test_client, container)
    _ready_copy(container, job_id)
    for body in (None, {"rendition": "source"}):
        res = test_client.post(f"/api/v1/jobs/{job_id}/video-ticket", json=body)
        assert res.status_code == 200, res.text
        assert res.json()["rendition"] == "source"
        assert pt.verify(container.settings.video_ticket_secret, res.json()["ticket"], job_id).rendition == "source"
        # The source ticket reads the uploaded video, not the copy.
        assert _get(test_client, job_id, res.json()["ticket"]).content == VIDEO


@pytest.mark.parametrize("body", [{"rendition": "bogus"}, {"rendition": "PLAYBACK"}, {"rendition": 7}, {"rendition": ""}])
def test_a_rendition_other_than_the_two_is_422(client, body):
    test_client, container = client
    job_id = _job(test_client, container)
    res = test_client.post(f"/api/v1/jobs/{job_id}/video-ticket", json=body)
    assert res.status_code == 422, res.text
    assert res.json()["code"] == "request.validation_failed"


def test_a_playback_ticket_of_another_users_job_is_404_and_never_opens_another_job(client):
    test_client, container = client
    job_id = _job(test_client, container)
    _ready_copy(container, job_id)
    ticket = _ticket(test_client, job_id, rendition="playback")["ticket"]
    assert _get(test_client, job_id, ticket).status_code == 200
    # A foreign job is a 404, never a 403 — and a playback ticket never reads another job's copy.
    job = container.services["job"].get_live(job_id)
    job.user_id = OTHER_USER
    asyncio.run(container.services["job"].persist(job))
    assert _get(test_client, job_id, ticket).status_code == 404
    other = _job(test_client, container)
    _ready_copy(container, other)
    assert _get(test_client, other, ticket).status_code == 404


# -- the video route -----------------------------------------------------------

def test_a_playback_ticket_reads_the_copies_bytes_with_a_range(client):
    test_client, container = client
    job_id = _job(test_client, container)
    _ready_copy(container, job_id)
    ticket = _ticket(test_client, job_id, rendition="playback")["ticket"]
    res = _get(test_client, job_id, ticket, Range="bytes=0-9")
    assert res.status_code == 206, res.text
    assert res.content == COPY[:10]
    assert res.headers["content-type"] == "video/mp4"
    assert res.headers["content-range"] == f"bytes 0-9/{len(COPY)}"
    # The copy's own ETag, not the source video's.
    copy_etag = container.blob_client.get_properties(
        container.settings.blob.video_container, keys.playback_copy_key(job_id, "abc.mp4"))["etag"]
    source_etag = container.blob_client.get_properties(
        container.settings.blob.video_container, keys.video_key(job_id, "abc.mp4"))["etag"]
    assert res.headers["etag"] == f'"{copy_etag}"' and copy_etag != source_etag


def test_a_playback_read_is_404_once_the_copy_is_gone_or_no_longer_ready(client):
    test_client, container = client
    job_id = _job(test_client, container)
    _ready_copy(container, job_id)
    ticket = _ticket(test_client, job_id, rendition="playback")["ticket"]
    assert _get(test_client, job_id, ticket).status_code == 200
    # The copy's bytes are removed: the row still says ready, but there is nothing to read.
    container.blob_client.delete(container.settings.blob.video_container, keys.playback_copy_key(job_id, "abc.mp4"))
    assert _get(test_client, job_id, ticket).status_code == 404
    # The copy is back, but the row is no longer ready.
    _ready_copy(container, job_id)
    container.video_repo.upsert({**container.video_repo.get("abc.mp4"), "playbackState": "none"})
    assert _get(test_client, job_id, ticket).status_code == 404


# -- the deletes ----------------------------------------------------------------

def test_deleting_the_job_removes_the_playback_copy(client):
    test_client, container = client
    job_id = _job(test_client, container)
    _ready_copy(container, job_id)
    assert test_client.delete(f"/api/v1/jobs/{job_id}").status_code == 200
    assert not container.blob_client.exists(
        container.settings.blob.video_container, keys.playback_copy_key(job_id, "abc.mp4"))


def test_replacing_a_video_removes_the_old_playback_copy_and_resets_its_row(client):
    test_client, container = client
    job_id = _job(test_client, container)
    _ready_copy(container, job_id)
    # A new video's check completes and swaps it in: the old video's copy goes with it.
    container.video_repo.upsert({**entities.video_to_entity(
        "new.mp4", size_bytes=len(VIDEO), width=640, height=360, fps=30.0, frame_count=90,
        uploaded_at="2026-11-14T00:00:00+00:00", job_ids=[job_id], job_id=job_id),
        "status": "probing", "blobEtag": "e1"})
    runs = container.services["runs"]
    asyncio.run(runs.start_run(job_id, JobKind.MEDIA_PROBE, 0, {}, attempt_id="probe-new"))
    run = [r for r in asyncio.run(runs.list_for_job(job_id)) if r.attempt_id == "probe-new"][0]

    async def finish():
        await runs.claim(job_id, run.attempt_id, "w", 1)
        await runs.heartbeat(job_id, run.attempt_id, "w")
        await runs.complete(job_id, run.attempt_id, "w", {
            "video_id": "new.mp4", "etag": "e1", "sizeBytes": len(VIDEO), "width": 640, "height": 360,
            "fps": 30.0, "frameCount": 90,
        })

    asyncio.run(finish())
    assert container.services["job"].get_live(job_id).video_file == "new.mp4"
    assert not container.blob_client.exists(
        container.settings.blob.video_container, keys.playback_copy_key(job_id, "abc.mp4"))
    # The replaced video's row carries no playback state any more.
    old_row = container.video_repo.get("abc.mp4")
    assert old_row["playbackState"] == "none" and not old_row["playbackKey"]


def test_discarding_an_upload_removes_its_playback_copy(client):
    test_client, container = client
    job_id = _job(test_client, container)
    upload = test_client.post(f"/api/v1/jobs/{job_id}/video-uploads", json={"fileName": "clip.mp4", "sizeBytes": 10})
    assert upload.status_code == 201, upload.text
    upload_id = upload.json()["uploadId"]
    # A copy of the upload exists (however it got there); cancelling the upload removes it.
    container.blob_client.upload_bytes(
        COPY, container.settings.blob.video_container, keys.playback_copy_key(job_id, upload_id))
    assert test_client.delete(f"/api/v1/jobs/{job_id}/video-uploads/{upload_id}").status_code == 204
    assert not container.blob_client.exists(
        container.settings.blob.video_container, keys.playback_copy_key(job_id, upload_id))
