"""Frame-exact playback: bounded one-read video ranges, the ticket's ownership check, the frame table and its refresh."""

import asyncio

import pytest
from fastapi.testclient import TestClient

from cvf_core.blob import keys
from cvf_core.blob.client import BlobStorageError
from cvf_core.domain.frame_table import FrameTable
from cvf_core.queue.messages import JobKind
from occiplab_api.auth.service import USER_ID_BASE
from occiplab_api.dispatch.service import RunConflict
from occiplab_api.services.video_upload_service import REASONS
from occiplab_api.storage import entities

MIB = 1024**2
CAP = 8 * MIB
VIDEO = b"0123456789" * 100
OTHER_USER = USER_ID_BASE + 9
TABLE = FrameTable(timescale=90000, first_pts=0, count=3, runs=[(3, 3000)], keyframes=[0]).to_bytes()


@pytest.fixture()
def client(fake_container):
    from occiplab_api.main import app

    fake_container.services["video_uploads"].register_run_listener()
    with TestClient(app) as test_client:
        yield test_client, fake_container


def _job(test_client, container, video: bytes | None = VIDEO, name: str = "abc.mp4") -> str:
    job_id = test_client.post("/api/v1/jobs", json={"classes": []}).json()["jobId"]
    if video is not None:
        container.blob_client.upload_bytes(video, container.settings.blob.video_container, keys.video_key(job_id, name))
    job = container.services["job"].get_live(job_id)
    job.video_file = name
    asyncio.run(container.services["job"].persist(job))
    return job_id


def _give_away(container, job_id: str) -> None:
    job = container.services["job"].get_live(job_id)
    job.user_id = OTHER_USER
    asyncio.run(container.services["job"].persist(job))


def _row(container, job_id: str, name: str = "abc.mp4", **extra) -> None:
    row = entities.video_to_entity(
        name, size_bytes=len(VIDEO), width=640, height=360, fps=30.0, frame_count=90,
        uploaded_at="2026-11-14T00:00:00+00:00", job_ids=[job_id], job_id=job_id,
    )
    props = container.blob_client.get_properties(container.settings.blob.video_container, keys.video_key(job_id, name))
    row.update({"blobEtag": (props or {}).get("etag", ""), "scrub": '{"cols":1}'})
    row.update(extra)
    container.video_repo.upsert(row)


def _ticket(test_client, job_id: str) -> str:
    return test_client.post(f"/api/v1/jobs/{job_id}/video-ticket").json()["ticket"]


def _get(test_client, job_id, ticket, **headers):
    return test_client.get(f"/api/v1/jobs/{job_id}/video", params={"ticket": ticket},
                           headers={name.replace("_", "-"): value for name, value in headers.items()})


def _storage_calls(container, job_id):
    return [c for c in container.blob_client.calls if keys.video_key(job_id, "abc.mp4") in c]


def _big(test_client, container, size=100 * MIB) -> str:
    job_id = _job(test_client, container)
    path = container.blob_client._blob_path(container.settings.blob.video_container, keys.video_key(job_id, "abc.mp4"))
    with path.open("r+b") as handle:
        handle.truncate(size)
    return job_id


# -- the video route -----------------------------------------------------------

@pytest.mark.parametrize("header", [{"Range": "bytes=0-"}, {}, {"Range": "bytes=0-99999999999"}])
def test_a_large_file_is_answered_with_one_capped_range_from_one_storage_call(client, header):
    test_client, container = client
    job_id = _big(test_client, container)
    ticket = _ticket(test_client, job_id)
    container.blob_client.calls.clear()
    res = _get(test_client, job_id, ticket, **header)
    assert res.status_code == 206
    assert len(res.content) == CAP
    assert res.headers["content-length"] == str(CAP)
    assert res.headers["content-range"] == f"bytes 0-{CAP - 1}/{100 * MIB}"
    calls = _storage_calls(container, job_id)
    assert len(calls) == 1 and calls[0].startswith("open_range_stream"), calls


def test_validators_and_the_cache_life_of_the_ticket_are_sent(client):
    test_client, container = client
    job_id = _job(test_client, container)
    res = _get(test_client, job_id, _ticket(test_client, job_id))
    assert res.status_code == 200 and res.content == VIDEO
    etag = container.blob_client.get_properties(
        container.settings.blob.video_container, keys.video_key(job_id, "abc.mp4"))["etag"]
    assert res.headers["etag"] == f'"{etag}"'
    assert res.headers["last-modified"].endswith("GMT")
    assert res.headers["accept-ranges"] == "bytes"
    private, max_age = res.headers["cache-control"].split(", max-age=")
    assert private == "private" and 1700 < int(max_age) <= 1800


def test_if_range_keeps_the_range_only_while_the_file_is_the_same(client):
    test_client, container = client
    job_id = _job(test_client, container)
    ticket = _ticket(test_client, job_id)
    first = _get(test_client, job_id, ticket)
    for current in (first.headers["etag"], first.headers["last-modified"]):
        res = _get(test_client, job_id, ticket, Range="bytes=10-19", If_Range=current)
        assert res.status_code == 206 and res.content == VIDEO[10:20]
    for stale in ('"old"', f'W/{first.headers["etag"]}', "Mon, 01 Jan 2001 00:00:00 GMT"):
        for wanted in ("bytes=10-19", "bytes=5000-"):
            res = _get(test_client, job_id, ticket, Range=wanted, If_Range=stale)
            assert res.status_code == 200 and res.content == VIDEO, (stale, wanted)


def test_a_stale_if_range_on_a_large_file_gets_the_capped_start(client):
    test_client, container = client
    job_id = _big(test_client, container, 20 * MIB)
    res = _get(test_client, job_id, _ticket(test_client, job_id), Range=f"bytes={CAP}-", If_Range='"old"')
    assert res.status_code == 206
    assert res.headers["content-range"] == f"bytes 0-{CAP - 1}/{20 * MIB}"


@pytest.mark.parametrize("header", ["bytes=abc-", "bytes=²-", "bytes=" + "9" * 30 + "-", "bytes=5"])
def test_a_malformed_range_is_416(client, header):
    test_client, container = client
    job_id = _job(test_client, container)
    res = test_client.get(f"/api/v1/jobs/{job_id}/video", params={"ticket": _ticket(test_client, job_id)},
                          headers={"Range": header.encode("latin-1")})
    assert res.status_code == 416
    assert res.headers["content-range"] == f"bytes */{len(VIDEO)}"


def test_a_missing_blob_is_404_and_a_failing_store_503(client, monkeypatch):
    test_client, container = client
    job_id = _job(test_client, container, video=None)
    ticket = _ticket(test_client, job_id)
    assert _get(test_client, job_id, ticket).status_code == 404

    def broken(*args, **kwargs):
        raise BlobStorageError("down")

    monkeypatch.setattr(container.blob_client, "open_range_stream", broken)
    assert _get(test_client, job_id, ticket).status_code == 503


# -- the ticket ----------------------------------------------------------------

def test_a_ticket_stops_working_when_the_job_is_no_longer_its_users(client):
    test_client, container = client
    job_id = _job(test_client, container)
    ticket = _ticket(test_client, job_id)
    assert _get(test_client, job_id, ticket).status_code == 200
    _give_away(container, job_id)
    assert _get(test_client, job_id, ticket).status_code == 404


def test_a_ticket_of_one_job_does_not_open_another(client):
    test_client, container = client
    first, second = _job(test_client, container), _job(test_client, container)
    assert _get(test_client, second, _ticket(test_client, first)).status_code == 404


def test_a_ticket_is_refused_after_its_video_was_replaced_or_its_user_suspended_or_unknown(client):
    from occiplab_api.services import playback_ticket as pt

    test_client, container = client
    job_id = _job(test_client, container)
    ticket = _ticket(test_client, job_id)
    owner = pt.verify(container.settings.video_ticket_secret, ticket, job_id).user_id
    unknown = pt.issue(container.settings.video_ticket_secret, job_id, "abc.mp4", 424242)
    assert _get(test_client, job_id, unknown).status_code == 404

    job = container.services["job"].get_live(job_id)
    job.video_file = "new.mp4"
    asyncio.run(container.services["job"].persist(job))
    assert _get(test_client, job_id, ticket).status_code == 404

    job.video_file = "abc.mp4"
    asyncio.run(container.services["job"].persist(job))
    assert _get(test_client, job_id, ticket).status_code == 200
    asyncio.run(container.services["user"].set_status(owner, "suspended"))
    assert _get(test_client, job_id, ticket).status_code == 404


# -- the frame table route -----------------------------------------------------

def _store_table(container, job_id, data=TABLE):
    container.blob_client.upload_bytes(
        data, container.settings.blob.video_container, keys.frame_table_key(job_id, "abc.mp4"))


def test_the_owner_reads_the_frame_table_as_stored(client):
    test_client, container = client
    job_id = _job(test_client, container)
    _store_table(container, job_id)
    res = test_client.get(f"/api/v1/jobs/{job_id}/video/frames")
    assert res.status_code == 200
    assert res.headers["content-encoding"] == "gzip"
    assert res.headers["content-type"] == "application/json"
    assert res.headers["cache-control"] == "private, max-age=86400"
    assert res.headers["etag"].startswith('"')
    assert res.json()["count"] == 3  # the client undoes the gzip


def test_a_foreign_job_a_missing_or_a_broken_table_is_404(client):
    test_client, container = client
    job_id = _job(test_client, container)
    missing = test_client.get(f"/api/v1/jobs/{job_id}/video/frames")
    assert missing.status_code == 404 and missing.json()["code"] == "video.frame_table_missing"
    for broken in (b"not gzip", b""):
        _store_table(container, job_id, broken)
        res = test_client.get(f"/api/v1/jobs/{job_id}/video/frames")
        assert res.status_code == 404 and res.json()["code"] == "video.frame_table_missing"
    _store_table(container, job_id)
    _give_away(container, job_id)
    foreign = test_client.get(f"/api/v1/jobs/{job_id}/video/frames")
    assert foreign.status_code == 404 and foreign.json()["code"] == "job.not_found"
    assert test_client.get("/api/v1/jobs/4242/video/frames").status_code == 404


# -- the workspace and the refresh ---------------------------------------------

def _media(test_client, job_id):
    res = test_client.get(f"/api/v1/jobs/{job_id}", params={"include": "media"})
    assert res.status_code == 200, res.text
    return res.json()["media"]


def _probe_runs(container, job_id):
    runs = asyncio.run(container.services["runs"].list_for_job(job_id))
    return [r for r in runs if r.kind is JobKind.MEDIA_PROBE]


def _finish(container, job_id, result=None, error=None):
    service = container.services["runs"]
    run = _probe_runs(container, job_id)[0]

    async def go():
        await service.claim(job_id, run.attempt_id, "w", 1)
        await service.heartbeat(job_id, run.attempt_id, "w")
        if error is None:
            await service.complete(job_id, run.attempt_id, "w", result)
        else:
            await service.fail(job_id, run.attempt_id, "w", safe_message=error, retryable=False)

    asyncio.run(go())


def _result(job_id, request, **extra):
    return {
        "video_id": "abc.mp4", "etag": request["etag"], "sizeBytes": len(VIDEO), "width": 360, "height": 640,
        "fps": 29.97, "frameCount": 88, "durationSeconds": 2.9, "codec": "h264", "container": "mp4",
        "displayWidth": 360, "displayHeight": 640, "rotation": 90, "vfr": True, "bitRate": 3_000_000_000,
        "frameTableKey": keys.frame_table_key(job_id, "abc.mp4"), **extra,
    }


def _request(container, job_id):
    return asyncio.run(container.services["runs"].read_request(_probe_runs(container, job_id)[0]))


def test_reading_the_workspace_twice_queues_exactly_one_refresh(client):
    test_client, container = client
    job_id = _job(test_client, container)
    _row(container, job_id)
    assert _media(test_client, job_id) == {
        "videoUrl": f"/api/v1/jobs/{job_id}/video", "scrubUrl": f"/api/v1/jobs/{job_id}/scrub",
        "frameTableState": "pending", "playback": {"state": "skipped"},
    }
    assert _media(test_client, job_id)["frameTableState"] == "pending"
    runs = _probe_runs(container, job_id)
    assert len(runs) == 1 and runs[0].attempt_id.startswith("refresh-")
    request = _request(container, job_id)
    assert request["refresh"] is True and request["video_id"] == "abc.mp4"
    assert request["etag"] == container.video_repo.get("abc.mp4")["blobEtag"]
    assert request["size_bytes"] == len(VIDEO) and request["limits"] == {"timeout_seconds": 120}


def test_two_reads_at_once_queue_one_refresh(client):
    from occiplab_api.services.frame_table_service import FrameTableService

    test_client, container = client
    job_id = _job(test_client, container)
    _row(container, job_id)
    job = container.services["job"].get_live(job_id)

    async def both():
        service = FrameTableService(container)
        row = container.video_repo.get("abc.mp4")
        return await asyncio.gather(service.state_for(job, row), service.state_for(job, row))

    assert asyncio.run(both()) == ["pending", "pending"]
    assert len(_probe_runs(container, job_id)) == 1


def test_a_row_without_a_blob_version_is_refreshed_with_the_blobs(client):
    test_client, container = client
    job_id = _job(test_client, container)
    _row(container, job_id, blobEtag="", sizeBytes=0)
    assert _media(test_client, job_id)["frameTableState"] == "pending"
    request = _request(container, job_id)
    assert request["etag"] and request["size_bytes"] == len(VIDEO)


@pytest.mark.parametrize("setup", ["no_row", "no_blob", "no_dispatch"])
def test_a_video_that_cannot_be_refreshed_reports_failed(client, setup):
    test_client, container = client
    job_id = _job(test_client, container, video=None if setup == "no_blob" else VIDEO)
    if setup != "no_row":
        _row(container, job_id)
    if setup == "no_dispatch":
        del container.services["runs"]
    assert _media(test_client, job_id)["frameTableState"] == "failed"


def test_another_users_workspace_queues_nothing(client):
    test_client, container = client
    job_id = _job(test_client, container)
    _row(container, job_id)
    _give_away(container, job_id)
    assert test_client.get(f"/api/v1/jobs/{job_id}", params={"include": "media"}).status_code == 404
    assert _probe_runs(container, job_id) == []


def test_a_refresh_adds_the_table_and_its_facts_and_keeps_the_rest(client):
    test_client, container = client
    job_id = _job(test_client, container)
    _row(container, job_id, displayName="holiday.mp4")
    _media(test_client, job_id)
    _finish(container, job_id, _result(job_id, _request(container, job_id)))
    row = container.video_repo.get("abc.mp4")
    assert (row["width"], row["height"], row["frameCount"], row["rotation"]) == (360, 640, 88, 90)
    assert row["bitRate"] == 3_000_000_000 and row["frameTableState"] == "ready"
    assert row["scrub"] == '{"cols":1}' and row["displayName"] == "holiday.mp4" and row["status"] == "ready"
    assert _media(test_client, job_id) == {
        "videoUrl": f"/api/v1/jobs/{job_id}/video", "scrubUrl": f"/api/v1/jobs/{job_id}/scrub",
        "frameTableUrl": f"/api/v1/jobs/{job_id}/video/frames?v=abc.mp4",
        "displayWidth": 360, "displayHeight": 640, "vfr": True, "frameTableState": "ready",
        "playback": {"state": "skipped"},
    }
    assert len(_probe_runs(container, job_id)) == 1


def test_a_refresh_without_a_table_is_recorded_and_not_repeated(client):
    test_client, container = client
    job_id = _job(test_client, container)
    _row(container, job_id)
    _media(test_client, job_id)
    result = _result(job_id, _request(container, job_id))
    del result["frameTableKey"]
    _finish(container, job_id, result)
    assert container.video_repo.get("abc.mp4")["frameTableState"] == "failed"
    media = _media(test_client, job_id)
    assert media["frameTableState"] == "failed" and "frameTableUrl" not in media
    assert media["displayWidth"] == 360
    assert len(_probe_runs(container, job_id)) == 1


def test_a_table_key_of_another_video_is_not_accepted(client):
    test_client, container = client
    job_id = _job(test_client, container)
    _row(container, job_id)
    _media(test_client, job_id)
    _finish(container, job_id, _result(job_id, _request(container, job_id), frameTableKey="1/other.frames.json.gz"))
    row = container.video_repo.get("abc.mp4")
    assert row["frameTableState"] == "failed" and not row.get("frameTableKey")


@pytest.mark.parametrize("error", ["media.bad_index", "upload.size_mismatch", "upload.probe_failed",
                                   "upload.invalid_container", "upload.too_many_frames"])
def test_a_failed_refresh_never_rejects_or_removes_the_video(client, error):
    assert error in REASONS
    test_client, container = client
    job_id = _job(test_client, container)
    _row(container, job_id)
    _media(test_client, job_id)
    _finish(container, job_id, error=error)
    row = container.video_repo.get("abc.mp4")
    assert row["status"] == "ready" and not row.get("reasonCode") and row["frameTableState"] == "failed"
    assert container.blob_client.exists(container.settings.blob.video_container, keys.video_key(job_id, "abc.mp4"))
    assert container.services["job"].get_live(job_id).video_file == "abc.mp4"
    assert _media(test_client, job_id)["frameTableState"] == "failed"
    assert len(_probe_runs(container, job_id)) == 1


def test_a_refresh_of_a_replaced_video_changes_nothing_and_drops_its_table(client):
    test_client, container = client
    job_id = _job(test_client, container)
    _row(container, job_id)
    _media(test_client, job_id)
    request = _request(container, job_id)
    job = container.services["job"].get_live(job_id)
    job.video_file = "new.mp4"
    asyncio.run(container.services["job"].persist(job))
    _store_table(container, job_id)
    _finish(container, job_id, _result(job_id, request))
    assert container.services["job"].get_live(job_id).video_file == "new.mp4"
    assert not container.video_repo.get("abc.mp4").get("frameTableKey")
    assert not container.blob_client.exists(
        container.settings.blob.video_container, keys.frame_table_key(job_id, "abc.mp4"))


def test_a_refresh_in_progress_does_not_refuse_a_new_uploads_check(client):
    test_client, container = client
    job_id = _job(test_client, container)
    _row(container, job_id)
    _media(test_client, job_id)
    runs = container.services["runs"]
    asyncio.run(runs.start_run(job_id, JobKind.MEDIA_PROBE, 0, {}, attempt_id="probe-new"))
    with pytest.raises(RunConflict):  # two upload checks still conflict
        asyncio.run(runs.start_run(job_id, JobKind.MEDIA_PROBE, 0, {}, attempt_id="probe-newer"))


def test_an_upload_check_stores_the_frame_fields_and_retires_the_old_table(client):
    test_client, container = client
    job_id = _job(test_client, container)
    _row(container, job_id)
    _store_table(container, job_id)
    _row(container, job_id, "new.mp4", status="probing", blobEtag="e1")
    runs = container.services["runs"]
    asyncio.run(runs.start_run(job_id, JobKind.MEDIA_PROBE, 0, {}, attempt_id="probe-new"))
    _finish(container, job_id, {
        "video_id": "new.mp4", "etag": "e1", "sizeBytes": 5, "width": 64, "height": 48, "fps": 30, "frameCount": 3,
        "displayWidth": 64, "displayHeight": 48, "rotation": 0, "vfr": False, "maxDriftFrames": 0.0,
        "maxKeyframeGapSeconds": 0.5, "pixFmt": "yuv420p", "profile": "High", "indexAtStart": False,
        "frameTableKey": keys.frame_table_key(job_id, "new.mp4"),
    })
    row = container.video_repo.get("new.mp4")
    assert row["frameTableState"] == "ready" and row["vfr"] is False and row["indexAtStart"] is False
    assert row["maxKeyframeGapSeconds"] == 0.5 and row["pixFmt"] == "yuv420p" and row["displayHeight"] == 48
    assert not container.blob_client.exists(
        container.settings.blob.video_container, keys.frame_table_key(job_id, "abc.mp4"))


def test_removing_the_video_removes_its_frame_table(client):
    test_client, container = client
    job_id = _job(test_client, container)
    _row(container, job_id)
    _store_table(container, job_id)
    assert test_client.delete(f"/api/v1/jobs/{job_id}/video").status_code == 204
    assert not container.blob_client.exists(
        container.settings.blob.video_container, keys.frame_table_key(job_id, "abc.mp4"))
