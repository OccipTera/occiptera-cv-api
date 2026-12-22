"""The playback copy decision: the rules, the one run per video version, the workspace field and the results."""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from cvf_core.blob import keys
from cvf_core.domain.media_contracts import PlaybackRequest
from cvf_core.domain.state_machine import TERMINAL
from cvf_core.queue.messages import JobKind
from cvf_core.settings.tunables import reset_tunables_cache
from occiplab_api.services.playback_service import RUN_FAILED_REASON, playback_attempt_id
from occiplab_api.storage import entities

VIDEO = b"0123456789" * 100
# The facts of a video that needs no copy: the rules are met by none of them.
GOOD = {"codec": "h264", "pixFmt": "yuv420p", "container": "mp4", "displayHeight": 720,
        "bitRate": 8_000_000, "maxKeyframeGapSeconds": 1.0}


@pytest.fixture()
def client(fake_container):
    from occiplab_api.main import app

    fake_container.services["video_uploads"].register_run_listener()
    with TestClient(app) as test_client:
        yield test_client, fake_container


def _enable(monkeypatch) -> None:
    monkeypatch.setenv("PLAYBACK_COPY_ENABLED", "true")
    reset_tunables_cache()
    try:
        yield
    finally:
        reset_tunables_cache()


@pytest.fixture()
def enabled(monkeypatch):
    yield from _enable(monkeypatch)


def _job(test_client, container, facts: dict | None = GOOD, name: str = "abc.mp4") -> str:
    job_id = test_client.post("/api/v1/jobs", json={"classes": []}).json()["jobId"]
    container.blob_client.upload_bytes(VIDEO, container.settings.blob.video_container, keys.video_key(job_id, name))
    row = entities.video_to_entity(
        name, size_bytes=len(VIDEO), width=1280, height=720, fps=30.0, frame_count=90,
        uploaded_at="2026-11-14T00:00:00+00:00", job_ids=[job_id], job_id=job_id,
    )
    props = container.blob_client.get_properties(container.settings.blob.video_container, keys.video_key(job_id, name))
    row.update({"blobEtag": (props or {}).get("etag", ""), "scrub": ""})
    if facts:
        row.update(facts)
    container.video_repo.upsert(row)
    job = container.services["job"].get_live(job_id)
    job.video_file = name
    asyncio.run(container.services["job"].persist(job))
    return job_id


def _media(test_client, job_id) -> dict:
    res = test_client.get(f"/api/v1/jobs/{job_id}", params={"include": "media"})
    assert res.status_code == 200, res.text
    return res.json()["media"]


def _playback_runs(container, job_id):
    runs = asyncio.run(container.services["runs"].list_for_job(job_id))
    return [r for r in runs if r.kind is JobKind.MEDIA_PLAYBACK]


def _open_run(runs):
    """The run still waiting for a worker; runs are listed by attempt id, which is a hash, so position says nothing."""
    waiting = [r for r in runs if r.state not in TERMINAL]
    return (waiting or runs)[-1]


def _request(container, job_id):
    return asyncio.run(container.services["runs"].read_request(_open_run(_playback_runs(container, job_id))))


def _finish(container, job_id, result=None, error=None, kind=JobKind.MEDIA_PLAYBACK):
    service = container.services["runs"]
    run = _open_run([r for r in asyncio.run(service.list_for_job(job_id)) if r.kind is kind])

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
        "video_id": "abc.mp4", "state": "ready",
        "playbackKey": keys.playback_copy_key(job_id, "abc.mp4"), "playbackEtag": "copy-etag",
        "sizeBytes": 100, **extra,
    }


# -- the rules -------------------------------------------------------------------

@pytest.mark.parametrize("fact,value", [
    ("codec", "hevc"),
    ("pixFmt", "yuv420p10le"),
    ("container", "matroska"),
    ("displayHeight", 2160),
    ("bitRate", 50_000_000),
    ("maxKeyframeGapSeconds", 10.0),
])
def test_each_rule_queues_exactly_one_copy(client, enabled, fact, value):
    test_client, container = client
    job_id = _job(test_client, container, {**GOOD, fact: value})
    assert _media(test_client, job_id)["playback"]["state"] == "pending"
    assert _media(test_client, job_id)["playback"]["state"] == "pending"
    runs = _playback_runs(container, job_id)
    assert len(runs) == 1
    assert runs[0].attempt_id == playback_attempt_id("abc.mp4", container.video_repo.get("abc.mp4")["blobEtag"])
    assert container.video_repo.get("abc.mp4")["playbackState"] == "pending"


def test_a_video_that_meets_no_rule_is_skipped_and_nothing_is_queued(client, enabled):
    test_client, container = client
    job_id = _job(test_client, container)
    media = _media(test_client, job_id)
    assert media["playback"] == {"state": "skipped"}
    assert _media(test_client, job_id)["playback"]["state"] == "skipped"
    assert _playback_runs(container, job_id) == []
    assert container.video_repo.get("abc.mp4")["playbackState"] == "skipped"


def test_a_missing_fact_does_not_trigger_a_copy(client, enabled):
    test_client, container = client
    job_id = _job(test_client, container, {"codec": "h264"})  # only one fact, and it is fine
    assert _media(test_client, job_id)["playback"]["state"] == "skipped"
    assert _playback_runs(container, job_id) == []


def test_a_video_whose_facts_are_not_measured_yet_stays_undecided(client, enabled):
    test_client, container = client
    job_id = _job(test_client, container, facts=None)
    assert _media(test_client, job_id)["playback"]["state"] == "none"
    assert _playback_runs(container, job_id) == []
    assert "playbackState" not in container.video_repo.get("abc.mp4")


def test_the_disabled_tunable_queues_nothing_and_the_workspace_says_skipped(client, monkeypatch):
    test_client, container = client
    job_id = _job(test_client, container, {**GOOD, "codec": "hevc"})  # a video that would qualify
    assert _media(test_client, job_id)["playback"] == {"state": "skipped"}
    assert _playback_runs(container, job_id) == []
    assert not container.video_repo.get("abc.mp4").get("playbackState")  # not recorded: turning copies on later decides it


def test_a_video_opened_while_copies_were_off_is_copied_once_they_are_on(client, monkeypatch):
    test_client, container = client
    job_id = _job(test_client, container, {**GOOD, "codec": "hevc"})
    assert _media(test_client, job_id)["playback"] == {"state": "skipped"}
    monkeypatch.setenv("PLAYBACK_COPY_ENABLED", "true")
    reset_tunables_cache()
    try:
        assert _media(test_client, job_id)["playback"]["state"] == "pending"
        assert len(_playback_runs(container, job_id)) == 1
    finally:
        reset_tunables_cache()


# -- the queued run ----------------------------------------------------------------

def test_two_workspace_reads_queue_exactly_one_run(client, enabled):
    test_client, container = client
    job_id = _job(test_client, container, {**GOOD, "codec": "hevc"})
    assert _media(test_client, job_id)["playback"]["state"] == "pending"
    assert _media(test_client, job_id)["playback"]["state"] == "pending"
    assert len(_playback_runs(container, job_id)) == 1


def test_the_request_document_names_the_video_its_bytes_and_the_copy_limits(client, enabled, monkeypatch):
    test_client, container = client
    monkeypatch.setenv("PLAYBACK_COPY_MAX_HEIGHT", "1440")
    monkeypatch.setenv("PLAYBACK_COPY_MAXRATE", "6_000_000".replace("_", ""))
    monkeypatch.setenv("PLAYBACK_COPY_CRF", "20")
    reset_tunables_cache()
    try:
        job_id = _job(test_client, container, {**GOOD, "displayHeight": 2160})
        _media(test_client, job_id)
        request = _request(container, job_id)
    finally:
        reset_tunables_cache()
    assert request == PlaybackRequest(
        job_id=job_id, video_id="abc.mp4", video_container=container.settings.blob.video_container,
        video_key=keys.video_key(job_id, "abc.mp4"), etag=container.video_repo.get("abc.mp4")["blobEtag"],
        target_height=1440, maxrate=6_000_000, crf=20,
    ).model_dump(by_alias=True)


def test_a_row_without_a_blob_version_is_copied_with_the_blobs(client, enabled):
    test_client, container = client
    job_id = _job(test_client, container, {**GOOD, "codec": "hevc"})
    container.video_repo.upsert({**container.video_repo.get("abc.mp4"), "blobEtag": ""})
    assert _media(test_client, job_id)["playback"]["state"] == "pending"
    request = _request(container, job_id)
    assert request["etag"] and request["video_id"] == "abc.mp4"


# -- the results -------------------------------------------------------------------

def test_a_ready_result_stores_the_copy_and_the_workspace_shows_it(client, enabled):
    test_client, container = client
    job_id = _job(test_client, container, {**GOOD, "codec": "hevc"})
    _media(test_client, job_id)
    _finish(container, job_id, _result(job_id, _request(container, job_id)))
    row = container.video_repo.get("abc.mp4")
    assert row["playbackState"] == "ready" and row["playbackKey"] == keys.playback_copy_key(job_id, "abc.mp4")
    assert row["playbackEtag"] == "copy-etag"
    media = _media(test_client, job_id)
    assert media["playback"] == {"state": "ready", "height": 720}  # min(max_height, displayHeight)
    assert len(_playback_runs(container, job_id)) == 1


def test_a_failed_result_stores_the_state_and_its_reason(client, enabled):
    test_client, container = client
    job_id = _job(test_client, container, {**GOOD, "codec": "hevc"})
    _media(test_client, job_id)
    _finish(container, job_id, {"video_id": "abc.mp4", "state": "failed", "reason": "frames_differ"})
    row = container.video_repo.get("abc.mp4")
    assert row["playbackState"] == "failed" and row["playbackReason"] == "frames_differ"
    assert _media(test_client, job_id)["playback"] == {"state": "failed", "reason": "frames_differ"}


def test_a_skipped_result_stores_the_state_and_its_reason(client, enabled):
    test_client, container = client
    job_id = _job(test_client, container, {**GOOD, "codec": "hevc"})
    _media(test_client, job_id)
    _finish(container, job_id, {"video_id": "abc.mp4", "state": "skipped", "reason": "too_small"})
    row = container.video_repo.get("abc.mp4")
    assert row["playbackState"] == "skipped" and row["playbackReason"] == "too_small"
    assert _media(test_client, job_id)["playback"] == {"state": "skipped", "reason": "too_small"}


@pytest.mark.parametrize("error", ["encode_failed", "upload.probe_failed", "worker_gone"])
def test_a_failed_or_cancelled_run_stores_failed_with_the_stable_reason(client, enabled, error):
    test_client, container = client
    job_id = _job(test_client, container, {**GOOD, "codec": "hevc"})
    _media(test_client, job_id)
    _finish(container, job_id, error=error)
    row = container.video_repo.get("abc.mp4")
    assert row["playbackState"] == "failed" and row["playbackReason"] == RUN_FAILED_REASON
    assert _media(test_client, job_id)["playback"] == {"state": "failed", "reason": RUN_FAILED_REASON}


def test_an_invalid_result_stores_failed(client, enabled):
    test_client, container = client
    job_id = _job(test_client, container, {**GOOD, "codec": "hevc"})
    _media(test_client, job_id)
    _finish(container, job_id, {"video_id": "abc.mp4", "state": "not_a_state"})
    row = container.video_repo.get("abc.mp4")
    assert row["playbackState"] == "failed" and row["playbackReason"] == RUN_FAILED_REASON


def test_a_copy_of_another_video_is_not_accepted(client, enabled):
    test_client, container = client
    job_id = _job(test_client, container, {**GOOD, "codec": "hevc"})
    _media(test_client, job_id)
    _finish(container, job_id, _result(job_id, _request(container, job_id), playbackKey="1/other.mp4.playback.mp4"))
    row = container.video_repo.get("abc.mp4")
    assert row["playbackState"] == "failed" and not row.get("playbackKey")


def test_a_changed_video_drops_the_copy_and_stores_nothing(client, enabled):
    test_client, container = client
    job_id = _job(test_client, container, {**GOOD, "codec": "hevc"})
    _media(test_client, job_id)
    request = _request(container, job_id)
    container.blob_client.upload_bytes(b"new bytes", container.settings.blob.video_container,
                                      keys.playback_copy_key(job_id, "abc.mp4"))
    container.video_repo.upsert({**container.video_repo.get("abc.mp4"), "blobEtag": "changed"})
    _finish(container, job_id, _result(job_id, request))
    row = container.video_repo.get("abc.mp4")
    assert "playbackState" not in row or row.get("playbackState") != "ready"
    assert not container.blob_client.exists(container.settings.blob.video_container,
                                            keys.playback_copy_key(job_id, "abc.mp4"))


def test_a_replaced_video_drops_the_copy_and_stores_nothing(client, enabled):
    test_client, container = client
    job_id = _job(test_client, container, {**GOOD, "codec": "hevc"})
    _media(test_client, job_id)
    request = _request(container, job_id)
    container.blob_client.upload_bytes(b"copy", container.settings.blob.video_container,
                                      keys.playback_copy_key(job_id, "abc.mp4"))
    job = container.services["job"].get_live(job_id)
    job.video_file = "new.mp4"
    asyncio.run(container.services["job"].persist(job))
    _finish(container, job_id, _result(job_id, request))
    assert not container.blob_client.exists(container.settings.blob.video_container,
                                            keys.playback_copy_key(job_id, "abc.mp4"))
    assert container.video_repo.get("abc.mp4").get("playbackState") != "ready"


# -- the scrub layout ----------------------------------------------------------------

def test_the_copies_layout_replaces_a_missing_sprite_but_never_a_bigger_one(client, enabled):
    test_client, container = client
    job_id = _job(test_client, container, {**GOOD, "codec": "hevc"})
    _media(test_client, job_id)
    request = _request(container, job_id)
    layout = {"cols": 10, "rows": 10, "count": 100, "tileWidth": 160, "tileHeight": 90, "intervalSeconds": 2.5}
    _finish(container, job_id, _result(job_id, request, scrub=layout))
    assert json.loads(container.video_repo.get("abc.mp4")["scrub"]) == layout

    # A smaller layout from a later copy never replaces the bigger one: a new video version (new etag)
    # queues a new run, and its smaller sprite is refused.
    smaller = {**layout, "count": 50}
    container.video_repo.upsert({**container.video_repo.get("abc.mp4"), "blobEtag": "changed", "playbackState": "none"})
    assert _media(test_client, job_id)["playback"]["state"] == "pending"
    request = _request(container, job_id)
    _finish(container, job_id, _result(job_id, request, scrub=smaller))
    assert json.loads(container.video_repo.get("abc.mp4")["scrub"]) == layout


# -- the probe and the refresh decide ---------------------------------------------------

def test_an_upload_check_decides_the_copy(client, enabled):
    test_client, container = client
    job_id = _job(test_client, container, facts=None)
    runs = container.services["runs"]
    asyncio.run(runs.start_run(job_id, JobKind.MEDIA_PROBE, 0, {}, attempt_id="probe-abc"))
    _finish(container, job_id, {"video_id": "abc.mp4", **GOOD, "codec": "hevc"}, kind=JobKind.MEDIA_PROBE)
    assert len(_playback_runs(container, job_id)) == 1
    assert container.video_repo.get("abc.mp4")["playbackState"] == "pending"


def test_an_oldern_video_gets_its_copy_after_its_refresh(client, enabled):
    test_client, container = client
    job_id = _job(test_client, container, facts=None)
    # The first workspace read queues the refresh that measures the older video's facts.
    assert _media(test_client, job_id)["frameTableState"] == "pending"
    probe = [r for r in asyncio.run(container.services["runs"].list_for_job(job_id))
             if r.kind is JobKind.MEDIA_PROBE][0]
    assert probe.attempt_id.startswith("refresh-")
    request = asyncio.run(container.services["runs"].read_request(probe))
    _finish(container, job_id, {"video_id": "abc.mp4", **GOOD, "codec": "hevc", "etag": request["etag"]}, kind=JobKind.MEDIA_PROBE)
    # The refresh stored the facts and decided the copy.
    assert len(_playback_runs(container, job_id)) == 1
    assert container.video_repo.get("abc.mp4")["playbackState"] == "pending"
    assert _media(test_client, job_id)["playback"]["state"] == "pending"


def test_a_refresh_that_fails_leaves_the_copy_undecided(client, enabled):
    test_client, container = client
    job_id = _job(test_client, container, facts=None)
    _media(test_client, job_id)  # queues the refresh
    probe = [r for r in asyncio.run(container.services["runs"].list_for_job(job_id))
             if r.kind is JobKind.MEDIA_PROBE][0]
    runs = container.services["runs"]
    asyncio.run(runs.claim(job_id, probe.attempt_id, "w", 1))
    asyncio.run(runs.fail(job_id, probe.attempt_id, "w", safe_message="media.bad_index", retryable=False))
    assert _playback_runs(container, job_id) == []
    assert _media(test_client, job_id)["playback"]["state"] == "none"