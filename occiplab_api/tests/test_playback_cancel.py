"""Q22: a playback copy is cancelled when its job is deleted or its video is replaced.

A ``media.playback`` run that is queued or encoding must not keep a 4-vCPU job busy for up to 45 minutes
after its job is deleted or its video is replaced. Nobody cancels a copy by hand: cancellation happens only
on job delete (forced, like the tracking runs) and on video replace (cooperative: the worker confirms at its
next checkpoint, and a queued run never starts).
"""

import asyncio

import pytest
from fastapi.testclient import TestClient

from cvf_core.blob import keys
from cvf_core.queue.messages import JobKind
from cvf_core.settings.tunables import reset_tunables_cache
from occiplab_api.services.playback_service import PlaybackService
from occiplab_api.storage import entities

VIDEO = b"0123456789" * 100
# The facts of a video that needs a copy: the codec alone breaks the rules.
NEEDS_COPY = {"codec": "hevc", "pixFmt": "yuv420p", "container": "mp4", "displayHeight": 720,
              "bitRate": 8_000_000, "maxKeyframeGapSeconds": 1.0}


@pytest.fixture()
def client(fake_container):
    from occiplab_api.main import app

    fake_container.services["video_uploads"].register_run_listener()
    with TestClient(app) as test_client:
        yield test_client, fake_container


@pytest.fixture()
def enabled(monkeypatch):
    monkeypatch.setenv("PLAYBACK_COPY_ENABLED", "true")
    reset_tunables_cache()
    try:
        yield
    finally:
        reset_tunables_cache()


def _job(test_client, container, name: str = "abc.mp4") -> str:
    """A job whose video's facts call for a playback copy."""
    job_id = test_client.post("/api/v1/jobs", json={"classes": []}).json()["jobId"]
    _add_video(container, job_id, name)
    job = container.services["job"].get_live(job_id)
    job.video_file = name
    asyncio.run(container.services["job"].persist(job))
    return job_id


def _add_video(container, job_id: str, name: str) -> None:
    """A video row for the job, as an upload leaves it before its probe: bytes, facts and blob version."""
    container.blob_client.upload_bytes(VIDEO, container.settings.blob.video_container, keys.video_key(job_id, name))
    row = entities.video_to_entity(
        name, size_bytes=len(VIDEO), width=1280, height=720, fps=30.0, frame_count=90,
        uploaded_at="2026-11-14T00:00:00+00:00", job_ids=[job_id], job_id=job_id,
    )
    props = container.blob_client.get_properties(container.settings.blob.video_container, keys.video_key(job_id, name))
    row.update({"blobEtag": (props or {}).get("etag", ""), "scrub": "", **NEEDS_COPY})
    container.video_repo.upsert(row)


def _media(test_client, job_id) -> dict:
    res = test_client.get(f"/api/v1/jobs/{job_id}", params={"include": "media"})
    assert res.status_code == 200, res.text
    return res.json()["media"]


def _playback_runs(container, job_id):
    runs = asyncio.run(container.services["runs"].list_for_job(job_id))
    return [r for r in runs if r.kind is JobKind.MEDIA_PLAYBACK]


def _run_of(container, job_id, video_id: str):
    """The job's playback run whose request names ``video_id`` (there is at most one per video version)."""
    for run in _playback_runs(container, job_id):
        request = asyncio.run(container.services["runs"].read_request(run))
        if request.get("video_id") == video_id:
            return run
    return None


def _working(container, job_id) -> str:
    """Move the job's queued playback run to RUNNING, as a worker encoding the copy would. Returns its attempt id."""
    runs = container.services["runs"]
    run = [r for r in _playback_runs(container, job_id) if r.state.value == "QUEUED"][-1]

    async def go():
        await runs.claim(job_id, run.attempt_id, "w", 1)
        await runs.heartbeat(job_id, run.attempt_id, "w")

    asyncio.run(go())
    return run.attempt_id


def _complete_run(container, job_id: str, attempt_id: str, result: dict) -> None:
    """A worker finishes the run ``attempt_id`` with ``result``."""
    runs = container.services["runs"]

    async def go():
        await runs.claim(job_id, attempt_id, "w", 1)
        await runs.heartbeat(job_id, attempt_id, "w")
        await runs.complete(job_id, attempt_id, "w", result)

    asyncio.run(go())


def _start_probe(container, job_id: str, attempt_id: str) -> None:
    """The API queues the job's ``media.probe`` run ``attempt_id``, as an upload does."""
    runs = container.services["runs"]
    asyncio.run(runs.start_run(job_id, JobKind.MEDIA_PROBE, 0, {}, attempt_id=attempt_id))


def _ack_cancel(container, job_id: str, attempt_id: str) -> None:
    """The worker confirms the cancel at its next checkpoint: CANCELLING -> CANCELLED."""
    runs = container.services["runs"]
    asyncio.run(runs.fail(job_id, attempt_id, "w", safe_message="cancelled", retryable=False, cancelled=True))


# -- job delete -------------------------------------------------------------------

def test_deleting_a_job_cancels_its_queued_playback_copy(client, enabled):
    test_client, container = client
    job_id = _job(test_client, container)
    assert _media(test_client, job_id)["playback"]["state"] == "pending"
    (run,) = _playback_runs(container, job_id)
    assert run.state.value == "QUEUED"
    assert test_client.delete(f"/api/v1/jobs/{job_id}").status_code == 200
    (run,) = _playback_runs(container, job_id)
    assert run.state.value == "CANCELLED"


def test_deleting_a_job_forces_a_running_playback_copy_to_cancelled(client, enabled):
    test_client, container = client
    job_id = _job(test_client, container)
    _media(test_client, job_id)
    attempt_id = _working(container, job_id)
    assert _playback_runs(container, job_id)[0].state.value == "RUNNING"
    assert test_client.delete(f"/api/v1/jobs/{job_id}").status_code == 200
    (run,) = _playback_runs(container, job_id)
    assert run.attempt_id == attempt_id
    assert run.state.value == "CANCELLED"  # forced now, not left CANCELLING for a worker that may be gone


def test_deleting_one_job_leaves_another_jobs_playback_copy_queued(client, enabled):
    test_client, container = client
    job_a = _job(test_client, container, name="a.mp4")
    job_b = _job(test_client, container, name="b.mp4")
    assert _media(test_client, job_a)["playback"]["state"] == "pending"
    assert _media(test_client, job_b)["playback"]["state"] == "pending"
    assert test_client.delete(f"/api/v1/jobs/{job_a}").status_code == 200
    assert _playback_runs(container, job_a)[0].state.value == "CANCELLED"
    assert _playback_runs(container, job_b)[0].state.value == "QUEUED"


def test_deleting_a_job_leaves_a_terminal_playback_copy_untouched(client, enabled):
    test_client, container = client
    job_id = _job(test_client, container)
    _media(test_client, job_id)
    (run,) = _playback_runs(container, job_id)
    result = {"video_id": "abc.mp4", "state": "ready",
              "playbackKey": keys.playback_copy_key(job_id, "abc.mp4"), "playbackEtag": "copy-etag",
              "sizeBytes": 100}
    _complete_run(container, job_id, run.attempt_id, result)  # the worker finishes the copy
    assert _playback_runs(container, job_id)[0].state.value == "COMPLETED"
    assert test_client.delete(f"/api/v1/jobs/{job_id}").status_code == 200
    (run,) = _playback_runs(container, job_id)
    assert run.state.value == "COMPLETED"


# -- video replace -------------------------------------------------------------------

def test_replacing_a_video_cancels_the_old_copy_and_the_new_one_is_queued_after_it_is_terminal(client, enabled):
    test_client, container = client
    job_id = _job(test_client, container, name="abc.mp4")
    assert _media(test_client, job_id)["playback"]["state"] == "pending"
    (old,) = _playback_runs(container, job_id)
    assert old.state.value == "QUEUED"
    _working(container, job_id)
    assert _playback_runs(container, job_id)[0].state.value == "RUNNING"

    # The new video is uploaded and checked: the probe's completion replaces the job's video.
    _add_video(container, job_id, "def.mp4")
    _start_probe(container, job_id, "probe-def")
    _complete_run(container, job_id, "probe-def", {"video_id": "def.mp4", **NEEDS_COPY})

    # The old video's copy is CANCELLING (cooperative), and the new video's decision met the conflict
    # while the old run was still CANCELLING: nothing is queued for it yet (a later read queues it).
    assert _playback_runs(container, job_id)[0].state.value == "CANCELLING"
    assert not container.video_repo.get("def.mp4").get("playbackState")
    assert not [r for r in _playback_runs(container, job_id) if r.state.value == "QUEUED"]

    # The worker confirms the cancel at its next checkpoint.
    _ack_cancel(container, job_id, old.attempt_id)
    assert _playback_runs(container, job_id)[0].state.value == "CANCELLED"
    # The cancelled copy records nothing: not on the replaced video's row, and not on the new video's row.
    assert container.video_repo.get("abc.mp4").get("playbackState") != "failed"
    assert not container.video_repo.get("def.mp4").get("playbackState")

    # A later workspace read queues the new video's copy now that the old run is terminal.
    assert _media(test_client, job_id)["playback"]["state"] == "pending"
    (new,) = [r for r in _playback_runs(container, job_id) if r.state.value == "QUEUED"]
    request = asyncio.run(container.services["runs"].read_request(new))
    assert request["video_id"] == "def.mp4"


def test_cancel_active_keeps_the_copy_of_the_video_the_job_keeps(client, enabled):
    """``cancel_active(keep_video_id=...)`` skips the run whose request names the video the job keeps."""
    test_client, container = client
    job_id = _job(test_client, container, name="abc.mp4")
    _media(test_client, job_id)
    old_attempt = _working(container, job_id)
    _add_video(container, job_id, "def.mp4")
    _start_probe(container, job_id, "probe-def")
    _complete_run(container, job_id, "probe-def", {"video_id": "def.mp4", **NEEDS_COPY})
    _ack_cancel(container, job_id, old_attempt)
    assert _media(test_client, job_id)["playback"]["state"] == "pending"
    new = _run_of(container, job_id, "def.mp4")
    assert new is not None and new.state.value == "QUEUED"

    # The copy of the video the job keeps is left alone; every other open copy of the job is cancelled.
    asyncio.run(PlaybackService(container).cancel_active(job_id, keep_video_id="def.mp4", force=True))
    assert _run_of(container, job_id, "def.mp4").state.value == "QUEUED"
    asyncio.run(PlaybackService(container).cancel_active(job_id, force=True))
    assert _run_of(container, job_id, "def.mp4").state.value == "CANCELLED"