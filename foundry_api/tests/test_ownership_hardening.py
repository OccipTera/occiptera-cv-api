"""Regression tests for plan 01 S1/S3: media + upload routes are owner-only.

Before the fix, the upload-session / complete routes never checked
ownership, and several media routes skipped the check whenever the job row
was missing. In these tests the disabled-mode dev user (``USER_ID_BASE``)
plays the attacker against a job owned by another user.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from foundry_api.blob import keys
from foundry_api.models import TrackingJob, TrackingJobStatus
from foundry_api.storage import entities

FOREIGN_JOB = "job-victim"
# A job id with blobs but NO job row: the old routes skipped the ownership
# check whenever the row was missing, so these blobs were readable by anyone.
GHOST_JOB = "job-ghost"


def _seed_job(container, job_id: str, user_id: int, video_file: str = "victim.mp4") -> None:
    job = TrackingJob(
        job_id=job_id,
        video_file=video_file,
        output_dir=f"blob://datasets/{job_id}/",
        objects=[],
        status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00",
        updated_at="2026-11-14T00:00:00+00:00",
        user_id=user_id,
    )
    container.job_repo.upsert(entities.job_to_entity(job))


@pytest.fixture()
def env(fake_container):
    from foundry_api.auth.service import USER_ID_BASE
    from foundry_api.main import app

    _seed_job(fake_container, FOREIGN_JOB, USER_ID_BASE + 7)
    fake_container.blob_client.upload_bytes(
        b"victim-video",
        fake_container.settings.blob.video_container,
        keys.video_key(FOREIGN_JOB, "victim.mp4"),
    )
    for job_id in (FOREIGN_JOB, GHOST_JOB):
        fake_container.blob_client.upload_bytes(
            b"secret",
            fake_container.settings.blob.video_container,
            keys.video_key(job_id, "victim.mp4"),
        )
        fake_container.blob_client.upload_bytes(
            b"jpeg-preview",
            fake_container.settings.blob.dataset_container,
            keys.dataset_key(job_id, "previews/000001.jpg"),
            "image/jpeg",
        )
    with TestClient(app) as client:
        yield client, fake_container


def test_upload_session_for_foreign_job_is_404_and_purges_nothing(env):
    client, container = env
    # A pending upload row on the victim's job must survive the attempt.
    container.video_repo.upsert(
        entities.video_to_entity(
            "pending.mp4",
            size_bytes=10,
            width=None,
            height=None,
            fps=None,
            frame_count=None,
            uploaded_at="2026-11-14T00:00:00+00:00",
            job_ids=[FOREIGN_JOB],
            job_id=FOREIGN_JOB,
            status="uploading",
        )
    )
    res = client.post(
        f"/api/v1/jobs/{FOREIGN_JOB}/video-uploads", json={"fileName": "evil.mp4", "sizeBytes": 10}
    )
    assert res.status_code == 404
    assert container.video_repo.get("pending.mp4") is not None


def test_upload_session_for_missing_job_is_404(env):
    client, _ = env
    res = client.post("/api/v1/jobs/no-such-job/video-uploads", json={"fileName": "clip.mp4", "sizeBytes": 10})
    assert res.status_code == 404


def test_complete_upload_on_foreign_job_is_404_and_keeps_video(env):
    client, container = env
    container.video_repo.upsert(
        entities.video_to_entity(
            "swap.mp4",
            size_bytes=4,
            width=None,
            height=None,
            fps=None,
            frame_count=None,
            uploaded_at="2026-11-14T00:00:00+00:00",
            job_ids=[FOREIGN_JOB],
            job_id=FOREIGN_JOB,
            status="uploading",
        )
    )
    # The bytes really landed, so the old code would have swapped the video.
    container.blob_client.upload_bytes(
        b"evil", container.settings.blob.video_container, keys.video_key(FOREIGN_JOB, "swap.mp4")
    )
    res = client.post(f"/api/v1/jobs/{FOREIGN_JOB}/video-uploads/swap.mp4/complete")
    assert res.status_code == 404
    row = container.job_repo.get(FOREIGN_JOB)
    assert entities.job_from_entity(row).video_file == "victim.mp4"


def test_complete_upload_unknown_session_is_404(env):
    client, _ = env
    assert client.post(f"/api/v1/jobs/{FOREIGN_JOB}/video-uploads/nope.mp4/complete").status_code == 404
    # The old single-request upload routes are gone.
    assert client.post("/frames/upload-session", json={}).status_code in (404, 405)
    assert client.post("/frames/upload/nope.mp4/complete").status_code in (404, 405)


def test_media_routes_for_foreign_or_missing_job_are_404(env):
    client, _ = env
    for job_id in (FOREIGN_JOB, GHOST_JOB):
        assert client.get(f"/tracking/jobs/{job_id}/media-url", params={"kind": "video"}).status_code == 404
        assert client.get(f"/frames/metadata/{job_id}/victim.mp4").status_code == 404
        assert client.post(f"/api/v1/jobs/{job_id}/dataset-links", json={"paths": ["previews/000001.jpg"]}).status_code == 404
        assert (
            client.post(
                f"/tracking/jobs/{job_id}/reanchor",
                json={"objectId": 1, "startFrame": 0, "bbox": {"x1": 1, "y1": 1, "x2": 9, "y2": 9}},
            ).status_code
            == 404
        )


def test_the_uploads_proxy_no_longer_exists(env):
    client, _ = env
    assert client.get(f"/uploads/{FOREIGN_JOB}/victim.mp4").status_code == 404
    assert client.get("/uploads/victim.mp4").status_code == 404


def test_delete_unknown_video_is_404(env):
    client, _ = env
    # Used to fall through to deleting the legacy top-level key (issues.txt
    # backend #4 surfaced this path).
    assert client.delete("/frames/does-not-exist.mp4").status_code == 404


def test_delete_foreign_video_is_404_and_keeps_blob(env):
    client, container = env
    container.video_repo.upsert(
        entities.video_to_entity(
            "victim.mp4",
            size_bytes=12,
            width=1,
            height=1,
            fps=1.0,
            frame_count=1,
            uploaded_at="2026-11-14T00:00:00+00:00",
            job_ids=[FOREIGN_JOB],
            job_id=FOREIGN_JOB,
            status="ready",
        )
    )
    assert client.delete("/frames/victim.mp4").status_code == 404
    assert container.blob_client.get_size(
        container.settings.blob.video_container, keys.video_key(FOREIGN_JOB, "victim.mp4")
    ) is not None


def test_datasets_list_for_missing_job_is_empty(env):
    client, _ = env
    res = client.get("/datasets", params={"jobId": "no-such-job"})
    assert res.status_code == 200
    assert res.json() == []


@pytest.mark.parametrize("mode,allowed", [("disabled", True), ("oidc", False)])
def test_legacy_access_only_in_disabled_mode(mode, allowed):
    from foundry_api.auth.ownership import ensure_legacy_access

    request = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(
                container=SimpleNamespace(settings=SimpleNamespace(auth=SimpleNamespace(mode=mode)))
            )
        )
    )
    if allowed:
        ensure_legacy_access(request)
    else:
        with pytest.raises(HTTPException) as exc:
            ensure_legacy_access(request)
        assert exc.value.status_code == 404


# ---------------------------------------------------------------------------
# S7 / S8 / S9: docs gating, error hygiene, public user projection
# ---------------------------------------------------------------------------


def test_docs_disabled_when_flag_off(monkeypatch):
    monkeypatch.setenv("API_DOCS_ENABLED", "false")
    from foundry_api.config import load_settings

    assert load_settings().docs_enabled is False


def test_production_refuses_docs(monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "oidc")
    monkeypatch.setenv("AUTH_ISSUERS", "https://login.example.com/t/v2.0")
    monkeypatch.setenv("AUTH_CLIENT_ID", "client-1")
    monkeypatch.setenv("AUTH_REQUIRE_PRODUCTION", "true")
    monkeypatch.setenv("API_DOCS_ENABLED", "true")
    # A production-safe storage setup, so only the docs setting is under test.
    for var in ("AZURE_STORAGE_CONNECTION_STRING", "AZURE_BLOB_CONNECTION_STRING", "AZURE_TABLE_AUTH_MODE",
                "AZURE_BLOB_AUTH_MODE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AZURE_TABLE_ACCOUNT_URL", "https://cvfprod.table.core.windows.net")
    monkeypatch.setenv("AZURE_BLOB_ACCOUNT_URL", "https://cvfprod.blob.core.windows.net")
    monkeypatch.setenv("CORS_ORIGINS", "https://app.example.com")
    from foundry_api.config import load_settings

    with pytest.raises(ValueError, match="API_DOCS_ENABLED"):
        load_settings()
    monkeypatch.setenv("API_DOCS_ENABLED", "false")
    assert load_settings().docs_enabled is False


def test_docs_paths_are_exact_match_only():
    from foundry_api.auth.pipeline import _is_public

    assert _is_public("/openapi.json") and _is_public("/docs")
    assert not _is_public("/docsx") and not _is_public("/openapi-secrets")


def test_unhandled_exception_returns_generic_body(env):
    client, container = env
    from foundry_api.main import app

    @app.get("/__boom")
    async def _boom():  # pragma: no cover - route body is the test
        raise RuntimeError(r"secret path C:\internal\thing and token abc123")

    try:
        with TestClient(app, raise_server_exceptions=False) as c:
            res = c.get("/__boom")
    finally:
        app.router.routes[:] = [r for r in app.router.routes if getattr(r, "path", "") != "/__boom"]
    assert res.status_code == 500
    body = res.text
    assert "secret" not in body and "abc123" not in body
    assert res.json()["traceId"]


def test_me_exposes_public_fields_only(env):
    client, _ = env
    body = client.get("/api/auth/me").json()
    assert set(body) == {"user_id", "display_name", "email", "status", "created_at"}


def test_payload_error_never_echoes_exception_text():
    from foundry_api.errors import payload_error

    assert payload_error(KeyError("x1")) == "missing field 'x1'"
    assert "int()" not in payload_error(ValueError("int() argument must be a string"))


def test_training_error_classification_is_safe():
    from foundry_api.errors import TRAINING_FAILED, classify_training_error

    assert "GPU memory" in classify_training_error("CUDA out of memory at /opt/x")
    assert classify_training_error("Traceback in /opt/secret/file.py") == TRAINING_FAILED


# ---------------------------------------------------------------------------
# D2 / D6: restart recovery keeps drafts; delete leaves the stop signal
# ---------------------------------------------------------------------------


def test_mark_interrupted_keeps_drafts_and_dataset_path(fake_container):
    from foundry_api.auth.service import USER_ID_BASE

    svc = fake_container.services["job"]
    draft = TrackingJob(
        job_id="d1", video_file="", output_dir="", objects=[], status=TrackingJobStatus.QUEUED,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00",
        user_id=USER_ID_BASE, draft=True,
    )
    running = TrackingJob(
        job_id="r1", video_file="v.mp4", output_dir="", objects=[], status=TrackingJobStatus.TRACKING,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00",
        user_id=USER_ID_BASE,
    )
    fake_container.job_repo.upsert(entities.job_to_entity(draft))
    fake_container.job_repo.upsert(entities.job_to_entity(running, dataset_path="E:/ds"))

    assert svc.mark_interrupted() == 1
    assert entities.job_from_entity(fake_container.job_repo.get("d1")).status == TrackingJobStatus.QUEUED
    row = fake_container.job_repo.get("r1")
    assert entities.job_from_entity(row).status == TrackingJobStatus.FAILED
    assert entities.dataset_path_from_entity(row) == "E:/ds"


def test_delete_active_job_keeps_stop_signal_for_the_worker(tmp_path):
    from foundry_api.services.tracking_service import TrackingService

    jobs = tmp_path
    for suffix in (".job.json", ".result.json", ".log.jsonl", ".running"):
        (jobs / f"5{suffix}").write_text("x")
    TrackingService._release_worker_files(jobs, "5", active=True)
    assert (jobs / "5.stop").exists()          # the worker's watcher must see it
    assert not (jobs / "5.job.json").exists()  # never claimed afterwards
    assert (jobs / "5.running").exists()       # worker-owned; it cleans up


def test_delete_inactive_job_removes_everything(tmp_path):
    from foundry_api.services.tracking_service import TrackingService

    for suffix in (".job.json", ".result.json", ".log.jsonl", ".running", ".stop"):
        (tmp_path / f"6{suffix}").write_text("x")
    TrackingService._release_worker_files(tmp_path, "6", active=False)
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# D7: class ids stay unique after a middle class is deleted
# ---------------------------------------------------------------------------


def test_new_class_never_overwrites_after_middle_delete(env):
    client, _ = env
    job_id = client.post("/tracking/jobs/allocate-id").json()["jobId"]
    for name in ("a", "b", "c"):
        assert client.post(f"/tracking/jobs/{job_id}/classes", json={"name": name}).status_code == 201
    assert client.delete(f"/tracking/jobs/{job_id}/classes/1").status_code == 200  # ids now 0, 2
    created = client.post(f"/tracking/jobs/{job_id}/classes", json={"name": "d"})
    assert created.status_code == 201
    assert created.json()["id"] == "3"  # was "2" -> overwrote class "c"
    names = {c["name"] for c in client.get(f"/tracking/jobs/{job_id}/classes").json()}
    assert names == {"a", "c", "d"}


def test_explicit_duplicate_class_id_is_409(env):
    client, _ = env
    job_id = client.post("/tracking/jobs/allocate-id").json()["jobId"]
    assert client.post(f"/tracking/jobs/{job_id}/classes", json={"id": "0", "name": "a"}).status_code == 201
    res = client.post(f"/tracking/jobs/{job_id}/classes", json={"id": "0", "name": "other"})
    assert res.status_code == 409
    assert [c["name"] for c in client.get(f"/tracking/jobs/{job_id}/classes").json()] == ["a"]


def test_starting_an_already_running_job_is_409(fake_container):
    """D10: a retried/double-clicked start must not launch a second worker."""
    from foundry_api.auth.service import USER_ID_BASE
    from foundry_api.main import app

    job = TrackingJob(
        job_id="job-running",
        video_file="v.mp4",
        output_dir="blob://datasets/job-running/",
        objects=[],
        status=TrackingJobStatus.TRACKING,
        created_at="2026-11-14T00:00:00+00:00",
        updated_at="2026-11-14T00:00:00+00:00",
        user_id=USER_ID_BASE,
    )
    fake_container.job_repo.upsert(entities.job_to_entity(job))
    with TestClient(app) as client:
        resp = client.post("/tracking/jobs", json={"job_id": "job-running", "objects": []})
    assert resp.status_code == 409


def test_delete_job_cascades_training_runs_and_log_archives(fake_container):
    """D14: deleting a job removes its training runs, artifacts and log archives."""
    import asyncio

    from foundry_api.auth.service import USER_ID_BASE

    _seed_job(fake_container, "job-del", USER_ID_BASE)
    from foundry_api.tests.fakes.tables import FakeLogArchiveRepository

    c = fake_container
    c.log_archive_repo = FakeLogArchiveRepository()
    training_container = c.settings.blob.training_container
    c.training_repo.upsert_run(entities.training_run_to_entity(
        "run-del", {"status": "COMPLETED", "percent": 100.0, "modelPath": None,
                    "error": None, "annotationJobId": "job-del"},
    ))
    c.blob_client.upload_bytes(b"w", training_container, keys.training_key("run-del", "models/best.pt"))
    c.log_archive_repo.upsert_segment("job-del", {"RowKey": "01", "JobId": "job-del"})
    c.blob_client.upload_bytes(
        b"log", c.settings.blob.logs_container, f"{USER_ID_BASE}/job-del/2026/11/14/logs_01.jsonl.gz"
    )

    asyncio.run(c.services["tracking"].delete_job("job-del"))

    assert c.training_repo.get_run("run-del") is None
    assert c.log_archive_repo.list_segments("job-del") == []
    assert list(c.blob_client.list_blobs(training_container, "run-del/")) == []


def test_giving_up_on_a_job_signals_the_worker_to_stop(fake_container, tmp_path):
    """D15: stall/timeout failure writes .stop and drops the unclaimed request."""
    service = fake_container.services["tracking"]
    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir()
    service._c = SimpleNamespace(settings=SimpleNamespace(tracking_jobs_dir=str(jobs_dir)))
    (jobs_dir / "J.job.json").write_text("{}")

    service._signal_worker_stop("J")

    assert (jobs_dir / "J.stop").exists()
    assert not (jobs_dir / "J.job.json").exists()


def test_sas_has_start_time_and_https_only_on_tls_stores():
    """S10 (partial): SAS tokens carry a start time; https-only when the store is https."""
    from urllib.parse import parse_qs

    from foundry_api.blob.client import BlobClient

    def make(url):
        client = BlobClient.__new__(BlobClient)
        client._service_client = SimpleNamespace(
            url=url, account_name="acct", credential=SimpleNamespace(account_key="a2V5"),
        )
        return client

    from datetime import datetime, timedelta, timezone
    from azure.storage.blob import BlobSasPermissions

    expiry = datetime.now(timezone.utc) + timedelta(minutes=10)
    for url, expected_spr in (("https://acct.blob.core.windows.net", "https"), ("http://azurite:10000/acct", None)):
        sas = make(url)._blob_sas("c", "k", BlobSasPermissions(write=True), expiry)
        q = parse_qs(sas)
        assert "st" in q
        assert (q.get("spr", [None])[0]) == expected_spr


def test_job_stats_count_reviewed_frames_from_review_table(fake_container):
    """D8: framesReviewed came from a never-hydrated job.review (always 0)."""
    import asyncio

    from foundry_api.auth.service import USER_ID_BASE

    _seed_job(fake_container, "job-rev", USER_ID_BASE)
    fake_container.review_repo.upsert(entities.review_to_entity(
        "job-rev", {"completed": True, "framesReviewed": 40, "totalFrames": 50},
    ))
    stats = asyncio.run(fake_container.services["job"].get_stats(user_id=USER_ID_BASE))
    assert stats["framesReviewed"] == 50
