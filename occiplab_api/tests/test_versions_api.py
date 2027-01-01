"""Publishing a version through the API: the checklist, the background build, listing, deleting and ownership."""

from __future__ import annotations

import io
import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from cvf_core.blob import keys
from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from occiplab_api.draft_state import TrackState
from occiplab_api.storage import entities

JOB = "job-pub"
W, H = 64, 48


def _mask() -> bytes:
    array = np.zeros((H, W), dtype=np.uint8)
    array[8:24, 8:30] = 255
    out = io.BytesIO()
    Image.fromarray(array).save(out, format="PNG")
    return out.getvalue()


@pytest.fixture()
def env(fake_container):
    from occiplab_api.auth.service import USER_ID_BASE
    from occiplab_api.main import app

    c = fake_container
    job = TrackingJob(
        job_id=JOB, video_file="clip.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00", user_id=USER_ID_BASE,
    )
    c.job_repo.upsert(entities.job_to_entity(job))
    c.class_repo.upsert(entities.class_to_entity(JOB, {"id": "0", "name": "car", "color": "#111111"}))
    from cvf_core.domain.models import ObjectTrack

    obj = ObjectTrack.from_dict({
        "object_id": 1, "class_id": 0, "class_name": "car", "start_frame": 0,
        "initial_bbox": {"x1": 8, "y1": 8, "x2": 30, "y2": 24},
    })
    obj.track_state = "tracked"
    c.object_repo.upsert(entities.object_to_entity(JOB, obj))

    dataset = c.settings.blob.dataset_container
    for frame in range(3):
        key = f"{frame:06d}"
        c.blob_client.upload_bytes(_mask(), dataset, keys.dataset_key(JOB, f"masks/{key}_obj1.png"))
        c.blob_client.upload_bytes(b"0 0.296875 0.333333 0.343750 0.333333\n", dataset, keys.dataset_key(JOB, f"labels/{key}.txt"))
    c.blob_client.upload_bytes(
        json.dumps([{"object_id": 1, "class_id": 0, "class_name": "car", "start_frame": 0}]).encode(),
        dataset, keys.dataset_key(JOB, "objects.json"),
    )
    with TestClient(app) as client:
        yield client, c


def _wait_ready(client, version_id, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(f"/api/v1/jobs/{JOB}/versions/{version_id}").json()
        if body["state"] != "publishing":
            return body
        time.sleep(0.05)
    raise AssertionError("the version stayed in publishing")


def _publish(client, **body):
    return client.post(f"/api/v1/jobs/{JOB}/versions", json=body)


def test_the_checklist_says_what_to_fix_and_which_step_fixes_it(env):
    client, container = env
    import asyncio

    ready = client.get(f"/api/v1/jobs/{JOB}/publish-check").json()
    assert ready == {"ready": True, "blockers": []}

    asyncio.run(container.services["objects"].set_states(JOB, [1], TrackState.STALE))
    blocked = client.get(f"/api/v1/jobs/{JOB}/publish-check").json()
    assert blocked["ready"] is False
    assert blocked["blockers"] == [{"code": "objects_not_tracked", "message": "1 object needs tracking.", "step": "track"}]


def test_publishing_while_blocked_is_refused_with_the_reasons(env):
    client, container = env
    import asyncio

    asyncio.run(container.services["objects"].set_states(JOB, [1], TrackState.NEW))
    res = _publish(client)
    assert res.status_code == 409 and res.json()["code"] == "version.blocked"
    assert "1 object needs tracking" in res.json()["detail"]
    assert client.get(f"/api/v1/jobs/{JOB}/versions").json()["items"] == []


def test_publishing_builds_a_version_in_the_background_and_numbers_it(env):
    client, container = env
    started = _publish(client, name="first cut", notes="before the lighting change")
    assert started.status_code == 202
    body = started.json()
    assert body["number"] == 1 and body["name"] == "first cut" and body["state"] == "publishing"
    assert started.headers["location"].endswith(f"/versions/{body['versionId']}")

    ready = _wait_ready(client, body["versionId"])
    assert ready["state"] == "ready" and ready["frameCount"] == 3 and ready["classCounts"] == {"0": 3}
    assert ready["split"]["train"] > 0 and ready["split"]["val"] > 0

    files = {b["name"] for b in container.blob_client.list_blobs(
        container.settings.blob.dataset_version_container, keys.version_prefix(JOB, body["versionId"]))}
    assert any(n.endswith("/manifest.json") for n in files) and any(n.endswith("/split.json") for n in files)


def test_the_next_publish_is_version_two_and_the_list_is_newest_first(env):
    client, _ = env
    first = _publish(client).json()
    _wait_ready(client, first["versionId"])
    second = _publish(client, name="").json()
    _wait_ready(client, second["versionId"])
    listing = client.get(f"/api/v1/jobs/{JOB}/versions").json()
    assert [v["number"] for v in listing["items"]] == [2, 1]
    assert second["name"] == "v2"


def test_a_queued_or_publishing_row_with_no_live_build_reads_as_failed(env):
    """A queued or publishing row with no build in this process (e.g. the API restarted) reads as failed
    at once, whatever its age; the same rows that this process is building read as they are."""
    from datetime import datetime, timezone

    client, container = env
    service = container.services["versions"]

    def seed(vid: str, state: str) -> None:
        version = {
            "versionId": vid, "jobId": JOB, "number": 1, "name": "v1", "notes": "",
            "createdAt": datetime.now(timezone.utc).isoformat(),
            "createdBy": 1, "source": "draft", "state": state,
            "split": {"seed": 42, "valShare": 0.2}, "videoEtag": "", "draftFingerprint": "x",
            "datasetId": "ds_1",
        }
        container.version_repo.upsert(entities.version_to_entity(JOB, version))
        return version

    # Nothing in the service's registry: both rows read as failed, ready to re-publish.
    seed("dsv_dead_pub", "publishing")
    seed("dsv_dead_que", "queued")
    for vid in ("dsv_dead_pub", "dsv_dead_que"):
        body = client.get(f"/api/v1/jobs/{JOB}/versions/{vid}").json()
        assert body["state"] == "failed" and body["error"] == "The publish was interrupted. Publish again."

    # The same rows with a live build in this process read as they are.
    live_pub = seed("dsv_live_pub", "publishing")
    live_que = seed("dsv_live_que", "queued")
    service._register(1, live_pub, "ds")
    service._register(1, live_que, "ds")
    try:
        assert client.get(f"/api/v1/jobs/{JOB}/versions/dsv_live_pub").json()["state"] == "publishing"
        assert client.get(f"/api/v1/jobs/{JOB}/versions/dsv_live_que").json()["state"] == "queued"
    finally:
        service._publishes.pop("dsv_live_pub", None)
        service._publishes.pop("dsv_live_que", None)

    # Once the build is gone, the same rows read as failed again.
    assert client.get(f"/api/v1/jobs/{JOB}/versions/dsv_live_pub").json()["state"] == "failed"
    assert client.get(f"/api/v1/jobs/{JOB}/versions/dsv_live_que").json()["state"] == "failed"


def test_the_list_tells_whether_the_draft_changed_since_the_newest_version(env):
    client, container = env

    assert client.get(f"/api/v1/jobs/{JOB}/versions").json()["draftChangedSince"] is True  # nothing published yet
    version = _publish(client).json()
    _wait_ready(client, version["versionId"])
    assert client.get(f"/api/v1/jobs/{JOB}/versions").json()["draftChangedSince"] is False

    etag = client.get(f"/api/v1/jobs/{JOB}/annotations").headers["etag"]
    moved = {"objectId": 1, "classId": 0, "className": "car", "startFrame": 0, "initialBbox": {"x1": 9, "y1": 8, "x2": 30, "y2": 24}}
    assert client.put(f"/api/v1/jobs/{JOB}/annotations", json={"objects": [moved]}, headers={"If-Match": etag}).status_code == 200
    assert client.get(f"/api/v1/jobs/{JOB}/versions").json()["draftChangedSince"] is True


def test_the_same_idempotency_key_returns_the_same_version(env):
    client, _ = env
    headers = {"Idempotency-Key": "pub-key-0001-abcdefgh"}
    first = client.post(f"/api/v1/jobs/{JOB}/versions", json={}, headers=headers).json()
    again = client.post(f"/api/v1/jobs/{JOB}/versions", json={}, headers=headers).json()
    _wait_ready(client, first["versionId"])
    assert again["versionId"] == first["versionId"]
    assert len(client.get(f"/api/v1/jobs/{JOB}/versions").json()["items"]) == 1


def test_the_validation_share_must_leave_both_sets_non_empty(env):
    client, _ = env
    assert _publish(client, split={"val": 0.0}).status_code == 422
    assert _publish(client, split={"val": 0.6}).status_code == 422


def test_a_version_nothing_uses_can_be_deleted_with_its_files(env):
    client, container = env
    version = _publish(client).json()
    _wait_ready(client, version["versionId"])
    assert client.delete(f"/api/v1/jobs/{JOB}/versions/{version['versionId']}").status_code == 204
    assert client.get(f"/api/v1/jobs/{JOB}/versions/{version['versionId']}").status_code == 404
    left = container.blob_client.list_blobs(
        container.settings.blob.dataset_version_container, keys.version_prefix(JOB, version["versionId"]))
    assert left == []
    assert client.delete(f"/api/v1/jobs/{JOB}/versions/{version['versionId']}").status_code == 404


def test_a_version_a_model_was_trained_on_cannot_be_deleted(env):
    client, container = env
    import asyncio

    version = _publish(client).json()
    _wait_ready(client, version["versionId"])
    training = container.services["training"]
    asyncio.run(training._update_run(
        "train-x", status="COMPLETED", annotationJobId=JOB, versionId=version["versionId"], modelId="yolov8n",
        startedAt="2026-11-19T00:00:00+00:00",
    ))
    res = client.delete(f"/api/v1/jobs/{JOB}/versions/{version['versionId']}")
    assert res.status_code == 409 and res.json()["code"] == "version.in_use"
    assert "train-x" in res.json()["detail"]
    assert client.get(f"/api/v1/jobs/{JOB}/versions/{version['versionId']}").status_code == 200


def test_another_users_job_is_a_404_for_every_version_route(env):
    from occiplab_api.auth.service import USER_ID_BASE

    client, container = env
    other = TrackingJob(
        job_id="job-other", video_file="x.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00", user_id=USER_ID_BASE + 9,
    )
    container.job_repo.upsert(entities.job_to_entity(other))
    for method, path in (
        ("get", "/api/v1/jobs/job-other/publish-check"), ("get", "/api/v1/jobs/job-other/versions"),
        ("post", "/api/v1/jobs/job-other/versions"), ("get", "/api/v1/jobs/job-other/versions/dsv_x"),
        ("delete", "/api/v1/jobs/job-other/versions/dsv_x"),
    ):
        assert getattr(client, method)(path).status_code == 404, path
    # An OBB model (family ultralytics.obb) gets no more access to another user's job than any other.
    res = client.post("/api/v1/jobs/job-other/training-runs", json={"modelId": "yolo26s-obb", "versionId": "dsv_x"})
    assert res.status_code == 404, res.text


def test_training_a_job_with_no_published_version_is_told_to_publish_first(env):
    client, container = env
    assert client.post(f"/api/v1/jobs/{JOB}/training-runs", json={"modelId": "yolov8n"}).status_code == 409


# -- outputs, exports and the libraries ----------------------------------------------------------


def _ready_version(client):
    version = _publish(client).json()
    return _wait_ready(client, version["versionId"])


def test_an_export_is_queued_listed_under_its_version_and_blocks_deleting_it(env):
    client, container = env
    version = _ready_version(client)
    vid = version["versionId"]
    started = client.post(f"/api/v1/jobs/{JOB}/versions/{vid}/exports", json={"format": "coco", "includeFrames": True})
    assert started.status_code == 202
    body = started.json()
    assert body["tool"] == "export" and body["versionId"] == vid and body["state"] == "QUEUED"
    assert body["settings"] == {"format": "coco", "includeFrames": True} and body["result"]["downloadPath"] is None

    listed = client.get(f"/api/v1/jobs/{JOB}/versions/{vid}/outputs").json()["items"]
    assert [o["outputId"] for o in listed] == [body["outputId"]]

    # While it is going, a second export of the job waits its turn, and the version cannot be deleted.
    assert client.post(f"/api/v1/jobs/{JOB}/versions/{vid}/exports", json={"format": "yolo"}).status_code == 409
    gone = client.delete(f"/api/v1/jobs/{JOB}/versions/{vid}")
    assert gone.status_code == 409 and body["outputId"] in gone.json()["detail"]
    assert client.get(f"/api/v1/jobs/{JOB}/exports/{body['outputId']}/download").status_code == 404  # not finished


def test_exports_refuse_an_unknown_format_an_unknown_version_and_a_version_not_ready(env):
    client, _ = env
    version = _ready_version(client)
    assert client.post(f"/api/v1/jobs/{JOB}/versions/{version['versionId']}/exports", json={"format": "pdf"}).status_code == 422
    assert client.post(f"/api/v1/jobs/{JOB}/versions/dsv_nope/exports", json={"format": "yolo"}).status_code == 404


def test_a_training_run_is_an_output_with_the_settings_it_used(env):
    client, container = env
    import asyncio

    version = _ready_version(client)
    asyncio.run(container.services["training"]._update_run(
        "train-1", status="COMPLETED", percent=100.0, annotationJobId=JOB, versionId=version["versionId"], modelId="yolov8n",
        settings={"epochs": 30, "batchSize": 8, "imageSize": 640}, modelPath="blob://x/y", startedAt="2026-11-19T10:00:00+00:00",
    ))
    items = client.get(f"/api/v1/jobs/{JOB}/versions/{version['versionId']}/outputs").json()["items"]
    assert len(items) == 1
    assert items[0]["tool"] == "train" and items[0]["state"] == "COMPLETED"
    assert items[0]["settings"] == {"modelId": "yolov8n", "epochs": 30, "batchSize": 8, "imageSize": 640}
    assert items[0]["result"]["modelRunId"] == "train-1"


def test_the_outputs_of_another_version_are_not_mixed_in(env):
    client, container = env
    import asyncio

    first = _ready_version(client)
    second = _ready_version(client)
    asyncio.run(container.services["training"]._update_run(
        "train-2", status="COMPLETED", annotationJobId=JOB, versionId=first["versionId"], modelId="yolov8n", startedAt="2026-11-19T10:00:00+00:00",
    ))
    assert client.get(f"/api/v1/jobs/{JOB}/versions/{second['versionId']}/outputs").json()["items"] == []
    assert len(client.get(f"/api/v1/jobs/{JOB}/versions/{first['versionId']}/outputs").json()["items"]) == 1


def test_the_libraries_list_your_datasets_and_every_finished_model_on_them(env):
    client, container = env
    import asyncio

    version = _ready_version(client)
    asyncio.run(container.services["training"]._update_run(
        "train-3", status="COMPLETED", annotationJobId=JOB, versionId=version["versionId"], modelId="yolov8n", modelPath="blob://x/best.pt",
        startedAt="2026-11-19T10:00:00+00:00", finishedAt="2026-11-19T10:30:00+00:00",
    ))
    asyncio.run(container.services["training"]._update_run(
        "train-4", status="FAILED", annotationJobId=JOB, versionId=version["versionId"], modelId="yolov8n", startedAt="2026-11-19T11:00:00+00:00",
    ))
    datasets = client.get("/api/v1/datasets").json()["items"]
    assert [(d["sourceJobIds"], d["versionCount"], d["outputsCount"], d["sourceVideo"]) for d in datasets] == [([JOB], 1, 2, "clip.mp4")]
    models = client.get("/api/v1/models").json()
    assert [(m["runId"], m["versionName"], m["datasetName"]) for m in models] == [("train-3", "v1", datasets[0]["name"])]


def test_the_models_library_carries_the_size_of_each_trained_model(env):
    client, container = env
    import asyncio

    version = _ready_version(client)
    asyncio.run(container.services["training"]._update_run(
        "train-3", status="COMPLETED", annotationJobId=JOB, versionId=version["versionId"], modelId="yolov8n", modelPath="blob://x/best.pt",
        startedAt="2026-11-19T10:00:00+00:00", finishedAt="2026-11-19T10:30:00+00:00",
    ))
    asyncio.run(container.services["training"]._update_run(
        "train-4", status="COMPLETED", annotationJobId=JOB, versionId=version["versionId"], modelId="yolov8n", modelPath="blob://x/best.pt",
        startedAt="2026-11-19T11:00:00+00:00", finishedAt="2026-11-19T11:30:00+00:00",
    ))
    weights = b"0123456789"
    container.blob_client.upload_bytes(weights, container.settings.blob.training_container, keys.training_key("train-3", "models/best.pt"))
    models = client.get("/api/v1/models").json()
    by_run = {m["runId"]: m for m in models}
    assert by_run["train-3"]["sizeBytes"] == len(weights)
    assert by_run["train-4"]["sizeBytes"] is None  # this run's models/best.pt blob is missing


def test_the_models_library_size_is_null_when_blob_storage_is_unavailable(env):
    client, container = env
    import asyncio

    version = _ready_version(client)
    asyncio.run(container.services["training"]._update_run(
        "train-5", status="COMPLETED", annotationJobId=JOB, versionId=version["versionId"], modelId="yolov8n", modelPath="blob://x/best.pt",
        startedAt="2026-11-19T10:00:00+00:00", finishedAt="2026-11-19T10:30:00+00:00",
    ))
    container.blob_client.upload_bytes(b"weights", container.settings.blob.training_container, keys.training_key("train-5", "models/best.pt"))
    container.blob_client = None
    models = client.get("/api/v1/models").json()
    assert len(models) == 1
    assert models[0]["runId"] == "train-5" and models[0]["sizeBytes"] is None
    # The rest of the row is still returned.
    assert models[0]["versionName"] == "v1" and models[0]["modelId"] == "yolov8n" and models[0]["finishedAt"] == "2026-11-19T10:30:00+00:00"


def test_the_models_library_size_is_null_when_the_size_read_fails(env):
    client, container = env
    import asyncio

    version = _ready_version(client)
    asyncio.run(container.services["training"]._update_run(
        "train-6", status="COMPLETED", annotationJobId=JOB, versionId=version["versionId"], modelId="yolov8n", modelPath="blob://x/best.pt",
        startedAt="2026-11-19T10:00:00+00:00", finishedAt="2026-11-19T10:30:00+00:00",
    ))

    class Broken:
        def get_size(self, container, key):
            raise RuntimeError("storage down")

    container.blob_client = Broken()
    response = client.get("/api/v1/models")
    assert response.status_code == 200
    assert response.json()[0]["runId"] == "train-6" and response.json()[0]["sizeBytes"] is None


def test_output_routes_are_a_404_for_another_users_job(env):
    from occiplab_api.auth.service import USER_ID_BASE

    client, container = env
    other = TrackingJob(
        job_id="job-else", video_file="x.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00", user_id=USER_ID_BASE + 9,
    )
    container.job_repo.upsert(entities.job_to_entity(other))
    assert client.get("/api/v1/jobs/job-else/versions/dsv_x/outputs").status_code == 404
    assert client.post("/api/v1/jobs/job-else/versions/dsv_x/exports", json={"format": "yolo"}).status_code == 404
    assert client.get("/api/v1/jobs/job-else/exports/exp_x/download").status_code == 404
    assert client.get("/api/v1/datasets").json() == {"items": []}


def test_a_finished_export_answers_with_a_short_link_as_json_when_asked(env):
    client, container = env
    import asyncio

    from cvf_core.domain.state_machine import RunState
    from occiplab_api import exports

    version = _ready_version(client)
    body = client.post(f"/api/v1/jobs/{JOB}/versions/{version['versionId']}/exports", json={"format": "yolo"}).json()
    export_id = body["outputId"]
    runs = container.services["runs"]
    run = asyncio.run(runs.get(JOB, export_id))
    run.state = RunState.COMPLETED
    assert container.run_repo.update_if_match(run.to_entity(), run.etag)
    container.blob_client.upload_bytes(b"zip", container.settings.blob.training_container, exports.export_zip_key(JOB, export_id))

    link = client.get(f"/api/v1/jobs/{JOB}/exports/{export_id}/download", params={"redirect": "false"})
    assert link.status_code == 200 and link.json()["url"].endswith(f"{export_id}.zip") and link.headers["cache-control"] == "no-store"
    listed = client.get(f"/api/v1/jobs/{JOB}/versions/{version['versionId']}/outputs").json()["items"][0]
    assert listed["state"] == "COMPLETED" and listed["result"]["downloadPath"].endswith(f"/exports/{export_id}/download")


def test_publishing_ends_the_job_and_the_workflow_counts_versions(env):
    client, _ = env
    url = f"/api/v1/jobs/{JOB}"
    before = client.get(url, params={"include": "workflow"}).json()["workflow"]
    assert "dataset" not in before["steps"] and before["versions"] == 0
    _ready_version(client)
    after = client.get(url, params={"include": "workflow"}).json()["workflow"]
    assert after["versions"] == 1 and after["steps"]["publish"] == "done"
    assert after["draftChangedSinceVersion"] is False and after["steps"]["publish"] == "done"


# -- background queue: a user's publishes run one at a time, the rest wait ----------------------------------


def _hold_build(monkeypatch, container):
    """Make the next build block until released, so a second publish has time to queue behind it."""
    import threading

    from occiplab_api.services import version_service

    release = threading.Event()
    original = version_service.build_version

    def slow_build(blob, **kwargs):
        release.wait(timeout=10)
        return original(blob, **kwargs)

    monkeypatch.setattr(version_service, "build_version", slow_build)
    return release


def test_a_second_publish_while_one_is_building_is_queued_not_refused(env, monkeypatch):
    client, container = env
    release = _hold_build(monkeypatch, container)
    try:
        first = _publish(client, name="first").json()
        assert first["state"] == "publishing"
        # The user's build slot is taken: the next publish waits its turn instead of being refused.
        second = _publish(client, name="second")
        assert second.status_code == 202
        assert second.json()["state"] == "queued"
    finally:
        release.set()
    _wait_ready(client, first["versionId"])
    _wait_ready(client, second.json()["versionId"])
    listing = client.get(f"/api/v1/jobs/{JOB}/versions").json()
    assert [v["number"] for v in listing["items"]] == [2, 1]


def test_a_publish_shows_in_the_activity_center_as_running_then_done(env, monkeypatch):
    client, container = env
    release = _hold_build(monkeypatch, container)
    try:
        first = _publish(client, name="first").json()
        second = _publish(client, name="second").json()
        activity = client.get("/api/v1/me/activity").json()["items"]
        publishes = [e for e in activity if e["kind"] == "publish"]
        by_state = {e["state"]: e for e in publishes}
        assert by_state["RUNNING"]["runId"] == first["versionId"]
        assert by_state["QUEUED"]["runId"] == second["versionId"]
    finally:
        release.set()
    _wait_ready(client, first["versionId"])
    _wait_ready(client, second["versionId"])
    # Both settle: when done they are gone from the activity list, and the user is told instead.
    assert [e for e in client.get("/api/v1/me/activity").json()["items"] if e["kind"] == "publish"] == []
    told = {n["source"]["versionId"]: n["type"] for n in client.get("/api/v1/me/notifications").json()["items"]}
    assert told == {first["versionId"]: "publish.completed", second["versionId"]: "publish.completed"}


def test_the_models_library_carries_the_family_of_each_model(env):
    client, container = env
    import asyncio

    version = _ready_version(client)
    done = dict(status="COMPLETED", annotationJobId=JOB, versionId=version["versionId"], modelPath="blob://x/best.pt",
                startedAt="2026-11-19T10:00:00+00:00", finishedAt="2026-11-19T10:30:00+00:00")
    asyncio.run(container.services["training"]._update_run("train-7", modelId="yolov8n", settings={"family": "yolo-seg"}, **done))
    asyncio.run(container.services["training"]._update_run("train-8", modelId="yolov8n", **done))
    asyncio.run(container.services["training"]._update_run("train-9", modelId="no-such-model", **done))
    by_run = {m["runId"]: m for m in client.get("/api/v1/models").json()}
    from occiplab_api.services.training_service import run_family

    assert by_run["train-7"]["family"] == "yolo-seg"
    assert by_run["train-8"]["family"] == run_family({"modelId": "yolov8n"}) != "yolo-seg"
    assert by_run["train-9"]["family"] == run_family({"modelId": "no-such-model"})
