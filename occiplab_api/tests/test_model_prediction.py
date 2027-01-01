"""Trying a model (#267): eight routes, the shared placement rule, the controls on a document a user's machine wrote, and deletion.

Two resources are named by one request (a trained model and, for a video, a job), so ownership is checked twice and every foreign or
mismatched id reads as the same 404. A model trained in the cloud, or with no positive record of where it was trained, is never run.
A worker's result is untrusted: a hostile document is refused before it is parsed, one document is read at a time, and a forged one reads
as a result that cannot be read.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from cvf_core.blob import keys
from cvf_core.domain.prediction_document import ExpectedPrediction, prediction_document
from cvf_core.domain.state_machine import RunState
from cvf_core.queue.messages import JobKind
from occiplab_api import model_predictions as store
from occiplab_api.auth.service import USER_ID_BASE
from occiplab_api.dispatch.runs import RunRecord
from occiplab_api.tests.test_model_evaluation import (  # noqa: F401  (fixtures)
    FOREIGN_RUN,
    JOB,
    OTHER_USER,
    RUN,
    _seed_run,
    _typed_blobs,
    ev_env,
)
from occiplab_api.tests.test_versions_api import env  # noqa: F401  (a fixture the evaluation's one builds on)

JPEG = b"\xff\xd8\xff\xe0" + b"jpeg-bytes" * 40
PNG = b"\x89PNG\r\n\x1a\n" + b"png-bytes" * 40
RUN_B = "train-" + "d" * 32
CLASSES = ["car"]
WORKER_REASONS = (
    "This kind of model cannot be tried yet.",
    "The weights of this model changed since the run was started. Open the model and try again.",
    "The video is no longer available.",
    "The image could not be read.",
    "The model found too many objects to show.",
    "Preparing the video took too long.",
    "The model could not be run.",
    "This machine cannot confine the run, so it did not start.",
)


@pytest.fixture()
def pr_env(ev_env):  # noqa: F811
    client, c, version, line, state = ev_env
    state.kinds = ["model.predict"]
    state.version_id = version["versionId"]
    c.services["video_uploads"].register_run_listener()
    yield client, c, line, state


def _base(run=RUN):
    return f"/api/v1/training-runs/{run}/predictions"


def _video(client, run=RUN, job=JOB, headers=None):
    return client.post(_base(run), json={"jobId": job}, headers=headers or {})


def _image(client, data=JPEG, run=RUN, headers=None):
    return client.post(f"{_base(run)}/image", content=data, headers={"Content-Type": "application/octet-stream", **(headers or {})})


def _start_video(client) -> str:
    res = _video(client)
    assert res.status_code == 202, res.text
    return res.json()["predictionId"]


def _start_image(client, data=JPEG) -> str:
    res = _image(client, data)
    assert res.status_code == 202, res.text
    return res.json()["predictionId"]


def _dispatch(c, prediction_id, job=JOB):
    return asyncio.run(c.services["runs"].get(job, prediction_id))


def _request(c, prediction_id):
    return asyncio.run(c.services["runs"].read_request(_dispatch(c, prediction_id)))


def _blobs(c, prefix=""):
    container = c.settings.blob.training_container
    return sorted(b["name"] for p in ("predictions/", "prediction-sources/") for b in c.blob_client.list_blobs(container, p)
                  if b["name"].startswith(prefix))


def _item(frame, detections):
    return {"frame": frame, "detections": detections}


def _detection(confidence=0.9, box=(0.1, 0.1, 0.5, 0.5), class_id=0):
    return {"classId": class_id, "confidence": confidence, "box": list(box)}


def _document(prediction_id, source="image", items=None, **changes):
    exp = ExpectedPrediction(prediction_id, "detect", source, CLASSES)
    if source == "image":
        items = items or [_item(0, [_detection(0.9), _detection(0.3, (0.2, 0.2, 0.4, 0.4)), _detection(0.06, (0.5, 0.5, 0.9, 0.9))])]
        extra = {}
    else:
        items = items or [_item(0, [_detection(0.9)]), _item(4, []), _item(8, [_detection(0.4)])]
        extra = {"total_frames": 100, "stride": 4}
    doc = prediction_document(
        expected=exp, width=64, height=48,
        settings={"minConfidence": 0.05, "iou": 0.7, "maxDetections": 100, "imageSize": 640}, items=items, **extra,
    )
    return {**doc, **changes}


def _big_segment_document(prediction_id, frames=7, per_frame=300):
    """A segment video document of about 2000 detections, each with a polygon: big enough that gzip halves it, under the 8 MiB cap."""
    exp = ExpectedPrediction(prediction_id, "segment", "video", CLASSES)
    items = []
    for i in range(frames):
        detections = []
        for j in range(per_frame):
            x = 0.05 + 0.001 * (j % 100)
            detections.append({
                "classId": 0, "confidence": 0.9, "box": [x, 0.1, x + 0.4, 0.5],
                "polygon": [[x, 0.1], [x + 0.4, 0.1], [x + 0.4, 0.5], [x, 0.5]],
            })
        items.append(_item(i * 4, detections))
    return prediction_document(
        expected=exp, width=64, height=48,
        settings={"minConfidence": 0.05, "iou": 0.7, "maxDetections": 300, "imageSize": 640},
        items=items, total_frames=100, stride=4,
    )


def _put_document(c, prediction_id, doc=None, raw=None, job=JOB, source="image"):
    body = raw if raw is not None else json.dumps(doc if doc is not None else _document(prediction_id, source)).encode()
    c.blob_client.upload_bytes(body, c.settings.blob.training_container, keys.prediction_document_key(job, prediction_id))


def _put_picture(c, prediction_id, data=b"\xff\xd8jpeg", content_type="image/jpeg", job=JOB):
    c.blob_client.upload_bytes(data, c.settings.blob.training_container, keys.prediction_picture_key(job, prediction_id), content_type)


def _finish(c, prediction_id, error=None, job=JOB):
    runs = c.services["runs"]
    asyncio.run(runs.claim_for_connector(job, prediction_id, connector_id="m1", pool_id="pool-1", machine_id="m1", runtime="training"))
    worker = "connector:m1"
    asyncio.run(runs.heartbeat(job, prediction_id, worker, stage="predicting", progress=40))
    if error is not None:
        asyncio.run(runs.fail(job, prediction_id, worker, safe_message=error, retryable=False))
    else:
        asyncio.run(runs.complete(job, prediction_id, worker, {"document": "prediction.json", "source": "image", "frames": 1, "stride": 1}))


def _done_image(client, c):
    prediction_id = _start_image(client)
    _put_document(c, prediction_id)
    _put_picture(c, prediction_id)
    _finish(c, prediction_id)
    return prediction_id


def _done_video(client, c):
    prediction_id = _start_video(client)
    _put_document(c, prediction_id, source="video")
    _finish(c, prediction_id)
    return prediction_id


def _notified(c):
    rows = asyncio.run(c.services["notifications"].list(USER_ID_BASE))["items"]
    return [r for r in rows if str(r.get("type", "")).startswith("model-prediction.")]


def _foreign_job(c, job_id="job-victim"):
    from cvf_core.domain.models import TrackingJob, TrackingJobStatus
    from occiplab_api.storage import entities

    c.job_repo.upsert(entities.job_to_entity(TrackingJob(
        job_id=job_id, video_file="v.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
        created_at="2026-11-14T00:00:00+00:00", updated_at="2026-11-14T00:00:00+00:00", user_id=OTHER_USER)))
    c.blob_client.upload_bytes(b"video", c.settings.blob.video_container, keys.video_key(job_id, "v.mp4"))
    return job_id


# -- can it be tried -------------------------------------------------------------------------------------------------


def test_a_machine_trained_model_is_runnable_and_has_no_results_yet(pr_env):
    client, c, line, _ = pr_env
    res = client.get(_base())
    assert res.status_code == 200 and res.headers["cache-control"] == "no-store"
    assert res.json() == {"runnable": True, "reason": None, "message": None, "items": []}


@pytest.mark.parametrize("reason,message", [
    ("licence", "This model needs a licence your account does not have."),
    ("family", "This kind of model cannot be tried yet."),
    ("weights", "This model has no trained weights to run."),
    ("not-yet", "This model cannot be tried yet."),
    ("no-machine", "None of your machines can run this model."),
])
def test_each_reason_a_model_cannot_be_tried_is_listed_with_its_text_and_refused_at_start(pr_env, monkeypatch, reason, message):
    client, c, line, state = pr_env
    if reason == "licence":
        from occiplab_api.services import prediction_service

        monkeypatch.setattr(prediction_service, "allows", lambda user, tier: False)
    elif reason == "family":
        _seed_run(c, state.version_id, family="rfdetr.detect")
    elif reason == "weights":
        asyncio.run(c.services["training"]._update_run(RUN, status="RUNNING"))
    elif reason == "not-yet":
        _seed_run(c, state.version_id, placement="cloud")
    else:
        state.machines = []
    listed = client.get(_base()).json()
    assert listed["runnable"] is False and listed["reason"] == reason and listed["message"].startswith(message)
    for res in (_video(client), _image(client)):
        assert res.status_code == 409 and res.json()["detail"] == listed["message"]
    assert not line.rows and not _blobs(c)


def test_an_unknown_origin_and_a_blank_one_are_not_run(pr_env):
    client, c, line, state = pr_env
    _seed_run(c, state.version_id, dispatch=False)
    assert client.get(_base()).json()["reason"] == "not-yet"
    _seed_run(c, state.version_id)
    assert c.run_repo.update_if_match({"PartitionKey": JOB, "RowKey": RUN, "placementType": ""}, None)
    assert client.get(_base()).json()["reason"] == "not-yet"
    assert _video(client).status_code == 409


# -- starting --------------------------------------------------------------------------------------------------------


def test_a_video_run_is_recorded_marked_queued_and_sent_exactly_what_the_worker_reads(pr_env):
    client, c, line, _ = pr_env
    res = _video(client)
    assert res.status_code == 202 and res.headers["cache-control"] == "no-store"
    body = res.json()
    prediction_id = body["predictionId"]
    assert res.headers["location"] == f"{_base()}/{prediction_id}"
    assert body["state"] == "QUEUED" and body["source"] == "video" and body["sourceJobId"] == JOB and body["modelRunId"] == RUN
    assert line.rows == [prediction_id] and prediction_id.startswith("pr_")
    request = _request(c, prediction_id)
    assert set(request) == {
        "prediction_id", "model_run_id", "family", "task", "class_names", "image_size", "weights_key", "weights_sha256",
        "weights_origin", "source", "prediction_prefix", "artifact_container", "source_video",
    }
    assert request["prediction_id"] == prediction_id and request["model_run_id"] == RUN
    assert request["family"] == "ultralytics.detect" and request["task"] == "detect" and request["class_names"] == CLASSES
    assert request["image_size"] == 640 and request["weights_origin"] == "machine" and request["source"] == "video"
    assert request["weights_key"] == keys.training_key(RUN, "models/best.pt")
    assert request["prediction_prefix"] == keys.prediction_prefix(JOB, prediction_id)
    assert request["artifact_container"] == c.settings.blob.training_container
    assert len(request["weights_sha256"]) == 64
    video = request["source_video"]
    assert set(video) == {"container", "key", "etag"} and video["key"] == keys.video_key(JOB, "clip.mp4")
    assert video["container"] == c.settings.blob.video_container and video["etag"]
    record = store.read_record(c.blob_client, c.settings.blob.training_container, JOB, prediction_id)
    assert record["modelRunId"] == RUN and record["sourceJobId"] == JOB and record["videoFile"] == "clip.mp4"
    assert _blobs(c) == sorted([
        keys.prediction_record_key(JOB, prediction_id), keys.prediction_source_key(JOB, JOB, prediction_id),
    ])
    assert _dispatch(c, prediction_id).kind is JobKind.MODEL_PREDICT


def test_an_image_run_stores_the_upload_as_opaque_bytes_and_names_it_by_the_brokers_own_key(pr_env):
    client, c, line, _ = pr_env
    for data in (JPEG, PNG):
        prediction_id = _start_image(client, data)
        request = _request(c, prediction_id)
        assert request["source"] == "image" and "source_video" not in request
        assert request["source_image_key"] == keys.prediction_image_key(JOB, prediction_id)
        container = c.settings.blob.training_container
        assert c.blob_client.download_bytes(container, request["source_image_key"]) == data
        assert c.blob_client.get_properties(container, request["source_image_key"])["content_type"] == "application/octet-stream"
        assert not [b for b in _blobs(c) if "prediction-sources" in b]
        asyncio.run(c.services["runs"].request_cancel(JOB, prediction_id, force=True))


def test_two_starts_at_once_make_one_run(pr_env):
    client, c, line, _ = pr_env
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: _video(client), range(2)))
    assert sorted(r.status_code for r in results) == [202, 409]
    assert len(line.rows) == 1
    assert len([b for b in _blobs(c) if b.endswith(".json")]) == 1


def test_a_second_start_while_one_is_active_is_refused(pr_env):
    client, c, line, _ = pr_env
    _start_video(client)
    res = _video(client)
    assert res.status_code == 409 and res.json()["detail"] == "A model is already running."


def test_a_repeated_idempotent_start_returns_the_same_prediction_and_queues_one_run(pr_env):
    client, c, line, _ = pr_env
    first = _video(client, headers={"Idempotency-Key": "key-1"})
    again = _video(client, headers={"Idempotency-Key": "key-1"})
    assert first.status_code == again.status_code == 202
    assert first.json()["predictionId"] == again.json()["predictionId"] and len(line.rows) == 1
    other_body = client.post(_base(), json={"jobId": "other"}, headers={"Idempotency-Key": "key-1"})
    assert other_body.status_code in (404, 422)
    image = _image(client, headers={"Idempotency-Key": "key-2"})
    assert image.status_code == 409  # the first run is still active


def test_a_repeated_idempotent_image_start_is_one_run_and_reads_no_second_body(pr_env):
    client, c, line, _ = pr_env
    first = _image(client, headers={"Idempotency-Key": "img-1"})
    again = _image(client, headers={"Idempotency-Key": "img-1"})
    assert first.status_code == again.status_code == 202
    assert first.json()["predictionId"] == again.json()["predictionId"] and len(line.rows) == 1


def test_the_start_rate_is_six_a_minute_and_the_seventh_is_429(pr_env):
    client, c, line, _ = pr_env
    from occiplab_api.services.prediction_service import service_for

    service = service_for(c)
    for _ in range(6):
        service._rate_charge(USER_ID_BASE)
    res = _video(client)
    assert res.status_code == 429 and not line.rows and not _blobs(c)
    assert _image(client).status_code == 429


def test_a_model_keeps_at_most_fifty_results(pr_env):
    client, c, line, _ = pr_env
    container = c.settings.blob.training_container
    for i in range(store.MAX_PER_MODEL):
        record = {
            "predictionId": f"pr_{i:016x}", "jobId": JOB, "modelRunId": RUN, "userId": USER_ID_BASE, "source": "image",
            "task": "detect", "classes": CLASSES,
            "model": {"baseModel": "yolo26n", "family": "ultralytics.detect", "imageSize": 640, "weightsSha256": "a" * 64},
            "placement": "machine", "weightsOrigin": "machine", "createdAt": f"2026-11-14T00:{i:02d}:00+00:00",
        }
        store.write_record(c.blob_client, container, record)
    assert len(client.get(_base()).json()["items"]) == 50
    res = _image(client)
    assert res.status_code == 409 and "too many results" in res.json()["detail"]
    assert not line.rows


def test_a_video_job_without_a_video_or_with_a_missing_blob_is_refused(pr_env):
    client, c, line, _ = pr_env
    c.blob_client.delete(c.settings.blob.video_container, keys.video_key(JOB, "clip.mp4"))
    res = _video(client)
    assert res.status_code == 409 and "no video" in res.json()["detail"]
    job = c.services["job"].get_live(JOB)
    job.video_file = ""
    asyncio.run(c.services["job"].persist(job))
    assert _video(client).status_code == 409
    assert not line.rows and not _blobs(c)


def test_the_body_of_a_video_start_takes_only_a_job_id(pr_env):
    client, c, line, _ = pr_env
    assert client.post(_base(), json={"jobId": JOB, "name": "x"}).status_code == 422
    assert client.post(_base(), json={}).status_code == 422
    assert client.post(_base(), json={"jobId": "../x"}).status_code == 422
    assert client.post(_base(), json={"jobId": "a" * 101}).status_code == 422
    assert not line.rows


def test_a_retarget_to_the_cloud_is_refused(pr_env):
    from occiplab_api.dispatch.service import RunConflict

    client, c, line, _ = pr_env
    prediction_id = _start_video(client)
    with pytest.raises(RunConflict):
        asyncio.run(c.services["runs"].retarget_to_cloud(JOB, prediction_id))
    from occiplab_api.dispatch.service import PlacementNotAllowed

    with pytest.raises(PlacementNotAllowed):
        asyncio.run(c.services["runs"].start_run(JOB, JobKind.MODEL_PREDICT, USER_ID_BASE, {}, attempt_id="pr_" + "1" * 16))


# -- the image route -------------------------------------------------------------------------------------------------


class _Body:
    """A request body that records whether anything was pulled from it."""

    def __init__(self, data: bytes, chunk: int = 64 * 1024):
        self.data, self.chunk, self.pulled = data, chunk, 0

    def __iter__(self):
        for start in range(0, len(self.data), self.chunk):
            self.pulled += 1
            yield self.data[start:start + self.chunk]


def test_the_route_reads_no_body_when_the_model_is_not_the_callers(pr_env):
    client, c, line, _ = pr_env
    _foreign_job(c)
    _seed_run(c, "dsv_x", run_id=FOREIGN_RUN, job_id="job-victim")
    body = _Body(JPEG)
    res = client.post(f"{_base(FOREIGN_RUN)}/image", content=body)
    assert res.status_code == 404 and body.pulled == 0
    missing = client.post(f"{_base('train-' + 'c' * 32)}/image", content=_Body(JPEG))
    assert missing.status_code == 404


def test_the_route_reads_no_body_when_the_model_cannot_be_run_or_the_user_is_busy_or_over_the_rate(pr_env):
    client, c, line, state = pr_env
    from occiplab_api.services.prediction_service import service_for

    state.machines = []
    body = _Body(JPEG)
    assert client.post(f"{_base()}/image", content=body).status_code == 409 and body.pulled == 0
    state.machines = [SimpleNamespace(revoked=False, pool_id="pool-1", connector_id="m1", os="windows")]
    for _ in range(6):
        service_for(c)._rate_charge(USER_ID_BASE)
    body = _Body(JPEG)
    assert client.post(f"{_base()}/image", content=body).status_code == 429 and body.pulled == 0
    service_for(c)._starts.clear()
    _start_image(client)
    body = _Body(JPEG)
    assert client.post(f"{_base()}/image", content=body).status_code == 409 and body.pulled == 0


def test_ten_megabytes_plus_one_byte_is_413_with_and_without_a_content_length(pr_env):
    client, c, line, _ = pr_env
    data = b"\xff\xd8\xff" + b"x" * (store.MAX_IMAGE_BYTES - 2)  # one byte over
    assert len(data) == store.MAX_IMAGE_BYTES + 1
    with_length = client.post(f"{_base()}/image", content=data)
    assert with_length.status_code == 413
    without_length = client.post(f"{_base()}/image", content=_Body(data))  # a generator: chunked, no Content-Length
    assert without_length.status_code == 413
    exactly = b"\xff\xd8\xff" + b"x" * (store.MAX_IMAGE_BYTES - 3)
    assert len(exactly) == store.MAX_IMAGE_BYTES
    assert client.post(f"{_base()}/image", content=_Body(exactly)).status_code == 202
    assert len(line.rows) == 1


@pytest.mark.parametrize("data", [
    b"GIF89a" + b"x" * 64, b"<svg xmlns='http://www.w3.org/2000/svg'></svg>" * 3, b"<html><body>hi</body></html>" * 4,
    b"", b"\xff\xd8", b"\x89PNG", b"II*\x00" + b"x" * 64,
])
def test_only_a_jpeg_or_a_png_by_its_first_bytes_is_taken(pr_env, data):
    client, c, line, _ = pr_env
    res = client.post(f"{_base()}/image", content=data, headers={"Content-Type": "image/jpeg"})
    assert res.status_code == 415 and not line.rows and not _blobs(c)


def test_the_image_route_is_not_exempt_from_the_body_limit_and_takes_no_name_or_body_parameter(pr_env):
    from occiplab_api.main import app

    guard = [m for m in app.user_middleware if m.cls.__name__ == "BodySizeLimitMiddleware"]
    assert guard and all(not m.kwargs["exempt"](f"{_base()}/image") for m in guard)
    import inspect

    from occiplab_api.api.v1.training import start_image_prediction

    assert set(inspect.signature(start_image_prediction).parameters) == {"run_id", "request", "response", "job_id", "user", "idempotency_key"}
    client, c, line, _ = pr_env
    prediction_id = _start_image(client)
    assert "name" not in client.get(f"{_base()}/{prediction_id}").json()


# -- ownership -------------------------------------------------------------------------------------------------------


def test_another_users_model_job_or_prediction_is_one_404_on_every_route(pr_env):
    client, c, line, _ = pr_env
    prediction_id = _done_image(client, c)
    _foreign_job(c)
    _seed_run(c, "dsv_x", run_id=FOREIGN_RUN, job_id="job-victim")
    owner_gone_model = {
        "list": client.get(_base(FOREIGN_RUN)),
        "start": _video(client, run=FOREIGN_RUN),
        "image": _image(client, run=FOREIGN_RUN),
        "get": client.get(f"{_base(FOREIGN_RUN)}/{prediction_id}"),
        "document": client.get(f"{_base(FOREIGN_RUN)}/{prediction_id}/document"),
        "picture": client.get(f"{_base(FOREIGN_RUN)}/{prediction_id}/picture"),
        "download": client.get(f"{_base(FOREIGN_RUN)}/{prediction_id}/download", params={"format": "coco"}),
        "delete": client.delete(f"{_base(FOREIGN_RUN)}/{prediction_id}"),
    }
    assert {name: res.status_code for name, res in owner_gone_model.items()} == dict.fromkeys(owner_gone_model, 404)
    # the video's job is somebody else's, or does not exist: the same 404, and nothing was recorded
    foreign_job = _video(client, job="job-victim")
    missing_job = _video(client, job="job-nothing")
    assert foreign_job.status_code == missing_job.status_code == 404
    assert _blobs(c, "prediction-sources") == []
    assert c.blob_client.get_properties(c.settings.blob.training_container, keys.prediction_record_key(JOB, prediction_id)) is not None


def test_a_record_of_model_a_read_through_model_b_is_a_404_on_every_id_route(pr_env):
    client, c, line, _ = pr_env
    prediction_id = _done_image(client, c)
    _seed_run(c, "dsv_x", run_id=RUN_B, job_id=JOB)
    assert client.get(f"{_base(RUN_B)}").json()["items"] == []
    responses = [
        client.get(f"{_base(RUN_B)}/{prediction_id}"), client.get(f"{_base(RUN_B)}/{prediction_id}/document"),
        client.get(f"{_base(RUN_B)}/{prediction_id}/picture"),
        client.get(f"{_base(RUN_B)}/{prediction_id}/download", params={"format": "yolo"}),
        client.delete(f"{_base(RUN_B)}/{prediction_id}"),
    ]
    assert [r.status_code for r in responses] == [404] * 5
    assert client.get(f"{_base()}/{prediction_id}").status_code == 200  # still there under its own model


def test_malformed_and_unknown_prediction_ids_are_404(pr_env):
    client, c, line, _ = pr_env
    for bad in ("pr_zzzz", "../x", "pr_" + "0" * 16, "PR_" + "0" * 16, "x" * 300):
        assert client.get(f"{_base()}/{bad}").status_code == 404
        assert client.delete(f"{_base()}/{bad}").status_code == 404


def test_every_new_route_has_the_two_checks(pr_env):
    from occiplab_api.auth.access import require_run_access
    from occiplab_api.dependencies import get_current_user
    from occiplab_api.main import app
    from occiplab_api.tests.test_route_authorisation import _calls, _v1_routes

    routes = [r for r in _v1_routes() if "/predictions" in r.path and "/artifacts/" not in r.path]
    assert len(routes) == 8
    for route in routes:
        assert require_run_access in _calls(route.dependant) and get_current_user in _calls(route.dependant)
    assert app


# -- reading ---------------------------------------------------------------------------------------------------------


def test_the_poll_and_the_list_never_read_a_document(pr_env, monkeypatch):
    client, c, line, _ = pr_env
    prediction_id = _done_image(client, c)
    reads = []
    original = type(c.blob_client).download_range

    def watching(self, container, key, offset, length):
        reads.append(key)
        return original(self, container, key, offset, length)

    monkeypatch.setattr(type(c.blob_client), "download_range", watching)
    monkeypatch.setattr(store, "read_document", lambda *a, **k: pytest.fail("a document was read"))
    for _ in range(3):
        assert client.get(f"{_base()}/{prediction_id}").json()["state"] == "COMPLETED"
        assert len(client.get(_base()).json()["items"]) == 1
    assert not [k for k in reads if k.endswith("prediction.json")]


def test_the_poll_follows_the_run_and_maps_stage_percent_and_the_closed_reasons(pr_env):
    client, c, line, _ = pr_env
    prediction_id = _start_image(client)
    runs = c.services["runs"]
    asyncio.run(runs.claim_for_connector(JOB, prediction_id, connector_id="m1", pool_id="pool-1", machine_id="m1", runtime="training"))
    asyncio.run(runs.heartbeat(JOB, prediction_id, "connector:m1", stage="predicting", progress=40))
    view = client.get(f"{_base()}/{prediction_id}").json()
    assert view["state"] == "RUNNING" and view["stage"] == "predicting" and 0 < view["percent"] < 100 and view["error"] is None
    asyncio.run(runs.heartbeat(JOB, prediction_id, "connector:m1", stage="drive-by-shooting", progress=41))
    assert client.get(f"{_base()}/{prediction_id}").json()["stage"] is None


def test_the_video_preparation_timeout_reads_as_itself_and_anything_like_it_reads_generic():
    assert store.failure_reason("Preparing the video took too long.") == "Preparing the video took too long."
    assert store.failure_reason("Preparing the video took too long. extra") == store.GENERIC
    assert store.failure_reason(None) == store.GENERIC and store.failure_reason(7) == store.GENERIC


@pytest.mark.parametrize("sent,shown", [*[(r, r) for r in WORKER_REASONS], ("Traceback: C:\\secret\\file.py line 3", "The model could not be run."),
                                         ("", "The model could not be run.")])
def test_a_failed_run_shows_only_a_closed_text(pr_env, sent, shown):
    client, c, line, _ = pr_env
    prediction_id = _start_image(client)
    _finish(c, prediction_id, error=sent)
    view = client.get(f"{_base()}/{prediction_id}").json()
    assert view["state"] == "FAILED" and view["error"] == shown
    assert client.get(f"{_base()}/{prediction_id}/document").status_code == 409


def test_a_run_that_was_stopped_reads_as_stopped(pr_env):
    client, c, line, _ = pr_env
    prediction_id = _start_image(client)
    asyncio.run(c.services["runs"].request_cancel(JOB, prediction_id, force=False))
    view = client.get(f"{_base()}/{prediction_id}").json()
    assert view["state"] == "CANCELLED" and view["error"] == "The run was stopped."


def test_the_list_carries_the_video_job_name_and_is_newest_first(pr_env):
    client, c, line, _ = pr_env
    first = _done_video(client, c)
    second = _done_image(client, c)
    items = client.get(_base()).json()["items"]
    assert [i["predictionId"] for i in items] == [second, first]
    video = items[1]
    assert video["source"] == "video" and video["sourceJobId"] == JOB and video["sourceName"]
    assert items[0]["sourceJobId"] is None


def test_the_document_is_served_as_bytes_that_core_parsed(pr_env):
    client, c, line, _ = pr_env
    prediction_id = _done_image(client, c)
    res = client.get(f"{_base()}/{prediction_id}/document")
    assert res.status_code == 200 and res.headers["content-type"] == "application/json" and res.headers["cache-control"] == "no-store"
    doc = res.json()
    assert doc["type"] == "prediction" and doc["predictionId"] == prediction_id and doc["classes"] == CLASSES
    assert len(doc["items"]) == 1 and len(doc["items"][0]["detections"]) == 3


def test_the_document_is_gzipped_only_when_the_client_accepts_it(pr_env):
    client, c, line, _ = pr_env
    asyncio.run(c.services["training"]._update_run(
        RUN, settings={"family": "ultralytics.segment", "task": "segment", "parameters": {"imageSize": 640}},
    ))
    prediction_id = _start_video(client)
    _put_document(c, prediction_id, doc=_big_segment_document(prediction_id))
    _finish(c, prediction_id)
    url = f"{_base()}/{prediction_id}/document"
    res = client.get(url, headers={"Accept-Encoding": "gzip"})
    assert res.status_code == 200 and res.headers["content-type"] == "application/json"
    assert res.headers["content-encoding"] == "gzip" and "accept-encoding" in res.headers["vary"].lower()
    assert res.headers["cache-control"] == "no-store" and res.headers["x-content-type-options"] == "nosniff"
    # the body really is gzip (httpx decoded it to the same JSON as the identity response) and compression at least halves it
    assert int(res.headers["content-length"]) * 2 < len(res.content)
    plain = client.get(url, headers={"Accept-Encoding": "identity"})
    assert plain.status_code == 200 and "content-encoding" not in plain.headers
    assert "accept-encoding" in plain.headers["vary"].lower()
    assert plain.content == res.content


def test_the_document_read_logs_the_phase_times_and_only_the_prediction_id(pr_env, caplog):
    client, c, line, _ = pr_env
    prediction_id = _done_image(client, c)
    with caplog.at_level(logging.INFO, logger="occiplab_api.services.prediction_service"):
        res = client.get(f"{_base()}/{prediction_id}/document", headers={"Accept-Encoding": "gzip"})
    assert res.status_code == 200
    lines = [r.getMessage() for r in caplog.records if r.name == "occiplab_api.services.prediction_service" and r.levelno >= logging.INFO]
    assert len(lines) == 1
    message = lines[0]
    for key in ("read_ms", "parse_ms", "serialise_ms", "gzip_ms", "raw_bytes", "sent_bytes", prediction_id):
        assert key in message
    assert str(USER_ID_BASE) not in message and RUN not in message


def test_a_document_is_read_only_for_a_completed_run(pr_env):
    client, c, line, _ = pr_env
    prediction_id = _start_image(client)
    _put_document(c, prediction_id)
    for path in ("document", "picture"):
        assert client.get(f"{_base()}/{prediction_id}/{path}").status_code == 409
    assert client.get(f"{_base()}/{prediction_id}/download", params={"format": "coco"}).status_code == 409


@pytest.mark.parametrize("mutate", [
    lambda d, p: {**d, "predictionId": "pr_" + "e" * 16},
    lambda d, p: {**d, "task": "segment"},
    lambda d, p: {**d, "source": "video"},
    lambda d, p: {**d, "classes": ["truck"]},
    lambda d, p: {**d, "classes": ["car", "bike"]},
    lambda d, p: {**d, "width": 0},
    lambda d, p: {**d, "width": 16385},
    lambda d, p: {**d, "type": "evaluation"},
    lambda d, p: {**d, "items": [_item(1, [])], "frames": {"total": 1, "covered": 1, "stride": 1}},
    lambda d, p: {**d, "items": [_item(0, [{"classId": 7, "confidence": 0.9, "box": [0.1, 0.1, 0.2, 0.2]}])]},
])
def test_a_document_that_does_not_match_the_record_reads_as_unreadable(pr_env, mutate):
    client, c, line, _ = pr_env
    prediction_id = _start_image(client)
    _put_document(c, prediction_id, mutate(_document(prediction_id), prediction_id))
    _put_picture(c, prediction_id)
    _finish(c, prediction_id)
    for path, params in (("document", {}), ("download", {"format": "coco"}), ("download", {"format": "yolo"})):
        res = client.get(f"{_base()}/{prediction_id}/{path}", params=params)
        assert res.status_code == 409 and res.json()["detail"] == "The result could not be read."
    assert client.get(f"{_base()}/{prediction_id}/picture").status_code == 404


def test_a_hostile_document_is_refused_without_json_loads_being_called(pr_env, monkeypatch):
    client, c, line, _ = pr_env
    import cvf_core.domain.prediction_document as core_document

    prediction_id = _start_image(client)
    _put_picture(c, prediction_id)
    _finish(c, prediction_id)
    hostile = b"[" * (3 * 1024 * 1024) + b"]" * (3 * 1024 * 1024)  # 6 MB, under the size cap, over the bracket cap
    _put_document(c, prediction_id, raw=hostile)
    parsed = []
    monkeypatch.setattr(core_document, "json", SimpleNamespace(loads=lambda *a, **k: parsed.append(1) or {}))
    res = client.get(f"{_base()}/{prediction_id}/document")
    assert res.status_code == 409 and not parsed
    huge = b"{" + b" " * (store.MAX_DOCUMENT_BYTES + 10) + b"}"
    _put_document(c, prediction_id, raw=huge)
    assert client.get(f"{_base()}/{prediction_id}/document").status_code == 409 and not parsed
    # the read itself is bounded: no more than the cap plus one byte is asked of storage
    seen = []
    original = type(c.blob_client).download_range

    def watching(self, container, key, offset, length):
        if key.endswith("prediction.json"):
            seen.append(length)
        return original(self, container, key, offset, length)

    monkeypatch.setattr(type(c.blob_client), "download_range", watching)
    client.get(f"{_base()}/{prediction_id}/document")
    assert seen == [store.MAX_DOCUMENT_BYTES + 1]


def test_concurrent_reads_parse_one_at_a_time(pr_env, monkeypatch):
    client, c, line, _ = pr_env
    from occiplab_api.services import prediction_service

    prediction_id = _done_image(client, c)
    real = prediction_service.parse_prediction_document
    inside, peak, lock = [0], [0], threading.Lock()

    def slow(raw, expected):
        with lock:
            inside[0] += 1
            peak[0] = max(peak[0], inside[0])
        time.sleep(0.15)
        try:
            return real(raw, expected)
        finally:
            with lock:
                inside[0] -= 1

    monkeypatch.setattr(prediction_service, "parse_prediction_document", slow)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: client.get(f"{_base()}/{prediction_id}/document").status_code, range(4)))
    assert results == [200] * 4 and peak[0] == 1


def test_the_thirty_first_read_in_a_minute_is_429_across_document_picture_and_download(pr_env):
    client, c, line, _ = pr_env
    prediction_id = _done_image(client, c)
    urls = [f"{_base()}/{prediction_id}/document", f"{_base()}/{prediction_id}/picture",
            f"{_base()}/{prediction_id}/download?format=coco"]
    for i in range(30):
        assert client.get(urls[i % 3]).status_code == 200, i
    for url in urls:
        res = client.get(url)
        assert res.status_code == 429
    assert client.get(f"{_base()}/{prediction_id}").status_code == 200  # the poll is not a read of the document


# -- the picture -----------------------------------------------------------------------------------------------------


def test_a_completed_image_run_has_a_five_minute_inline_jpeg_link(pr_env, monkeypatch):
    client, c, line, _ = pr_env
    prediction_id = _done_image(client, c)
    calls = []
    original = type(c.blob_client).generate_download_sas

    def spy(self, container, key, expiry_seconds=None, **kwargs):
        calls.append((key, expiry_seconds, kwargs))
        return original(self, container, key, expiry_seconds, **kwargs)

    monkeypatch.setattr(type(c.blob_client), "generate_download_sas", spy)
    res = client.get(f"{_base()}/{prediction_id}/picture")
    assert res.status_code == 200 and res.headers["cache-control"] == "no-store"
    assert "rsct=image%2Fjpeg" in res.json()["url"] or "rsct=image/jpeg" in res.json()["url"]
    ((key, expiry, kwargs),) = calls
    assert key == keys.prediction_picture_key(JOB, prediction_id) and expiry == 300
    assert kwargs == {"content_disposition": 'inline; filename="picture.jpg"', "content_type": "image/jpeg"}


@pytest.mark.parametrize("data,content_type", [(b"<html>x</html>", "text/html"), (b"x" * (2 * 1024 * 1024 + 1), "image/jpeg"),
                                                (b"\xff\xd8jpeg", None), (b"\xff\xd8jpeg", "application/octet-stream")],
    ids=["html", "over-2-mib", "no-type", "octet-stream"])
def test_a_picture_of_another_type_or_over_two_mebibytes_gets_no_link(pr_env, data, content_type):
    client, c, line, _ = pr_env
    prediction_id = _start_image(client)
    _put_document(c, prediction_id)
    _put_picture(c, prediction_id, data, content_type)
    _finish(c, prediction_id)
    assert client.get(f"{_base()}/{prediction_id}/picture").status_code == 404


def test_a_video_run_a_missing_picture_and_the_uploaded_image_have_no_link(pr_env):
    client, c, line, _ = pr_env
    video = _done_video(client, c)
    assert client.get(f"{_base()}/{video}/picture").status_code == 404
    image = _start_image(client)
    _put_document(c, image)
    _finish(c, image)
    assert client.get(f"{_base()}/{image}/picture").status_code == 404


# -- the downloads ---------------------------------------------------------------------------------------------------


def test_the_downloads_hold_exactly_the_detections_at_or_above_the_threshold(pr_env):
    client, c, line, _ = pr_env
    prediction_id = _done_image(client, c)
    for confidence, expected in ((0.05, 3), (0.25, 2), (0.9, 1), (1.0, 0)):
        coco = client.get(f"{_base()}/{prediction_id}/download", params={"format": "coco", "confidence": confidence})
        assert coco.status_code == 200 and coco.headers["content-type"] == "application/json"
        assert coco.headers["content-disposition"] == f'attachment; filename="prediction-{prediction_id}.coco.json"'
        assert len(coco.json()["annotations"]) == expected
        assert all(a["score"] >= confidence for a in coco.json()["annotations"])
        yolo = client.get(f"{_base()}/{prediction_id}/download", params={"format": "yolo", "confidence": confidence})
        assert yolo.headers["content-type"] == "application/zip"
        assert yolo.headers["content-disposition"] == f'attachment; filename="prediction-{prediction_id}-yolo.zip"'
        with zipfile.ZipFile(io.BytesIO(yolo.content)) as archive:
            assert sorted(archive.namelist()) == ["classes.txt", "labels/000000.txt"]
            lines = [row for row in archive.read("labels/000000.txt").decode().splitlines() if row]
        assert len(lines) == expected
    default = client.get(f"{_base()}/{prediction_id}/download", params={"format": "coco"})
    assert len(default.json()["annotations"]) == 2  # 25 % unless asked otherwise


def test_a_video_download_has_a_file_for_every_predicted_frame(pr_env):
    client, c, line, _ = pr_env
    prediction_id = _done_video(client, c)
    res = client.get(f"{_base()}/{prediction_id}/download", params={"format": "yolo", "confidence": 0.5})
    with zipfile.ZipFile(io.BytesIO(res.content)) as archive:
        assert sorted(archive.namelist()) == ["classes.txt", "labels/000000.txt", "labels/000004.txt", "labels/000008.txt"]


@pytest.mark.parametrize("params", [{}, {"format": "gif"}, {"format": "COCO"}, {"format": "coco", "confidence": 0.04},
                                    {"format": "coco", "confidence": 1.01}, {"format": "coco", "confidence": "high"},
                                    {"format": "coco", "confidence": "nan"}])
def test_the_download_format_is_an_enum_and_the_confidence_is_bounded(pr_env, params):
    client, c, line, _ = pr_env
    prediction_id = _done_image(client, c)
    assert client.get(f"{_base()}/{prediction_id}/download", params=params).status_code == 422


def test_a_download_is_audited_with_ids_only(pr_env, caplog):
    import logging

    client, c, line, _ = pr_env
    prediction_id = _done_image(client, c)
    with caplog.at_level(logging.INFO, logger="occiplab.audit"):
        client.get(f"{_base()}/{prediction_id}/download", params={"format": "coco"})
    lines = [r.getMessage() for r in caplog.records if "model_prediction.downloaded" in r.getMessage()]
    assert len(lines) == 1 and prediction_id in lines[0] and "format=coco" in lines[0]


# -- the end of a run ------------------------------------------------------------------------------------------------


def test_the_uploaded_image_is_deleted_when_the_run_ends_and_the_user_is_told(pr_env):
    client, c, line, _ = pr_env
    prediction_id = _start_image(client)
    image = keys.prediction_image_key(JOB, prediction_id)
    container = c.settings.blob.training_container
    assert c.blob_client.get_properties(container, image) is not None
    _put_document(c, prediction_id)
    _put_picture(c, prediction_id)
    _finish(c, prediction_id)
    assert c.blob_client.get_properties(container, image) is None
    ours = _notified(c)
    assert [r["type"] for r in ours] == ["model-prediction.completed"]
    assert ours[0]["source"]["predictionId"] == prediction_id and ours[0]["source"]["runId"] == RUN


def test_a_failed_run_notifies_with_a_closed_text_and_deletes_the_picture(pr_env):
    client, c, line, _ = pr_env
    prediction_id = _start_image(client)
    _finish(c, prediction_id, error="The image could not be read.")
    container = c.settings.blob.training_container
    assert c.blob_client.get_properties(container, keys.prediction_image_key(JOB, prediction_id)) is None
    ours = _notified(c)
    assert [r["type"] for r in ours] == ["model-prediction.failed"] and ours[0]["body"] == "The image could not be read."


def test_a_completed_run_whose_document_cannot_be_read_notifies_as_failed(pr_env):
    client, c, line, _ = pr_env
    prediction_id = _start_image(client)
    _put_document(c, prediction_id, raw=b"{}")
    _finish(c, prediction_id)
    ours = _notified(c)
    assert [r["type"] for r in ours] == ["model-prediction.failed"] and ours[0]["body"] == "The result could not be read."


def test_a_run_that_ends_after_its_record_was_deleted_sweeps_its_folder_picture_and_marker(pr_env):
    client, c, line, _ = pr_env
    container = c.settings.blob.training_container
    prediction_id = _start_video(client)
    store.delete_record(c.blob_client, container, JOB, prediction_id)  # the record is gone; the marker and the run are not
    c.blob_client.upload_bytes(b"late", container, keys.prediction_document_key(JOB, prediction_id))
    c.blob_client.upload_bytes(b"late", container, keys.prediction_image_key(JOB, prediction_id))
    assert keys.prediction_source_key(JOB, JOB, prediction_id) in _blobs(c)
    _finish(c, prediction_id)
    assert _blobs(c) == []


def test_a_late_image_run_with_no_record_sweeps_too(pr_env):
    client, c, line, _ = pr_env
    container = c.settings.blob.training_container
    prediction_id = _start_image(client)
    store.delete_record(c.blob_client, container, JOB, prediction_id)
    c.blob_client.upload_bytes(b"late", container, keys.prediction_document_key(JOB, prediction_id))
    _finish(c, prediction_id)
    assert _blobs(c) == []


# -- deletion --------------------------------------------------------------------------------------------------------


def test_delete_removes_everything_of_a_finished_prediction_and_is_204(pr_env):
    client, c, line, _ = pr_env
    for make in (_done_image, _done_video):
        prediction_id = make(client, c)
        assert _blobs(c)
        res = client.delete(f"{_base()}/{prediction_id}")
        assert res.status_code == 204 and res.content == b""
        assert _blobs(c) == []
        assert client.get(f"{_base()}/{prediction_id}").status_code == 404
        assert client.delete(f"{_base()}/{prediction_id}").status_code == 404
        assert client.get(_base()).json()["items"] == []


def test_delete_stops_an_active_run_and_removes_it(pr_env, monkeypatch):
    from occiplab_api.services import prediction_service

    monkeypatch.setattr(prediction_service, "CANCEL_WAIT_SECONDS", 0.0)
    client, c, line, _ = pr_env
    prediction_id = _start_video(client)
    runs = c.services["runs"]
    asyncio.run(runs.claim_for_connector(JOB, prediction_id, connector_id="m1", pool_id="pool-1", machine_id="m1", runtime="training"))
    _put_document(c, prediction_id, source="video")
    assert client.delete(f"{_base()}/{prediction_id}").status_code == 204
    assert _dispatch(c, prediction_id).state is RunState.CANCELLED
    assert _blobs(c) == []


def test_a_delete_that_cannot_remove_a_file_is_503_and_the_result_stays_listed(pr_env, monkeypatch):
    client, c, line, _ = pr_env
    prediction_id = _done_image(client, c)

    def failing(*args, **kwargs):
        raise OSError("storage down")

    monkeypatch.setattr(store, "delete_prefix", failing)
    assert client.delete(f"{_base()}/{prediction_id}").status_code == 503
    monkeypatch.undo()
    assert len(client.get(_base()).json()["items"]) == 1
    assert client.delete(f"{_base()}/{prediction_id}").status_code == 204


def test_deleting_the_model_deletes_its_predictions_and_only_its_own(pr_env):
    client, c, line, _ = pr_env
    mine = _done_image(client, c)
    other = _done_video(client, c)
    # a prediction of the other model of the same job stays
    container = c.settings.blob.training_container
    store.write_record(c.blob_client, container, {
        "predictionId": "pr_" + "7" * 16, "jobId": JOB, "modelRunId": RUN_B, "userId": USER_ID_BASE, "source": "image",
        "task": "detect", "classes": CLASSES,
        "model": {"baseModel": "yolo26n", "family": "ultralytics.detect", "imageSize": 640, "weightsSha256": "a" * 64},
        "placement": "machine", "weightsOrigin": "machine", "createdAt": "2026-11-14T00:00:00+00:00",
    })
    asyncio.run(c.services["training"].delete_runs_for_job(JOB))
    assert _blobs(c) == [keys.prediction_record_key(JOB, "pr_" + "7" * 16)]
    assert mine and other


def test_deleting_the_job_removes_what_was_run_on_its_video_and_with_nothing_kept_everything(pr_env):
    client, c, line, _ = pr_env
    on_video = _done_video(client, c)
    on_image = _done_image(client, c)
    # the job's published data is kept by default, and the model with it: its image results stay, what was run on the deleted video goes
    res = client.delete(f"/api/v1/jobs/{JOB}")
    assert res.status_code == 200, res.text
    names = _blobs(c)
    assert [n for n in names if on_video in n] == [] and not [n for n in names if "prediction-sources" in n]
    assert any(on_image in n for n in names)


def test_deleting_the_job_with_nothing_kept_leaves_nothing_under_the_prediction_prefixes(pr_env):
    client, c, line, _ = pr_env
    _done_video(client, c)
    _done_image(client, c)
    live = _start_image(client)
    assert _blobs(c)
    res = client.delete(f"/api/v1/jobs/{JOB}", params={"keepPublished": "false"})
    assert res.status_code == 200, res.text
    assert _blobs(c) == []
    assert _dispatch(c, live).state in (RunState.CANCELLED, RunState.CANCELLING, RunState.QUEUED)


def test_deleting_the_video_stops_and_removes_the_runs_on_it_and_not_the_images(pr_env, monkeypatch):
    from occiplab_api.services import prediction_service

    monkeypatch.setattr(prediction_service, "CANCEL_WAIT_SECONDS", 0.0)
    client, c, line, _ = pr_env
    on_video = _done_video(client, c)
    on_image = _done_image(client, c)
    active = _start_video(client)
    from occiplab_api.storage import entities

    c.video_repo.upsert(entities.video_to_entity("clip.mp4", size_bytes=5, width=64, height=48, fps=10.0, frame_count=3,
                                                 uploaded_at="2026-11-14T00:00:00+00:00", job_ids=[JOB], job_id=JOB))
    res = client.delete(f"/api/v1/jobs/{JOB}/video")
    assert res.status_code == 204, res.text
    assert _dispatch(c, active).state in (RunState.CANCELLED, RunState.CANCELLING)
    names = _blobs(c)
    assert not [n for n in names if "prediction-sources" in n]
    assert [n for n in names if on_video in n or active in n] == []
    assert any(on_image in n for n in names)


def test_replacing_the_video_removes_the_runs_on_the_old_one(pr_env, monkeypatch):
    from occiplab_api.services import prediction_service
    from occiplab_api.storage import entities

    monkeypatch.setattr(prediction_service, "CANCEL_WAIT_SECONDS", 0.0)
    client, c, line, _ = pr_env
    done = _done_video(client, c)
    image = _done_image(client, c)
    video_container = c.settings.blob.video_container
    c.blob_client.upload_bytes(b"newer", video_container, keys.video_key(JOB, "new.mp4"))
    c.video_repo.upsert(entities.video_to_entity("new.mp4", size_bytes=5, width=64, height=48, fps=10.0, frame_count=3,
                                                 uploaded_at="2026-11-14T00:00:00+00:00", job_ids=[JOB], job_id=JOB))
    runs = c.services["runs"]
    asyncio.run(runs.start_run(JOB, JobKind.MEDIA_PROBE, USER_ID_BASE, {}, attempt_id="probe-new"))

    async def finish():
        await runs.claim(JOB, "probe-new", "w", 1)
        await runs.heartbeat(JOB, "probe-new", "w")
        await runs.complete(JOB, "probe-new", "w", {"video_id": "new.mp4"})

    asyncio.run(finish())
    assert c.services["job"].get_live(JOB).video_file == "new.mp4"
    names = _blobs(c)
    assert [n for n in names if done in n] == [] and any(image in n for n in names)
    assert not [n for n in names if "prediction-sources" in n]


def test_a_read_that_finds_another_video_is_404(pr_env):
    client, c, line, _ = pr_env
    prediction_id = _done_video(client, c)
    job = c.services["job"].get_live(JOB)
    job.video_file = "other.mp4"
    asyncio.run(c.services["job"].persist(job))
    for path in ("", "/document", "/download?format=coco"):
        assert client.get(f"{_base()}/{prediction_id}{path}").status_code == 404, path


def _change(c, what):
    """Make the model or the source video change, through the real services, as a delete racing a start would."""
    if what == "model gone":
        c.services["training"]._runs.pop(RUN, None)
        c.run_repo._rows.pop((JOB, RUN), None)
    elif what == "job gone":
        asyncio.run(c.services["job"].delete_job(JOB))
    elif what == "video changed":
        job = c.services["job"].get_live(JOB)
        job.video_file = "other.mp4"
        asyncio.run(c.services["job"].persist(job))
    elif what == "video replaced in place":
        c.blob_client.upload_bytes(b"a different video", c.settings.blob.video_container, keys.video_key(JOB, "clip.mp4"))


CHANGES = ["model gone", "job gone", "video changed", "video replaced in place"]


@pytest.mark.parametrize("what", CHANGES)
def test_a_change_between_the_record_and_the_queueing_leaves_no_record_and_no_queued_run(pr_env, monkeypatch, what):
    client, c, line, _ = pr_env
    original = store.write_marker

    def marker_then_change(*args, **kwargs):
        original(*args, **kwargs)
        _change(c, what)

    monkeypatch.setattr(store, "write_marker", marker_then_change)
    assert _video(client).status_code == 404
    assert not line.rows and _blobs(c) == []


@pytest.mark.parametrize("what", CHANGES)
def test_a_change_after_the_run_is_queued_stops_the_run_and_leaves_nothing(pr_env, monkeypatch, what):
    from occiplab_api.dispatch.service import RunService

    client, c, line, _ = pr_env
    original = RunService.start_run

    async def queue_then_change(self, *args, **kwargs):
        run = await original(self, *args, **kwargs)
        await asyncio.to_thread(_change, c, what)
        return run

    monkeypatch.setattr(RunService, "start_run", queue_then_change)
    assert _video(client).status_code == 404
    assert _blobs(c) == []
    (prediction_id,) = line.rows
    assert _dispatch(c, prediction_id).state is RunState.CANCELLED


def test_a_model_change_between_the_record_and_the_queueing_also_undoes_an_image_start(pr_env, monkeypatch):
    client, c, line, _ = pr_env
    original = store.write_image

    def image_then_change(*args, **kwargs):
        original(*args, **kwargs)
        _change(c, "model gone")

    monkeypatch.setattr(store, "write_image", image_then_change)
    assert _image(client).status_code == 404
    assert not line.rows and _blobs(c) == []


def test_an_error_reading_the_model_or_the_job_after_the_record_undoes_the_start(pr_env, monkeypatch):
    client, c, line, _ = pr_env

    async def broken(*args, **kwargs):
        raise OSError("table down")

    original = store.write_marker

    def marker_then_break(*args, **kwargs):
        original(*args, **kwargs)
        monkeypatch.setattr(c.services["job"], "get_job", broken)

    monkeypatch.setattr(store, "write_marker", marker_then_break)
    assert _video(client).status_code == 404
    assert not line.rows and _blobs(c) == []


def test_a_video_replaced_under_the_same_name_reads_as_another_video(pr_env):
    client, c, line, _ = pr_env
    prediction_id = _done_video(client, c)
    assert client.get(f"{_base()}/{prediction_id}").status_code == 200
    c.blob_client.upload_bytes(b"a different video", c.settings.blob.video_container, keys.video_key(JOB, "clip.mp4"))
    assert client.get(f"{_base()}/{prediction_id}").status_code == 404


def test_a_replacement_is_refused_when_the_results_on_the_old_video_cannot_be_removed(pr_env, monkeypatch):
    from occiplab_api.services import prediction_service
    from occiplab_api.storage import entities

    monkeypatch.setattr(prediction_service, "CANCEL_WAIT_SECONDS", 0.0)
    client, c, line, _ = pr_env
    done = _done_video(client, c)
    c.blob_client.upload_bytes(b"newer", c.settings.blob.video_container, keys.video_key(JOB, "new.mp4"))
    c.video_repo.upsert(entities.video_to_entity("new.mp4", size_bytes=5, width=64, height=48, fps=10.0, frame_count=3,
                                                 uploaded_at="2026-11-14T00:00:00+00:00", job_ids=[JOB], job_id=JOB))
    monkeypatch.setattr(store, "delete_prefix", lambda *a, **k: (_ for _ in ()).throw(OSError("storage down")))
    runs = c.services["runs"]
    asyncio.run(runs.start_run(JOB, JobKind.MEDIA_PROBE, USER_ID_BASE, {}, attempt_id="probe-new"))

    async def finish():
        await runs.claim(JOB, "probe-new", "w", 1)
        await runs.heartbeat(JOB, "probe-new", "w")
        await runs.complete(JOB, "probe-new", "w", {"video_id": "new.mp4"})

    asyncio.run(finish())
    assert c.services["job"].get_live(JOB).video_file == "clip.mp4"  # the job kept its video
    assert any(done in n for n in _blobs(c))


def test_a_model_deleted_while_a_start_was_between_its_record_and_the_sweep_leaves_no_record(pr_env):
    client, c, line, _ = pr_env
    # the late record: written after the first sweep listed, before the model row went
    original = c.services["training"]._training_repo.delete_run

    def delete_run_then_late_record(run_id):
        original(run_id)
        store.write_record(c.blob_client, c.settings.blob.training_container, {
            "predictionId": "pr_" + "9" * 16, "jobId": JOB, "modelRunId": RUN, "userId": USER_ID_BASE, "source": "image",
            "task": "detect", "classes": CLASSES,
            "model": {"baseModel": "yolo26n", "family": "ultralytics.detect", "imageSize": 640, "weightsSha256": "a" * 64},
            "placement": "machine", "weightsOrigin": "machine", "createdAt": "2026-11-14T00:00:00+00:00",
        })

    c.services["training"]._training_repo.delete_run = delete_run_then_late_record
    asyncio.run(c.services["training"].delete_runs_for_job(JOB))
    assert _blobs(c) == []


# -- bounded work ----------------------------------------------------------------------------------------------------


def test_only_one_image_body_per_user_and_a_few_in_the_process_are_read_at_once(pr_env):
    client, c, line, _ = pr_env
    from occiplab_api.services.prediction_service import MAX_BODIES_TOTAL, service_for

    service = service_for(c)

    async def go():
        async with service.reading_image(1):
            with pytest.raises(Exception) as caught:
                async with service.reading_image(1):
                    pass
            assert caught.value.status_code == 429
            for user in range(2, MAX_BODIES_TOTAL + 1):
                await service.reading_image(user).__aenter__()
            with pytest.raises(Exception) as caught:
                async with service.reading_image(99):
                    pass
            assert caught.value.status_code == 429
        assert service._bodies_total == MAX_BODIES_TOTAL - 1

    asyncio.run(go())
    service._bodies.clear()
    service._bodies_total = 0


def test_a_slot_is_released_when_the_read_fails_and_many_concurrent_uploads_leave_none_held(pr_env):
    client, c, line, _ = pr_env
    from occiplab_api.services.prediction_service import service_for

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: _image(client).status_code, range(8)))
    assert results.count(202) == 1 and set(results) <= {202, 409, 429}
    service = service_for(c)
    assert service._bodies == {} and service._bodies_total == 0
    assert client.post(f"{_base()}/image", content=b"GIF89a" + b"x" * 40).status_code in (409, 415)
    assert service._bodies == {} and service._bodies_total == 0


def test_a_cancelled_request_does_not_free_the_parse_limit_while_its_parse_runs(pr_env, monkeypatch):
    client, c, line, _ = pr_env
    from occiplab_api.services import prediction_service
    from occiplab_api.services.prediction_service import service_for

    prediction_id = _done_image(client, c)
    service = service_for(c)
    real = prediction_service.parse_prediction_document
    started, release = threading.Event(), threading.Event()
    inside, peak, lock = [0], [0], threading.Lock()

    def slow(raw, expected):
        with lock:
            inside[0] += 1
            peak[0] = max(peak[0], inside[0])
        started.set()
        release.wait(5)
        try:
            return real(raw, expected)
        finally:
            with lock:
                inside[0] -= 1

    monkeypatch.setattr(prediction_service, "parse_prediction_document", slow)
    record = store.read_record(c.blob_client, c.settings.blob.training_container, JOB, prediction_id)

    async def go():
        first = asyncio.create_task(service._built(record, lambda d: True))
        await asyncio.to_thread(started.wait, 5)
        first.cancel()  # the request is gone; its thread is still parsing
        with pytest.raises(asyncio.CancelledError):
            await first
        second = asyncio.create_task(service._built(record, lambda d: True))
        await asyncio.sleep(0.2)
        assert not second.done() and peak[0] == 1  # the second waits for the first thread, not for the cancelled request
        release.set()
        assert await second is True

    asyncio.run(go())
    assert peak[0] == 1


def test_a_start_that_fails_to_queue_takes_its_files_back(pr_env, monkeypatch):
    from occiplab_api.dispatch.service import RunService

    client, c, line, _ = pr_env

    async def broken(self, *args, **kwargs):
        raise OSError("table down")

    monkeypatch.setattr(RunService, "start_run", broken)
    assert _video(client).status_code == 500
    assert _blobs(c) == []
    assert _image(client).status_code == 500
    assert _blobs(c) == [] and not line.rows


def test_a_run_whose_record_was_deleted_is_not_handed_to_a_machine(pr_env):
    client, c, line, _ = pr_env
    from occiplab_api.services.prediction_service import service_for

    prediction_id = _start_video(client)
    run = _dispatch(c, prediction_id)
    service = service_for(c)
    assert asyncio.run(service.claim_allowed(run)) is True
    store.delete_record(c.blob_client, c.settings.blob.training_container, JOB, prediction_id)
    assert asyncio.run(service.claim_allowed(run)) is False
    # the model now belongs to a job another user owns
    asyncio.run(c.services["runs"].request_cancel(JOB, run.attempt_id, force=True))
    prediction_id = _start_image(client)
    asyncio.run(c.services["training"]._update_run(RUN, annotationJobId="job-elsewhere"))
    _foreign_job(c, "job-elsewhere")
    assert asyncio.run(service.claim_allowed(_dispatch(c, prediction_id))) is False


# -- shared placement ------------------------------------------------------------------------------------------------


def test_placement_rules_live_in_one_module_used_by_both_services():
    import inspect

    from occiplab_api.services import evaluation_service, machine_model_runs, prediction_service

    for module in (evaluation_service, prediction_service):
        source = inspect.getsource(module)
        assert "machine_model_runs" in source or "machine_runs" in source
        assert "trained.on_machine" not in source and "list_machines" not in source
    assert inspect.getsource(machine_model_runs).count("trained.on_machine") == 1


def test_the_minimum_bundle_is_after_the_published_one_so_the_kind_is_not_offered_early():
    from occiplab_api.compute import workloads
    from occiplab_api.compute.service import version_below

    assert workloads.KIND_MIN_BUNDLE[JobKind.MODEL_PREDICT] == ("training", workloads.MODEL_PREDICT_MIN_TRAINING_BUNDLE)
    assert workloads.MODEL_PREDICT_MIN_TRAINING_BUNDLE == "0.13.0"
    assert version_below("0.12.3", workloads.MODEL_PREDICT_MIN_TRAINING_BUNDLE)


def test_only_windows_machines_are_offered_the_kind():
    from occiplab_api.compute.models import ConnectorRecord
    from occiplab_api.compute.service import ComputeService

    service = ComputeService.__new__(ComputeService)
    record = ConnectorRecord(connector_id="c1", pool_id="p1", user_id=1, os="linux")
    record.allowed_kinds = ["training.run", "model.predict"]
    assert "model.predict" not in service.allowed_kinds_for(record)


def test_the_activity_shows_a_prediction_with_closed_reasons_only():
    from occiplab_api.activity import run_view

    run = RunRecord(job_id=JOB, attempt_id="pr_" + "1" * 16, kind=JobKind.MODEL_PREDICT, user_id=USER_ID_BASE, state=RunState.FAILED,
                    placement_type="machine", pool_id="p", error="Traceback: C:\\secret", stage="mystery")
    view = run_view(run)
    assert view["kind"] == "prediction" and view["error"] == "The model could not be run." and view["stage"] is None


def test_many_concurrent_reads_do_not_exhaust_the_shared_thread_pool(pr_env, monkeypatch):
    client, c, line, _ = pr_env
    from occiplab_api.services import prediction_service
    from occiplab_api.services.prediction_service import service_for

    prediction_id = _done_image(client, c)
    service = service_for(c)
    real = prediction_service.parse_prediction_document

    def slow(raw, expected):
        time.sleep(0.02)
        return real(raw, expected)

    monkeypatch.setattr(prediction_service, "parse_prediction_document", slow)
    record = store.read_record(c.blob_client, c.settings.blob.training_container, JOB, prediction_id)

    async def go():
        waiting = [asyncio.create_task(service._built(record, lambda d: True)) for _ in range(150)]
        await asyncio.sleep(0.1)
        started = time.monotonic()
        assert await asyncio.wait_for(asyncio.to_thread(lambda: 1), 2) == 1  # the default pool is still free for other I/O
        assert time.monotonic() - started < 1.0
        assert not all(t.done() for t in waiting)
        for task in waiting:
            task.cancel()
        await asyncio.gather(*waiting, return_exceptions=True)

    asyncio.run(go())


def test_an_image_that_does_not_arrive_in_time_is_408_and_frees_its_slot(pr_env, monkeypatch):
    client, c, line, _ = pr_env
    from occiplab_api.services import prediction_service
    from occiplab_api.services.prediction_service import service_for

    monkeypatch.setattr(prediction_service, "IMAGE_READ_SECONDS", 0.3)

    from occiplab_api.api.v1 import training

    real = training._read_image

    async def stalled(request):  # the test client hands over a whole body at once, so a stalled upload is made here
        await asyncio.sleep(5)
        return await real(request)

    monkeypatch.setattr(training, "_read_image", stalled)
    res = client.post(f"{_base()}/image", content=JPEG)
    assert res.status_code == 408
    monkeypatch.setattr(training, "_read_image", real)
    service = service_for(c)
    assert service._bodies == {} and service._bodies_total == 0
    assert not line.rows and _blobs(c) == []
    assert _image(client).status_code == 202  # the user can upload again at once
