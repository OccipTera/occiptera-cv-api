"""The dataset-addressed routes and the model page: listing, renaming, versions, outputs, training and ownership.

Covers ``/api/v1/datasets`` and ``/api/v1/models/{run_id}`` (docs/design/published-datasets). The job's own dataset,
deleting a job with its data kept, and dataset ownership on get/patch/versions are already pinned by
``test_dataset_lifecycle.py``; this file does not repeat them.
"""

from __future__ import annotations

import asyncio

from cvf_core.blob import keys
from occiplab_api.tests.test_versions_api import (  # noqa: F401  (env is a fixture)
    JOB,
    _publish,
    _wait_ready,
    env,
)


def _ready(client, **body):
    return _wait_ready(client, _publish(client, **body).json()["versionId"])


def _with_video(container):
    """Training needs the source video in blob storage; the env fixture does not upload it."""
    container.blob_client.upload_bytes(b"video-bytes", container.settings.blob.video_container, keys.video_key(JOB, "clip.mp4"))


def test_the_dataset_listing_shows_every_field_and_orders_newest_first(env):
    client, _ = env
    first = _ready(client)
    second = _ready(client, target={"newDataset": "second"})

    items = client.get("/api/v1/datasets").json()["items"]
    assert [d["datasetId"] for d in items] == [second["datasetId"], first["datasetId"]]  # newer first

    for item in items:
        for key in (
            "datasetId", "name", "versionCount", "newestVersion", "frameCount",
            "classCounts", "outputsCount", "sourceVideo", "jobName", "jobDeleted",
        ):
            assert key in item, key
        assert item["newestVersion"]["number"] == 1 and item["newestVersion"]["state"] == "ready"
        assert item["frameCount"] == 3 and item["classCounts"] == {"0": 3}
        assert item["outputsCount"] == 0 and item["sourceVideo"] == "clip.mp4" and item["jobDeleted"] is False
        assert item["jobName"] == "clip"  # made from the video's file name

    assert items[0]["name"] == "second" and items[0]["versionCount"] == 1
    assert items[1]["name"] == "clip" and items[1]["versionCount"] == 1


def test_renaming_a_dataset_trims_the_name_and_rejects_blank_or_unknown_fields(env):
    client, _ = env
    dataset_id = _ready(client)["datasetId"]

    renamed = client.patch(f"/api/v1/datasets/{dataset_id}", json={"name": "  New name  "})
    assert renamed.status_code == 200 and renamed.json()["name"] == "New name"
    assert client.get(f"/api/v1/datasets/{dataset_id}").json()["name"] == "New name"

    assert client.patch(f"/api/v1/datasets/{dataset_id}", json={"name": ""}).status_code == 422
    assert client.patch(f"/api/v1/datasets/{dataset_id}", json={"name": "   "}).status_code == 422
    assert client.patch(f"/api/v1/datasets/{dataset_id}", json={"name": "ok", "other": 1}).status_code == 422


def test_a_datasets_versions_list_newest_first_and_an_unknown_version_is_a_404(env):
    client, _ = env
    first = _ready(client)
    second = _ready(client)
    dataset_id = first["datasetId"]

    listing = client.get(f"/api/v1/datasets/{dataset_id}/versions").json()["items"]
    assert [v["versionId"] for v in listing] == [second["versionId"], first["versionId"]]

    one = client.get(f"/api/v1/datasets/{dataset_id}/versions/{second['versionId']}")
    assert one.status_code == 200 and one.json()["versionId"] == second["versionId"]

    missing = client.get(f"/api/v1/datasets/{dataset_id}/versions/dsv_missing")
    assert missing.status_code == 404 and missing.json()["code"] == "version.not_found"


def test_the_dataset_outputs_match_the_job_addressed_outputs(env):
    client, container = env
    version = _ready(client)
    vid = version["versionId"]

    asyncio.run(container.services["training"]._update_run(
        "train-out", status="COMPLETED", annotationJobId=JOB, versionId=vid, modelId="yolov8n",
        modelPath="blob://x/best.pt", startedAt="2026-11-19T10:00:00+00:00",
    ))
    started = client.post(f"/api/v1/jobs/{JOB}/versions/{vid}/exports", json={"format": "yolo"})
    assert started.status_code == 202

    dataset_outputs = client.get(f"/api/v1/datasets/{version['datasetId']}/versions/{vid}/outputs").json()["items"]
    job_outputs = client.get(f"/api/v1/jobs/{JOB}/versions/{vid}/outputs").json()["items"]
    # An export may be picked up by a worker between the two reads, so its state is not compared, only what each output is.
    key = lambda o: (o["outputId"], o["tool"], o["versionId"])  # noqa: E731
    assert [key(o) for o in dataset_outputs] == [key(o) for o in job_outputs]
    assert {o["tool"] for o in dataset_outputs} == {"train", "export"}


def test_deleting_a_version_is_204_when_unused_and_409_when_a_run_uses_it(env):
    client, container = env
    version = _ready(client)
    vid = version["versionId"]
    base = f"/api/v1/datasets/{version['datasetId']}/versions/{vid}"

    asyncio.run(container.services["training"]._update_run(
        "train-use", status="COMPLETED", annotationJobId=JOB, versionId=vid, modelId="yolov8n",
        startedAt="2026-11-19T10:00:00+00:00",
    ))
    busy = client.delete(base)
    assert busy.status_code == 409 and busy.json()["code"] == "version.in_use"

    fresh = _ready(client)
    assert client.delete(f"/api/v1/datasets/{fresh['datasetId']}/versions/{fresh['versionId']}").status_code == 204


def test_starting_training_on_a_version_returns_202_and_points_at_the_model_page(env):
    client, container = env
    _with_video(container)
    version = _ready(client)
    started = client.post(
        f"/api/v1/datasets/{version['datasetId']}/versions/{version['versionId']}/training-runs",
        json={"modelId": "yolov8n"},
    )
    assert started.status_code == 202, started.text
    assert started.json()["runId"]
    assert started.headers["location"].endswith(f"/api/v1/models/{started.json()['runId']}")


def test_the_model_page_shows_what_a_run_trained_on_and_its_score(env):
    client, container = env
    version = _ready(client)
    training = container.services["training"]
    asyncio.run(training._update_run(
        "train-ok", status="COMPLETED", annotationJobId=JOB, versionId=version["versionId"], modelId="yolov8n",
        modelPath="blob://x/best.pt", finalMetrics={"map50": 0.9},
        startedAt="2026-11-19T10:00:00+00:00", finishedAt="2026-11-19T10:30:00+00:00",
    ))
    asyncio.run(training._update_run(
        "train-bad", status="FAILED", annotationJobId=JOB, versionId=version["versionId"], modelId="yolov8n",
        startedAt="2026-11-19T11:00:00+00:00",
    ))

    model = client.get("/api/v1/models/train-ok")
    assert model.status_code == 200
    body = model.json()
    assert body["runId"] == "train-ok"
    assert body["datasetId"] == version["datasetId"] and body["datasetName"] == "clip"
    assert body["versionId"] == version["versionId"] and body["versionNumber"] == 1
    assert body["status"] == "COMPLETED" and body["hasWeights"] is True
    assert body["settings"]["modelId"] == "yolov8n"
    assert body["finalMetrics"] == {"map50": 0.9}

    failed = client.get("/api/v1/models/train-bad").json()
    assert failed["status"] == "FAILED" and failed["hasWeights"] is False


def test_another_users_dataset_and_run_are_a_404(env):
    from occiplab_api.auth.service import USER_ID_BASE

    client, container = env

    # A dataset owned by another user is a 404 on every route that addresses it.
    stolen = asyncio.run(container.services["datasets"].create(USER_ID_BASE + 7, "theirs", []))
    base = f"/api/v1/datasets/{stolen['datasetId']}"
    assert client.get(base).status_code == 404
    assert client.patch(base, json={"name": "mine now"}).status_code == 404
    assert client.get(f"{base}/versions").status_code == 404
    assert client.get(f"{base}/versions/dsv_x/outputs").status_code == 404
    assert client.post(f"{base}/versions/dsv_x/training-runs", json={"modelId": "yolov8n"}).status_code == 404
    assert client.post(f"{base}/versions/dsv_x/exports", json={"format": "yolo"}).status_code == 404
    assert client.delete(f"{base}/versions/dsv_x").status_code == 404

    # A run whose job is named only by another user's dataset is invisible to us: the job is gone
    # and no dataset of ours names it, so ownership falls back to the (foreign) dataset's owner.
    foreign = asyncio.run(container.services["datasets"].create(USER_ID_BASE + 7, "foreign", ["job-elsewhere"]))
    asyncio.run(container.services["training"]._update_run(
        "train-theirs", status="COMPLETED", annotationJobId="job-elsewhere", versionId="dsv_x", modelId="yolov8n",
        startedAt="2026-11-19T12:00:00+00:00",
    ))
    res = client.get("/api/v1/models/train-theirs")
    assert res.status_code == 404 and res.json()["code"] == "run.not_found"
    assert foreign["datasetId"]


def test_a_version_of_another_dataset_is_a_404_on_this_datasets_routes(env):
    client, _ = env
    first = _ready(client)
    other = _ready(client, target={"newDataset": "other"})
    assert other["datasetId"] != first["datasetId"]

    res = client.get(f"/api/v1/datasets/{first['datasetId']}/versions/{other['versionId']}/outputs")
    assert res.status_code == 404 and res.json()["code"] == "version.not_found"


def test_the_dataset_carries_the_name_of_its_job(env):
    client, _ = env
    dataset_id = _ready(client)["datasetId"]
    assert client.patch(f"/api/v1/jobs/{JOB}", json={"name": "Night shift"},
                        headers={"If-Match": client.get(f"/api/v1/jobs/{JOB}").headers["ETag"]}).status_code == 200
    assert client.get(f"/api/v1/datasets/{dataset_id}").json()["jobName"] == "Night shift"
    assert client.get("/api/v1/datasets").json()["items"][0]["jobName"] == "Night shift"


def test_class_colours_come_live_from_the_job_on_the_dataset_and_version_views(env):
    client, container = env
    version = _ready(client)
    ds, vid = version["datasetId"], version["versionId"]

    assert client.get(f"/api/v1/datasets/{ds}").json()["classColors"] == {"0": "#111111"}
    assert client.get("/api/v1/datasets").json()["items"][0]["classColors"] == {"0": "#111111"}
    assert client.get(f"/api/v1/datasets/{ds}/versions/{vid}").json()["classColors"] == {"0": "#111111"}
    assert client.get(f"/api/v1/jobs/{JOB}/versions/{vid}").json()["classColors"] == {"0": "#111111"}


def test_a_class_without_a_colour_or_a_deleted_job_gives_no_entry(env):
    client, container = env
    version = _ready(client)
    ds, vid = version["datasetId"], version["versionId"]

    from occiplab_api.storage import entities  # noqa: PLC0415
    container.class_repo.upsert(entities.class_to_entity(JOB, {"id": "0", "name": "car", "color": ""}))
    assert client.get(f"/api/v1/datasets/{ds}").json()["classColors"] == {}

    container.class_repo.delete(JOB, "0")
    assert client.get(f"/api/v1/jobs/{JOB}/versions/{vid}").json()["classColors"] == {}
