"""Datasets as records: the job's own dataset, deleting a job with its published data kept (or not), and ownership by dataset."""

from __future__ import annotations

from cvf_core.blob import keys
from occiplab_api.tests.test_versions_api import (  # noqa: F401  (env is a fixture)
    JOB,
    _publish,
    _wait_ready,
    env,
)


def _published(client, container):
    container.blob_client.upload_bytes(b"video-bytes", container.settings.blob.video_container, keys.video_key(JOB, "clip.mp4"))
    started = _publish(client).json()
    version = _wait_ready(client, started["versionId"])
    assert version["state"] == "ready"
    return version


def test_the_first_publish_names_the_dataset_after_the_video_and_later_ones_add_versions(env):
    client, container = env
    first = _wait_ready(client, _publish(client).json()["versionId"])
    second = _wait_ready(client, _publish(client).json()["versionId"])
    assert (first["number"], second["number"]) == (1, 2) and first["datasetId"] == second["datasetId"]
    dataset = client.get(f"/api/v1/datasets/{first['datasetId']}").json()
    assert dataset["name"] == "clip" and dataset["versionCount"] == 2 and dataset["sourceJobIds"] == [JOB]
    assert dataset["jobDeleted"] is False and dataset["newestVersion"]["number"] == 2


def test_a_new_dataset_target_starts_its_own_numbering(env):
    client, _ = env
    first = _wait_ready(client, _publish(client).json()["versionId"])
    other = _wait_ready(client, _publish(client, target={"newDataset": "Second"}).json()["versionId"])
    assert other["number"] == 1 and other["datasetId"] != first["datasetId"]
    # The job's dataset is now the one that lists it first, and a named foreign dataset is refused.
    assert _publish(client, target={"dataset": "ds_unknown"}).status_code == 400


def test_deleting_a_job_keeps_its_datasets_and_models_and_training_still_starts(env):
    client, container = env
    version = _published_version(client, container)
    dataset_id = version["datasetId"]
    assert client.delete(f"/api/v1/jobs/{JOB}").status_code == 200

    dataset = client.get(f"/api/v1/datasets/{dataset_id}").json()
    assert dataset["jobDeleted"] is True and dataset["versionCount"] == 1 and dataset["sourceVideo"] is None
    listed = client.get(f"/api/v1/datasets/{dataset_id}/versions").json()["items"]
    assert listed[0]["versionId"] == version["versionId"]
    kept = container.blob_client.exists(container.settings.blob.dataset_version_container, f"{JOB}/source/clip.mp4")
    assert kept, "the source video is copied next to the versions"
    started = client.post(
        f"/api/v1/datasets/{dataset_id}/versions/{version['versionId']}/training-runs", json={"modelId": "yolov8n"},
    )
    assert started.status_code == 202, started.text
    run_id = started.json()["runId"]
    assert client.get(f"/api/v1/training-runs/{run_id}").status_code == 200
    assert client.post(f"/api/v1/datasets/{dataset_id}/versions/{version['versionId']}/exports", json={"format": "yolo"}).status_code == 202


def test_deleting_a_job_keeps_the_source_video_but_not_the_playback_copy(env):
    client, container = env
    _published(client, container)
    container.blob_client.upload_bytes(
        b"copy-bytes", container.settings.blob.video_container, keys.playback_copy_key(JOB, "clip.mp4"))
    assert client.delete(f"/api/v1/jobs/{JOB}").status_code == 200
    kept = container.blob_client.exists(container.settings.blob.dataset_version_container, f"{JOB}/source/clip.mp4")
    assert kept, "the source video is copied next to the versions"
    assert not container.blob_client.exists(
        container.settings.blob.video_container, keys.playback_copy_key(JOB, "clip.mp4"))


def test_deleting_a_job_without_keeping_removes_its_datasets(env):
    client, container = env
    version = _published_version(client, container)
    assert client.delete(f"/api/v1/jobs/{JOB}", params={"keepPublished": "false"}).status_code == 200
    assert client.get(f"/api/v1/datasets/{version['datasetId']}").status_code == 404
    assert client.get("/api/v1/datasets").json() == {"items": []}


def test_a_dataset_belongs_to_its_owner_only(env):
    from occiplab_api.auth.service import USER_ID_BASE

    client, container = env
    version = _published_version(client, container)
    dataset = container.services["datasets"]
    import asyncio

    stolen = asyncio.run(dataset.create(USER_ID_BASE + 7, "theirs", []))
    base = f"/api/v1/datasets/{stolen['datasetId']}"
    assert client.get(base).status_code == 404
    assert client.patch(base, json={"name": "mine now"}).status_code == 404
    assert client.get(f"{base}/versions").status_code == 404
    assert client.get("/api/v1/datasets").json()["items"][0]["datasetId"] == version["datasetId"]


def _published_version(client, container):
    return _published(client, container)
