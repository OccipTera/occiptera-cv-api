"""Tests for Blob-backed dataset listing, tree, and bounded previews."""

import json

import pytest
from fastapi.testclient import TestClient


def _seed_job(container, job_id, **kwargs):
    """Seed a job row directly into the fake job repository."""
    from foundry_api.models import TrackingJob, TrackingJobStatus
    from foundry_api.storage import entities

    defaults = dict(
        job_id=job_id,
        video_file="v.mp4",
        output_dir=f"/opt/uploads/tracking/{job_id}",
        objects=[],
        status=TrackingJobStatus.COMPLETED,
        progress=0.0,
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )
    defaults.update(kwargs)
    job = TrackingJob(**defaults)
    container.job_repo.upsert(entities.job_to_entity(job))
    return job


@pytest.fixture()
def client_and_jobs(fake_container, tmp_path):
    """Build a temp uploads tree and a TestClient wired to it."""
    upload_root = tmp_path / "uploads"
    tracking = upload_root / "tracking"

    # Job A: completed in memory AND on disk.
    job_a = tracking / "job-a"
    (job_a / "masks").mkdir(parents=True)
    (job_a / "labels").mkdir()
    (job_a / "previews").mkdir()
    (job_a / "masks" / "000000_obj1.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    (job_a / "masks" / "000001_obj1.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    (job_a / "labels" / "000000.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    (job_a / "labels" / "000001.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    (job_a / "previews" / "000000.jpg").write_bytes(b"\xff\xd8\xff fake-jpeg")
    (job_a / "objects.json").write_text(
        json.dumps([{"object_id": 1, "class_id": 0, "start_frame": 0, "end_frame": 1}])
    )
    (job_a / "annotations.xml").write_text("<annotation>...</annotation>")
    # A real file whose extension is not in the preview allowlist.
    (job_a / "labels" / "secret.bin").write_bytes(b"\x00\x01binary")
    fake_container.staging.publish_directory(
        fake_container.settings.blob.dataset_container, "job-a/", job_a
    )

    # Job B: another completed job with a dataset in Blob.
    job_b = tracking / "job-b"
    (job_b / "masks").mkdir(parents=True)
    (job_b / "labels").mkdir()
    (job_b / "masks" / "000000_obj2.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    (job_b / "labels" / "000000.txt").write_text("1 0.1 0.1 0.1 0.1\n")
    fake_container.staging.publish_directory(
        fake_container.settings.blob.dataset_container, "job-b/", job_b
    )

    # A folder that is NOT a dataset (no masks) must be ignored.
    (tracking / "not-a-dataset").mkdir()

    from foundry_api.models import TrackingJobStatus

    # Seed jobs into the fake repository.
    _seed_job(
        fake_container,
        "job-a",
        video_file="video.mp4",
        output_dir=str(job_a),
        status=TrackingJobStatus.COMPLETED,
        created_at="2026-10-10T00:00:00+00:00",
    )
    # A non-completed job with no dataset must not appear.
    _seed_job(
        fake_container,
        "job-inflight",
        video_file="x.mp4",
        output_dir=str(tracking / "job-inflight"),
        status=TrackingJobStatus.TRACKING,
        created_at="2026-10-10T01:00:00+00:00",
    )
    _seed_job(
        fake_container,
        "job-b",
        video_file="video-b.mp4",
        output_dir="blob://tracking-datasets/job-b/",
        status=TrackingJobStatus.COMPLETED,
        created_at="2026-10-09T00:00:00+00:00",
    )

    from foundry_api.main import app

    with TestClient(app) as test_client:
        yield test_client, fake_container


def test_list_datasets_includes_completed_and_disk_only(client_and_jobs):
    client, _ = client_and_jobs
    res = client.get("/datasets")
    assert res.status_code == 200
    ids = {d["id"] for d in res.json()}
    assert ids == {"job-a", "job-b"}
    by_id = {d["id"]: d for d in res.json()}
    assert by_id["job-a"]["frameCount"] == 2
    assert by_id["job-b"]["frameCount"] == 1


def test_list_datasets_excludes_inflight_and_non_datasets(client_and_jobs):
    client, _ = client_and_jobs
    ids = {d["id"] for d in client.get("/datasets").json()}
    assert "job-inflight" not in ids
    assert "not-a-dataset" not in ids


def test_list_datasets_can_be_scoped_to_selected_job(client_and_jobs):
    client, _ = client_and_jobs
    res = client.get("/datasets", params={"jobId": "job-a"})
    assert res.status_code == 200
    assert [dataset["id"] for dataset in res.json()] == ["job-a"]


def test_list_datasets_scoped_to_missing_job_is_empty(client_and_jobs):
    client, _ = client_and_jobs
    res = client.get("/datasets", params={"jobId": "missing"})
    assert res.status_code == 200
    assert res.json() == []


def test_tree_shape(client_and_jobs):
    client, _ = client_and_jobs
    res = client.get("/datasets/job-a/tree")
    assert res.status_code == 200
    tree = res.json()
    by_name = {n["name"]: n for n in tree}
    assert by_name["masks"]["type"] == "dir"
    assert {c["name"] for c in by_name["masks"]["children"]} == {
        "000000_obj1.png",
        "000001_obj1.png",
    }
    assert by_name["objects.json"]["type"] == "file"
    # review/ is absent because no exclusions were written.
    assert "review" not in by_name


def test_tree_missing_dataset_404(client_and_jobs):
    client, _ = client_and_jobs
    assert client.get("/datasets/nope/tree").status_code == 404


def test_preview_image(client_and_jobs):
    client, _ = client_and_jobs
    res = client.get("/datasets/job-a/file", params={"path": "masks/000000_obj1.png"})
    assert res.status_code == 200
    assert res.headers["content-type"] == "image/png"
    assert res.content.startswith(b"\x89PNG")


def test_preview_text(client_and_jobs):
    client, _ = client_and_jobs
    res = client.get("/datasets/job-a/file", params={"path": "objects.json"})
    assert res.status_code == 200
    assert "application/json" in res.headers["content-type"]
    assert json.loads(res.text)[0]["object_id"] == 1


def test_preview_rejects_non_previewable_type(client_and_jobs):
    client, _ = client_and_jobs
    # ``secret.bin`` is created by the fixture; .bin is not previewable.
    res = client.get("/datasets/job-a/file", params={"path": "labels/secret.bin"})
    assert res.status_code == 415


def test_preview_traversal_blocked(client_and_jobs):
    client, _ = client_and_jobs
    # Attempt to escape the dataset root.
    res = client.get(
        "/datasets/job-a/file", params={"path": "../../uploads/video.mp4"}
    )
    assert res.status_code == 404
    # Absolute-ish / encoded traversal.
    res2 = client.get("/datasets/job-a/file", params={"path": "/etc/passwd"})
    assert res2.status_code == 404


def test_preview_missing_file_404(client_and_jobs):
    client, _ = client_and_jobs
    res = client.get("/datasets/job-a/file", params={"path": "masks/does-not-exist.png"})
    assert res.status_code == 404


def test_dataset_links_are_signed_and_only_for_previewable_dataset_files(client_and_jobs):
    client, _ = client_and_jobs
    res = client.post(
        "/api/v1/jobs/job-a/dataset-links",
        json={"paths": ["previews/000000.jpg", "labels/secret.bin", "../../uploads/video.mp4", "/etc/passwd",
                        "other/file.png"]},
    )
    assert res.status_code == 200
    links = res.json()["links"]
    assert links["previews/000000.jpg"].endswith("job-a/previews/000000.jpg")
    # Not previewable, traversal, absolute and unknown top-level folders get nothing.
    assert links["labels/secret.bin"] is None
    assert links["../../uploads/video.mp4"] is None
    assert links["/etc/passwd"] is None
    assert links["other/file.png"] is None


def test_dataset_links_need_ownership_and_a_sane_request(client_and_jobs):
    client, _ = client_and_jobs
    assert client.post("/api/v1/jobs/nobody-job/dataset-links", json={"paths": ["previews/1.jpg"]}).status_code == 404
    assert client.post("/api/v1/jobs/job-a/dataset-links", json={"paths": []}).status_code == 422
    assert client.post("/api/v1/jobs/job-a/dataset-links", json={"paths": ["a"] * 201}).status_code == 422


# ---------------------------------------------------------------------------
# /api/v1 dataset browsing and the job's video
# ---------------------------------------------------------------------------

def test_v1_dataset_summary_and_folder_listing(client_and_jobs):
    client, _ = client_and_jobs
    summary = client.get("/api/v1/jobs/job-a/dataset").json()
    assert summary["jobId"] == "job-a" and summary["fileCount"] >= 5
    assert {"masks", "labels", "previews", "objects.json", "annotations.xml"} <= set(summary["entries"])

    top = client.get("/api/v1/jobs/job-a/dataset/files").json()
    kinds = {e["name"]: e["kind"] for e in top["items"]}
    assert kinds["masks"] == "directory" and kinds["objects.json"] == "file"
    assert next(e for e in top["items"] if e["name"] == "masks")["childCount"] == 2

    masks = client.get("/api/v1/jobs/job-a/dataset/files", params={"path": "masks"}).json()
    assert [e["name"] for e in masks["items"]] == ["000000_obj1.png", "000001_obj1.png"]
    assert all(e["kind"] == "file" for e in masks["items"])


def test_v1_folder_listing_is_paged_and_validates_the_path(client_and_jobs):
    client, _ = client_and_jobs
    first = client.get("/api/v1/jobs/job-a/dataset/files", params={"path": "masks", "limit": 1}).json()
    assert len(first["items"]) == 1 and first["total"] == 2 and first["nextCursor"]
    second = client.get(
        "/api/v1/jobs/job-a/dataset/files", params={"path": "masks", "limit": 1, "cursor": first["nextCursor"]}
    ).json()
    assert second["items"][0]["name"] == "000001_obj1.png" and second["nextCursor"] is None
    assert client.get("/api/v1/jobs/job-a/dataset/files", params={"path": "nope"}).status_code == 404
    assert client.get("/api/v1/jobs/job-a/dataset/files", params={"path": "../x"}).status_code in (400, 404)


def test_v1_file_content_has_a_type_a_safe_name_and_limits(client_and_jobs):
    client, container = client_and_jobs
    res = client.get("/api/v1/jobs/job-a/dataset/files/content", params={"path": "objects.json"})
    assert res.status_code == 200 and "application/json" in res.headers["content-type"]
    assert res.headers["content-disposition"] == "inline; filename*=UTF-8''objects.json"
    assert res.headers["x-content-type-options"] == "nosniff"
    # Not previewable, missing and outside the dataset.
    assert client.get("/api/v1/jobs/job-a/dataset/files/content", params={"path": "labels/secret.bin"}).status_code == 415
    assert client.get("/api/v1/jobs/job-a/dataset/files/content", params={"path": "masks/none.png"}).status_code == 404
    assert client.get("/api/v1/jobs/job-a/dataset/files/content", params={"path": "/etc/passwd"}).status_code == 404
    # Too large to preview.
    from foundry_api.blob import keys

    container.blob_client.upload_bytes(
        b"x" * (11 * 1024 * 1024), container.settings.blob.dataset_container, keys.dataset_key("job-a", "labels/huge.txt"),
    )
    assert client.get("/api/v1/jobs/job-a/dataset/files/content", params={"path": "labels/huge.txt"}).status_code == 413


def test_v1_dataset_routes_are_owner_only_and_404_without_a_dataset(client_and_jobs):
    client, _ = client_and_jobs
    assert client.get("/api/v1/jobs/unknown/dataset").status_code == 404
    assert client.get("/api/v1/jobs/job-inflight/dataset").status_code == 404  # a job with no output yet


def test_v1_lists_your_datasets(client_and_jobs):
    client, _ = client_and_jobs
    assert {d["id"] for d in client.get("/api/v1/datasets").json()} == {"job-a", "job-b"}


def test_v1_deleting_the_video_clears_it_from_the_job(client_and_jobs):
    client, container = client_and_jobs
    from foundry_api.blob import keys

    bucket = container.settings.blob.video_container
    container.blob_client.upload_bytes(b"v", bucket, keys.video_key("job-b", "video-b.mp4"))
    assert client.delete("/api/v1/jobs/job-b/video").status_code == 204
    assert not container.blob_client.exists(bucket, keys.video_key("job-b", "video-b.mp4"))
    assert client.get("/api/v1/jobs/job-b").json()["job"]["video_file"] == ""
    assert client.delete("/api/v1/jobs/job-b/video").status_code == 404   # nothing left to delete


def test_v1_a_running_job_keeps_its_video(client_and_jobs):
    client, _ = client_and_jobs
    assert client.delete("/api/v1/jobs/job-inflight/video").status_code == 409
