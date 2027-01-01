"""The step each job card shows, kept on the job row from the same rules as the job page (#824)."""

from __future__ import annotations

import asyncio
import itertools

import pytest

from cvf_core.domain.models import TrackingJob, TrackingJobStatus
from occiplab_api.draft_state import TrackState
from occiplab_api.storage import entities
from occiplab_api.tests.test_versions_api import (  # noqa: F401  (env is a fixture)
    JOB,
    _publish,
    _wait_ready,
    env,
)
from occiplab_api.workflow import JOB_STEPS, WorkflowFacts, derive_step, derive_workflow


def run(coro):
    return asyncio.run(coro)


# -- the rules ---------------------------------------------------------------------------------------------------------------


def _facts(**over) -> WorkflowFacts:
    base = dict(has_video=True, object_states=("tracked", "tracked"), job_status="COMPLETED", is_draft=False, quality_checked=True,
                flagged_pending=0, version_count=0, draft_changed_since_version=False)
    base.update(over)
    return WorkflowFacts(**base)


@pytest.mark.parametrize("over, step", [
    (dict(has_video=False, object_states=(), job_status="QUEUED", is_draft=True, quality_checked=False), "needs_video"),
    (dict(object_states=(), job_status="QUEUED", is_draft=True, quality_checked=False), "needs_boxes"),
    (dict(object_states=("new",), job_status="QUEUED", is_draft=True, quality_checked=False), "ready_to_track"),
    (dict(object_states=("new", "tracked"), job_status="FAILED", quality_checked=False), "ready_to_track"),  # failed: repeat tracking
    (dict(object_states=("new", "tracked"), job_status="CANCELLED", quality_checked=False), "ready_to_track"),  # stopped: repeat tracking
    (dict(object_states=("stale", "tracked")), "ready_to_track"),
    (dict(object_states=("tracking", "tracked"), job_status="TRACKING", quality_checked=False), "tracking"),
    (dict(job_status="QUEUED", is_draft=False, quality_checked=False), "tracking"),
    (dict(job_status="QUALITY_CHECK", quality_checked=False), "tracking"),
    (dict(quality_checked=False), "to_review"),
    (dict(flagged_pending=2), "to_review"),
    (dict(), "ready_to_publish"),
    (dict(version_count=1), "published"),
    (dict(version_count=1, draft_changed_since_version=True), "ready_to_publish"),  # changed after publishing: the step it needs next
    (dict(version_count=1, draft_changed_since_version=True, quality_checked=False), "to_review"),
    (dict(version_count=1, draft_changed_since_version=True, object_states=("tracked", "new")), "ready_to_track"),
])
def test_each_case_has_the_step_the_page_says_comes_next(over, step):
    assert derive_step(derive_workflow(_facts(**over)), bool(_facts(**over).has_video)) == step


def test_the_card_and_the_page_agree_for_every_combination():
    """The step is a function of the page's own ``workflow``: no combination of facts gives a step outside the closed list."""
    states = [(), ("new",), ("tracked",), ("stale", "tracked"), ("tracking",), ("new", "tracked")]
    for video, objs, status, draft, checked, flagged, versions, changed in itertools.product(
        (True, False), states, ("QUEUED", "TRACKING", "QUALITY_CHECK", "COMPLETED", "FAILED", "CANCELLED"), (True, False), (True, False),
        (0, 2), (0, 1), (True, False),
    ):
        facts = _facts(has_video=video, object_states=objs, job_status=status, is_draft=draft, quality_checked=checked,
                       flagged_pending=flagged, version_count=versions, draft_changed_since_version=changed)
        page = derive_workflow(facts)
        step = derive_step(page, facts.has_video)
        assert step in JOB_STEPS
        assert (step == "needs_video") == (not video)
        if video and page["steps"]["track"] == "running":
            assert step == "tracking"
        if video and step in ("needs_boxes", "ready_to_track", "to_review", "ready_to_publish"):
            assert page["next"] == {"needs_boxes": "annotate", "ready_to_track": "track", "to_review": "review", "ready_to_publish": "publish"}[step]
        if step == "published":
            assert page["steps"]["publish"] == "done" and page["next"] is None


# -- through the API ---------------------------------------------------------------------------------------------------------


def card(client, job_id: str = JOB) -> dict:
    items = client.get("/api/v1/jobs?limit=1000").json()["items"]
    return next(i for i in items if i["jobId"] == job_id)


def page_step(client, job_id: str = JOB) -> str:
    workflow = client.get(f"/api/v1/jobs/{job_id}?include=workflow").json()["workflow"]
    job = client.get(f"/api/v1/jobs/{job_id}").json()
    return derive_step(workflow, bool(job.get("videoFile") or job.get("video")))


def test_the_card_step_follows_every_write_that_can_change_it(env):
    client, c = env
    services = c.services
    assert card(client)["step"] == "to_review"  # filled when the list is first read: tracked, not yet checked
    assert card(client)["flaggedPending"] == 0 and "published" not in card(client)

    quality = services["quality"]
    run(quality.persist_reannotation(JOB, {"total": 0}, [{"frameId": "000001", "status": "pending", "issues": []}]))
    assert (card(client)["step"], card(client)["flaggedPending"]) == ("to_review", 1)  # a check with a frame waiting

    run(quality.persist_reannotation(JOB, {"total": 0}, [{"frameId": "000001", "status": "ignored", "issues": []}]))  # a decision
    assert (card(client)["step"], card(client)["flaggedPending"]) == ("ready_to_publish", 0)

    run(services["objects"].set_states(JOB, [1], TrackState.STALE))  # boxes moved: tracking is out of date
    assert card(client)["step"] == "ready_to_track"
    run(services["objects"].set_states(JOB, [1], TrackState.TRACKED))
    assert card(client)["step"] == "ready_to_publish"

    run(quality.clear_quality(JOB))
    assert card(client)["step"] == "to_review"
    run(quality.persist_reannotation(JOB, {"total": 0}, []))

    job = run(services["job"].get_job(JOB))
    job.status = TrackingJobStatus.TRACKING
    run(services["job"].persist(job))  # a run started
    assert card(client)["step"] == "tracking"
    job.status = TrackingJobStatus.COMPLETED
    run(services["job"].persist(job))
    assert card(client)["step"] == "ready_to_publish"

    version = _wait_ready(client, _publish(client).json()["versionId"])
    done = card(client)
    assert done["step"] == "published"
    assert done["published"] == {"datasetId": version["datasetId"], "datasetName": "clip", "versionId": version["versionId"],
                                 "versionNumber": 1, "versionName": "v1", "changedSince": False}

    run(services["objects"].update(JOB, 1, {"initial_bbox": {"x1": 9, "y1": 9, "x2": 31, "y2": 25}}))  # the draft changed after publishing
    assert (card(client)["step"], card(client)["published"]["changedSince"]) == ("ready_to_publish", True)

    assert client.delete(f"/api/v1/jobs/{JOB}/versions/{version['versionId']}").status_code == 204
    after = card(client)
    assert after["step"] == "ready_to_publish" and "published" not in after

    job.video_file = ""
    run(services["job"].persist(job))
    assert card(client)["step"] == "needs_video"


def test_a_bulk_save_and_a_box_override_keep_the_step_current(env):
    client, c = env
    assert card(client)["step"] == "to_review"
    run(c.services["quality"].persist_reannotation(JOB, {"total": 0}, []))
    version = _wait_ready(client, _publish(client).json()["versionId"])
    assert card(client)["step"] == "published"
    saved = client.put(f"/api/v1/jobs/{JOB}/review/overrides", json={"frames": {"000000": {"1": [9, 9, 20, 14]}}})
    assert saved.status_code == 200, saved.text
    assert (card(client)["step"], card(client)["published"]["changedSince"]) == ("ready_to_publish", True)
    assert version["datasetId"]


def test_the_card_step_is_what_the_job_page_says(env):
    client, c = env
    for change in (lambda: None, lambda: run(c.services["quality"].persist_reannotation(JOB, {"total": 0}, [])),
                   lambda: run(c.services["objects"].set_states(JOB, [1], TrackState.NEW))):
        change()
        on_list = card(client)["step"]
        workflow = client.get(f"/api/v1/jobs/{JOB}?include=workflow").json()["workflow"]
        assert on_list == derive_step(workflow, True)
        assert card(client)["step"] == on_list  # reading the page leaves the row as the list read it


def test_a_job_page_read_fills_the_summary_from_what_it_read(env):
    client, c = env
    assert c.services["job"].summary(JOB) is None
    client.get(f"/api/v1/jobs/{JOB}?include=workflow")
    assert c.services["job"].summary(JOB)["step"] == "to_review"
    assert c.job_repo.get(JOB)["step"] == "to_review"  # saved on the job's own row


def test_rows_without_a_summary_are_filled_sixteen_at_a_time_and_once(env):
    client, c = env
    for n in range(40):
        c.job_repo.upsert(entities.job_to_entity(TrackingJob(
            job_id=f"x{n:03d}", video_file="", output_dir="x", objects=[], status=TrackingJobStatus.QUEUED, draft=True,
            created_at="2026-01-01T00:00:00+00:00", updated_at="2026-01-01T00:00:00+00:00", user_id=1000)))
    def filled() -> int:
        ids = [JOB, *(f"x{n:03d}" for n in range(40))]  # the job of the fixture is on the list too
        return sum(1 for i in ids if c.services["job"].summary(i) is not None)

    first = client.get("/api/v1/jobs?limit=1000").json()["items"]
    assert len(first) == 41 and filled() == 16  # never more than sixteen in one read
    client.get("/api/v1/jobs?limit=1000")
    assert filled() == 32
    client.get("/api/v1/jobs?limit=1000")
    assert filled() == 41
    assert {i["step"] for i in client.get("/api/v1/jobs?limit=1000").json()["items"] if i["jobId"].startswith("x")} == {"needs_video"}


def test_a_list_of_two_hundred_jobs_with_summaries_reads_no_blob(env, monkeypatch):
    client, c = env
    columns = entities.job_summary_to_columns({"step": "published", "flaggedPending": 0, "latestVersionId": "dsv_1",
                                               "latestVersionNumber": 1, "latestDatasetId": "ds_nope", "summaryBasis": "COMPLETED|0|1"})
    for n in range(200):
        row = entities.job_to_entity(TrackingJob(
            job_id=f"b{n:03d}", video_file="v.mp4", output_dir="x", objects=[], status=TrackingJobStatus.COMPLETED,
            created_at="2026-01-01T00:00:00+00:00", updated_at="2026-01-01T00:00:00+00:00", user_id=1000))
        c.job_repo.upsert({**row, **columns})
    client.get("/api/v1/jobs?limit=1000")  # loads the working set
    calls: list[str] = []
    blob = c.blob_client
    for name in ("download_bytes", "download_range", "get_properties", "get_size", "list_blobs", "exists", "upload_bytes", "generate_download_sas"):
        original = getattr(blob, name, None)
        if original is not None:
            monkeypatch.setattr(blob, name, lambda *a, _n=name, _o=original, **k: (calls.append(_n), _o(*a, **k))[1])
    items, cursor = [], None
    while True:  # the page size is capped, so read every page
        body = client.get("/api/v1/jobs", params={"limit": 1000, **({"cursor": cursor} if cursor else {})}).json()
        items += body["items"]
        cursor = body.get("nextCursor")
        if not cursor:
            break
    mine = [i for i in items if i["jobId"].startswith("b")]
    assert len(mine) == 200
    assert calls == [] and {i["step"] for i in mine} == {"published"}


def test_another_users_dataset_never_shows_as_published(env):
    client, c = env
    me = int(client.get("/api/v1/me").json()["userId"])
    c.dataset_repo.upsert(entities.dataset_to_entity({"datasetId": "ds_theirs", "ownerUserId": me + 5, "name": "Their secret set", "sourceJobIds": [JOB]}))
    c.dataset_repo.upsert(entities.dataset_to_entity({"datasetId": "ds_mine", "ownerUserId": me, "name": "Mine", "sourceJobIds": [JOB]}))
    for dataset_id in ("ds_theirs", "ds_mine"):
        c.version_repo.upsert(entities.version_to_entity(JOB, {"versionId": f"dsv_{dataset_id}", "number": 9, "name": "v9", "state": "ready",
                                                              "datasetId": dataset_id, "draftFingerprint": "x"}))
    run(c.services["job_summary"].refresh(JOB))
    assert c.services["job"].summary(JOB)["latestDatasetId"] in ("ds_theirs", "ds_mine")
    # Whichever is newest, the card names only a dataset the caller owns.
    summary = {**c.services["job"].summary(JOB), "latestDatasetId": "ds_theirs", "latestVersionId": "dsv_ds_theirs"}
    run(c.services["job"].save_summary(JOB, summary))
    body = client.get("/api/v1/jobs?limit=1000").json()
    assert "published" not in next(i for i in body["items"] if i["jobId"] == JOB)
    assert "Their secret set" not in str(body)


def test_a_summary_that_cannot_be_read_leaves_the_card_without_a_step_not_a_500(env):
    client, c = env
    row = c.job_repo.get(JOB)
    c.job_repo.upsert({**row, "step": "from_the_future", "flaggedPending": "many"})
    c.services["job"]._loaded = False
    c.services["job"]._summaries.clear()
    body = client.get("/api/v1/jobs?limit=1000")
    assert body.status_code == 200
    assert next(i for i in body.json()["items"] if i["jobId"] == JOB)["step"] == "to_review"  # refilled from the rules


def test_a_summary_written_after_the_job_was_deleted_does_not_bring_the_row_back(env):
    client, c = env
    run(c.services["job_summary"].refresh(JOB))
    summary = dict(c.services["job"].summary(JOB))
    c.job_repo.delete(JOB)
    assert run(c.services["job"].save_summary(JOB, summary)) is False
    assert c.job_repo.get(JOB) is None
