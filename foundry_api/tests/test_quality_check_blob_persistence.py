import asyncio
import json


def test_large_quality_issue_list_is_persisted_in_blob(fake_container):
    service = fake_container.services["quality"]
    job_id = "quality-large-payload"
    issues = [
        {
            "frameId": f"{frame:06d}",
            "fileName": f"{frame:06d}.jpg",
            "errors": ["object mask is missing", "annotation mismatch"],
            "warnings": ["low confidence"],
            "status": "pending",
        }
        for frame in range(500)
    ]
    summary = {"totalFrames": 500, "goodFrames": 0, "flaggedFrames": 500}

    asyncio.run(service.persist_reannotation(job_id, summary, issues))

    row = fake_container.reannotation_repo.get(job_id)
    assert row is not None
    assert row["issueCount"] == len(issues)
    assert row["issuesBlobKey"] == f"{job_id}/review/quality-check.json"
    assert len(row["issuesJson"].encode("utf-16-le")) < 64 * 1024

    stored_json = fake_container.blob_client.download_bytes(
        fake_container.settings.blob.dataset_container, row["issuesBlobKey"]
    )
    assert json.loads(stored_json) == issues

    restored = asyncio.run(service.get_reannotation(job_id))
    assert restored == {
        "summary": summary,
        "issues": issues,
        "updatedAt": row["updatedAt"],
    }
