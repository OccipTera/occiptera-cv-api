"""A tracking run pins the *blob's* version of the video, never the table row's concurrency tag.

Regression: ``video_repo.get`` replaces a row's ``etag`` with the table entity's own tag, so reading
``etag`` for pinning gave a value no blob ever has, and every run on a probed video failed its
conditional download.
"""

import asyncio

from occiplab_api.storage import entities


def _service(c):
    return c.services["tracking"]


def test_pins_the_blob_version_that_the_probe_recorded(fake_container):
    row = entities.video_to_entity(
        "clip.mp4", size_bytes=10, width=1, height=1, fps=30.0, frame_count=3,
        uploaded_at="2026-11-14T00:00:00+00:00", job_ids=["1001"], job_id="1001",
    )
    row["etag"] = "0xBLOB"          # what an older writer stored here (it is replaced on read)
    row["blobEtag"] = "0xBLOB"
    fake_container.video_repo.upsert(row)
    pinned = asyncio.run(_service(fake_container)._video_etag("clip.mp4"))
    assert pinned == "0xBLOB"


def test_does_not_pin_anything_for_a_video_checked_before_the_version_was_recorded(fake_container):
    row = entities.video_to_entity(
        "old.mp4", size_bytes=10, width=1, height=1, fps=30.0, frame_count=3,
        uploaded_at="2026-11-14T00:00:00+00:00", job_ids=["1001"], job_id="1001",
    )
    fake_container.video_repo.upsert(row)
    # The row has a table concurrency tag after reading, but it is not a blob version.
    assert fake_container.video_repo.get("old.mp4").get("etag") != "0xBLOB"
    assert asyncio.run(_service(fake_container)._video_etag("old.mp4")) is None
