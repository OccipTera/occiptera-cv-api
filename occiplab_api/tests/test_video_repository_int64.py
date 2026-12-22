"""A video's size is stored as Edm.Int64 and read back as a plain int.

Regression: a plain Python int is sent as Edm.Int32, so a file of 2 GiB or more
could not be written and its upload failed with a 500.
"""

import pytest

from occiplab_api.storage import entities
from occiplab_api.storage.repositories.video_repository import VideoRepository
from occiplab_api.tests.fakes.sdk_table import SdkTableFactory


def _row(size):
    return entities.video_to_entity(
        "a.mp4", size_bytes=size, width=None, height=None, fps=None, frame_count=None,
        uploaded_at=None, job_id="1001", status="uploading",
    )


def _reads(repo):
    return [repo.get("a.mp4"), repo.list()[0], repo.list_for_job("1001")[0], repo.list_in_progress()[0]]


@pytest.mark.parametrize("size", [0, 5_000, 2**31 - 1, 2**31, 3_187_318_281, 20 * 1024**3])
def test_every_read_returns_the_size_as_a_plain_int(size):
    factory = SdkTableFactory()
    repo = VideoRepository(factory)
    entity = _row(size)
    repo.upsert(entity)
    assert factory.client.wire["a.mp4"]["sizeBytes@odata.type"] == "Edm.Int64"
    assert type(entity["sizeBytes"]) is int  # the caller's row is not changed
    for row in _reads(repo):
        assert type(row["sizeBytes"]) is int and row["sizeBytes"] == size


def test_a_row_that_was_read_can_be_written_again():
    repo = VideoRepository(SdkTableFactory())
    repo.upsert(_row(3_187_318_281))
    repo.upsert({**repo.get("a.mp4"), "status": "probing"})
    row = repo.get("a.mp4")
    assert row["status"] == "probing" and row["sizeBytes"] == 3_187_318_281


def test_a_row_stored_as_int32_still_reads_and_is_not_migrated():
    factory = SdkTableFactory()
    factory.client.wire["a.mp4"] = {"PartitionKey": "videos", "RowKey": "a.mp4", "sizeBytes": 5_000}
    assert VideoRepository(factory).get("a.mp4")["sizeBytes"] == 5_000
    assert "sizeBytes@odata.type" not in factory.client.wire["a.mp4"]


def test_no_size_stays_empty():
    repo = VideoRepository(SdkTableFactory())
    repo.upsert(_row(None))
    assert repo.get("a.mp4").get("sizeBytes") is None


def test_a_missing_row_is_none():
    assert VideoRepository(SdkTableFactory()).get("a.mp4") is None
