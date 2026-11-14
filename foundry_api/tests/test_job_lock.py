"""Plan 06: two saves of one job cannot both pass the If-Match check."""

import asyncio

import pytest

from foundry_api.application.job_lock import JobBusy, job_write_lock
from foundry_api.tests.fakes.blob import FakeBlobClient


def test_writers_of_one_job_run_one_at_a_time(tmp_path):
    blob = FakeBlobClient(tmp_path)
    blob.ensure_containers(["c"])
    order: list[str] = []

    async def writer(name):
        async with job_write_lock(blob, "c", "J"):
            order.append(f"{name}-in")
            await asyncio.sleep(0.05)
            order.append(f"{name}-out")

    async def go():
        await asyncio.gather(writer("a"), writer("b"))

    asyncio.run(go())
    assert order in (["a-in", "a-out", "b-in", "b-out"], ["b-in", "b-out", "a-in", "a-out"])


def test_different_jobs_do_not_block_each_other(tmp_path):
    blob = FakeBlobClient(tmp_path)
    blob.ensure_containers(["c"])

    async def go():
        async with job_write_lock(blob, "c", "J1"):
            async with job_write_lock(blob, "c", "J2", wait_seconds=0.2):
                return True

    assert asyncio.run(go())


def test_a_lock_held_by_another_replica_times_out(tmp_path):
    blob = FakeBlobClient(tmp_path)
    blob.ensure_containers(["c"])
    assert blob.acquire_lock("c", "locks/job-J", 30)  # another replica holds it

    async def go():
        async with job_write_lock(blob, "c", "J", wait_seconds=0.3):
            pass

    with pytest.raises(JobBusy):
        asyncio.run(go())
