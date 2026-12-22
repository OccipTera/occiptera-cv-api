"""Tests for persistent job-ID allocation."""


def test_allocate_job_id_is_sequential(fake_container):
    counter_repo = fake_container.counter_repo

    first = counter_repo.allocate("job_id", 1001)
    second = counter_repo.allocate("job_id", 1001)

    assert first == 1001
    assert second == 1002
    assert counter_repo.get("job_id") == 1003
