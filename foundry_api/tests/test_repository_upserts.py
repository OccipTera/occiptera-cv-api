"""Plan 06: upserts are one table round-trip, not GET + write."""

from foundry_api.storage.repositories.job_repository import JobRepository
from foundry_api.storage.repositories.object_repository import ObjectRepository
from foundry_api.storage.repositories.training_repository import TrainingRepository
from foundry_api.storage.repositories.video_repository import VideoRepository


class _Client:
    def __init__(self):
        self.calls = []

    def upsert_entity(self, entity, mode=None, **kw):
        self.calls.append(("upsert", mode))

    def get_entity(self, *a, **k):  # pragma: no cover - must not be used
        self.calls.append(("get",))
        raise AssertionError("upsert must not read first")

    def create_entity(self, *a, **k):  # pragma: no cover
        self.calls.append(("create",))
        raise AssertionError("upsert must not create")

    def update_entity(self, *a, **k):  # pragma: no cover
        self.calls.append(("update",))
        raise AssertionError("upsert must not update")


class _Factory:
    def __init__(self):
        self.client = _Client()

    def get(self, table):
        return self.client

    def execute(self, fn):
        return fn()


def _check(make, method, entity):
    factory = _Factory()
    repo = make(factory)
    getattr(repo, method)(entity)
    assert len(factory.client.calls) == 1
    kind, mode = factory.client.calls[0]
    assert kind == "upsert" and str(mode).endswith("MERGE")


def test_job_upsert_is_a_single_merge_call():
    _check(JobRepository, "upsert", {"PartitionKey": "jobs", "RowKey": "1"})


def test_video_upsert_is_a_single_merge_call():
    _check(VideoRepository, "upsert", {"PartitionKey": "videos", "RowKey": "a.mp4"})


def test_object_upsert_is_a_single_merge_call():
    _check(ObjectRepository, "upsert", {"PartitionKey": "1", "RowKey": "1"})


def test_training_upserts_are_single_merge_calls():
    _check(TrainingRepository, "upsert_run", {"PartitionKey": "runs", "RowKey": "r"})
    _check(TrainingRepository, "upsert_link", {"PartitionKey": "1", "RowKey": "training"})
