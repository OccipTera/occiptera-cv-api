"""ensure_queues must work for an identity that can read queues but not create them (the workers')."""

from azure.core.exceptions import HttpResponseError, ResourceExistsError, ResourceNotFoundError

from foundry_api.dispatch.job_queue import AzureJobQueue


class FakeQueueClient:
    """Stands in for QueueClient. `existing` are the queues that exist; `can_create` is the caller's permission."""

    existing: set[str] = set()
    can_create = True
    created: list[str] = []

    def __init__(self, account_url, queue_name, credential=None):
        self.name = queue_name

    def get_queue_properties(self):
        if self.name not in self.existing:
            raise ResourceNotFoundError("no such queue")
        return {}

    def create_queue(self):
        if not self.can_create:
            raise HttpResponseError("This request is not authorized to perform this operation.")
        if self.name in self.existing:
            raise ResourceExistsError("exists")
        self.existing.add(self.name)
        self.created.append(self.name)


def _queue(existing, can_create):
    FakeQueueClient.existing = set(existing)
    FakeQueueClient.can_create = can_create
    FakeQueueClient.created = []
    q = AzureJobQueue(account_url="https://x.queue.core.windows.net", credential=object())
    q._QueueClient = FakeQueueClient
    return q


def test_existing_queues_are_not_created_so_a_read_only_identity_works():
    q = _queue({"jobs-media", "jobs-media-poison"}, can_create=False)
    q.ensure_queues(["jobs-media", "jobs-media-poison"])
    assert FakeQueueClient.created == []


def test_missing_queues_are_created():
    q = _queue({"jobs-media"}, can_create=True)
    q.ensure_queues(["jobs-media", "jobs-media-poison"])
    assert FakeQueueClient.created == ["jobs-media-poison"]


def test_a_missing_queue_the_identity_cannot_create_still_fails_loudly():
    q = _queue(set(), can_create=False)
    try:
        q.ensure_queues(["jobs-media"])
    except HttpResponseError:
        return
    raise AssertionError("expected the authorization error to surface")
