"""AzureJobQueue against Azurite's queue service (skipped when it is not running)."""

import socket
import time
import uuid

import pytest

from foundry_api.dispatch.job_queue import AzureJobQueue
from foundry_api.dispatch.messages import JobKind, JobMessage, new_attempt_id, poison_queue_for

HOST, PORT = "127.0.0.1", 10001
CONNECTION = (
    "DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;"
    "AccountKey=Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw==;"
    f"QueueEndpoint=http://{HOST}:{PORT}/devstoreaccount1;"
)


def _reachable() -> bool:
    try:
        with socket.create_connection((HOST, PORT), timeout=0.5):
            return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(not _reachable(), reason="Azurite queue service is not reachable on 127.0.0.1:10001")


@pytest.fixture()
def queue():
    prefix = "t" + uuid.uuid4().hex[:8] + "-"
    q = AzureJobQueue(connection_string=CONNECTION, prefix=prefix)
    q.ensure_queues(["jobs-tracking", poison_queue_for("jobs-tracking")])
    return q


def _msg():
    attempt = new_attempt_id()
    return JobMessage(kind=JobKind.TRACKING_RUN, job_id="1001", attempt_id=attempt, request_ref=f"1001/{attempt}.json")


def test_send_receive_extend_delete(queue):
    sent = _msg()
    queue.send(sent)
    received = queue.receive("jobs-tracking", visibility_timeout=30)
    assert received is not None
    assert received.message == sent
    assert received.dequeue_count == 1

    assert queue.receive("jobs-tracking", 30) is None  # leased
    queue.extend(received, 30)  # new pop receipt is captured
    queue.delete(received)
    assert queue.receive("jobs-tracking", 1) is None


def test_lease_expiry_redelivers_with_a_higher_dequeue_count(queue):
    queue.send(_msg())
    first = queue.receive("jobs-tracking", visibility_timeout=1)
    time.sleep(1.5)
    second = queue.receive("jobs-tracking", visibility_timeout=30)
    assert second is not None and second.message_id == first.message_id
    assert second.dequeue_count == 2


def test_move_to_poison(queue):
    queue.send(_msg())
    received = queue.receive("jobs-tracking", 30)
    queue.move_to_poison(received)
    assert queue.receive("jobs-tracking", 1) is None
    dead = queue.receive(poison_queue_for("jobs-tracking"), 30)
    assert dead is not None and dead.message.job_id == "1001"
