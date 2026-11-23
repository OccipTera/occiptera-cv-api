"""Job queue port and adapters (plan 03 §4.5).

``JobQueue`` is the interface the API (enqueue, reconciler) and the worker
runner (receive, extend, delete, poison) share. ``InMemoryJobQueue`` is the
test double and a single-process fallback; ``AzureJobQueue`` talks to Azure
Storage Queues (Azurite locally).
"""

from __future__ import annotations

import logging
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Protocol

from foundry_api.dispatch.messages import JobMessage, poison_queue_for

logger = logging.getLogger(__name__)


@dataclass
class ReceivedMessage:
    """A leased message. ``pop_receipt`` changes whenever the lease is extended."""

    message: JobMessage
    message_id: str
    pop_receipt: str
    dequeue_count: int
    queue: str


class JobQueue(Protocol):
    def ensure_queues(self, names: list[str]) -> None: ...

    def send(self, message: JobMessage) -> str: ...

    def receive(self, queue: str, visibility_timeout: int) -> ReceivedMessage | None: ...

    def extend(self, received: ReceivedMessage, visibility_timeout: int) -> None: ...

    def delete(self, received: ReceivedMessage) -> None: ...

    def move_to_poison(self, received: ReceivedMessage) -> None: ...


# --------------------------------------------------------------------------
# In-memory adapter
# --------------------------------------------------------------------------

@dataclass
class _Stored:
    message_id: str
    wire: str
    visible_at: float = 0.0
    dequeue_count: int = 0
    pop_receipt: str = ""


class InMemoryJobQueue:
    """Visibility-timeout queue with the same semantics as Storage Queues."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._queues: dict[str, list[_Stored]] = defaultdict(list)

    def ensure_queues(self, names: list[str]) -> None:
        for name in names:
            self._queues.setdefault(name, [])

    def send(self, message: JobMessage) -> str:
        stored = _Stored(message_id=uuid.uuid4().hex, wire=message.to_wire())
        self._queues[message.queue].append(stored)
        return stored.message_id

    def receive(self, queue: str, visibility_timeout: int) -> ReceivedMessage | None:
        now = self._clock()
        for stored in self._queues[queue]:
            if stored.visible_at <= now:
                stored.visible_at = now + visibility_timeout
                stored.dequeue_count += 1
                stored.pop_receipt = uuid.uuid4().hex
                return ReceivedMessage(
                    message=JobMessage.from_wire(stored.wire),
                    message_id=stored.message_id,
                    pop_receipt=stored.pop_receipt,
                    dequeue_count=stored.dequeue_count,
                    queue=queue,
                )
        return None

    def _find(self, received: ReceivedMessage) -> _Stored:
        for stored in self._queues[received.queue]:
            if stored.message_id == received.message_id:
                if stored.pop_receipt != received.pop_receipt:
                    raise LookupError("Stale pop receipt: the message lease was lost")
                return stored
        raise LookupError("Message not found")

    def extend(self, received: ReceivedMessage, visibility_timeout: int) -> None:
        stored = self._find(received)
        stored.visible_at = self._clock() + visibility_timeout
        stored.pop_receipt = uuid.uuid4().hex
        received.pop_receipt = stored.pop_receipt

    def delete(self, received: ReceivedMessage) -> None:
        stored = self._find(received)
        self._queues[received.queue].remove(stored)

    def move_to_poison(self, received: ReceivedMessage) -> None:
        stored = self._find(received)
        self._queues[received.queue].remove(stored)
        self._queues[poison_queue_for(received.queue)].append(
            _Stored(message_id=uuid.uuid4().hex, wire=stored.wire)
        )

    # Test helpers.
    def depth(self, queue: str) -> int:
        return len(self._queues[queue])


# --------------------------------------------------------------------------
# Azure Storage Queues adapter
# --------------------------------------------------------------------------

class AzureJobQueue:
    """Azure Storage Queues (or Azurite). One ``QueueClient`` per queue."""

    def __init__(self, *, connection_string: str | None = None, account_url: str | None = None,
                 credential=None, prefix: str = "") -> None:
        from azure.storage.queue import QueueClient  # lazy: optional dependency

        self._QueueClient = QueueClient
        self._connection_string = connection_string
        self._account_url = account_url
        self._credential = credential
        self._prefix = prefix
        self._clients: dict[str, object] = {}

    def _client(self, logical_name: str):
        name = self._prefix + logical_name
        client = self._clients.get(name)
        if client is None:
            if self._connection_string:
                client = self._QueueClient.from_connection_string(self._connection_string, name)
            else:
                assert self._account_url is not None, "account_url required when connection_string is absent"
                client = self._QueueClient(
                    account_url=self._account_url, queue_name=name, credential=self._credential
                )
            self._clients[name] = client
        return client

    def ensure_queues(self, names: list[str]) -> None:
        from azure.core.exceptions import ResourceExistsError, ResourceNotFoundError

        for name in names:
            client = self._client(name)
            # Look first: the queues are created by the infrastructure templates, and the workers' identity may
            # read a queue but not create one (create_queue is refused for it even when the queue exists).
            try:
                client.get_queue_properties()
                continue
            except ResourceNotFoundError:
                pass
            try:
                client.create_queue()
            except ResourceExistsError:
                pass

    def send(self, message: JobMessage) -> str:
        from azure.core.exceptions import ResourceNotFoundError

        client = self._client(message.queue)
        try:
            return client.send_message(message.to_wire()).id
        except ResourceNotFoundError:
            # The queue was never provisioned (fresh environment): create it
            # once and retry rather than losing the dispatch.
            self.ensure_queues([message.queue, poison_queue_for(message.queue)])
            return client.send_message(message.to_wire()).id

    def receive(self, queue: str, visibility_timeout: int) -> ReceivedMessage | None:
        for msg in self._client(queue).receive_messages(
            messages_per_page=1, visibility_timeout=visibility_timeout, max_messages=1
        ):
            try:
                parsed = JobMessage.from_wire(msg.content)
            except Exception:  # noqa: BLE001 - an undecodable message can never succeed
                logger.error("Dropping undecodable queue message %s on %s", msg.id, queue)
                self._client(queue).delete_message(msg.id, msg.pop_receipt)
                continue
            return ReceivedMessage(
                message=parsed,
                message_id=msg.id,
                pop_receipt=msg.pop_receipt,
                dequeue_count=int(msg.dequeue_count),
                queue=queue,
            )
        return None

    def extend(self, received: ReceivedMessage, visibility_timeout: int) -> None:
        receipt = self._client(received.queue).update_message(
            received.message_id, received.pop_receipt, visibility_timeout=visibility_timeout
        )
        received.pop_receipt = receipt.pop_receipt

    def delete(self, received: ReceivedMessage) -> None:
        self._client(received.queue).delete_message(received.message_id, received.pop_receipt)

    def move_to_poison(self, received: ReceivedMessage) -> None:
        poison = self._client(poison_queue_for(received.queue))
        poison.send_message(received.message.to_wire())
        self.delete(received)
