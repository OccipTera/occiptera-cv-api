"""The notification bell follows the choices a person made (``notifications`` in ``/me/preferences``).

A kind with ``bell`` false is not stored — the bell count does not change — but open pages are still told to
re-read their data (a ``notification.muted`` event on the user's stream, carrying the type and source the
notification would have had). Level ``error`` is always stored, and a kind the person has no saved choice for
is stored (default on). A failure to read the choices never loses a notification.
"""

from __future__ import annotations

import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient

from occiplab_api.realtime.publisher import EventPublisher, user_updates_key
from occiplab_api.realtime.streams import InMemoryStreams
from occiplab_api.tests.test_versions_api import JOB as PUB_JOB  # noqa: F401  (the publish test uses its job)
from occiplab_api.tests.test_versions_api import env  # noqa: F401  (the publish test needs a publishable job)

# A notification type for every preference kind (the kinds are the ``NotificationKind`` list in me.py).
# ``export`` has two areas (a dataset export and a model export); both follow the one kind.
_KIND_TYPES: dict[str, tuple[str, ...]] = {
    "tracking": ("tracking.completed",),
    "quality": ("quality.completed",),
    "publish": ("publish.completed",),
    "training": ("training.completed",),
    "evaluation": ("model-evaluation.completed",),
    "export": ("export.completed", "model-export.completed"),
    "prediction": ("model-prediction.completed",),
    "upload": ("upload.completed",),
}


@pytest.fixture()
def client(fake_container):
    from occiplab_api.main import app

    with TestClient(app) as test_client:
        yield test_client, fake_container


def _user_id(test_client) -> int:
    return int(test_client.get("/api/v1/me").json()["userId"])


def _notify(container, user_id: int, **kwargs) -> dict | None:
    return asyncio.run(container.services["notifications"].notify(user_id, **kwargs))


def _stream_events(container, user_id: int) -> list[dict]:
    """The payloads pushed on the user's live stream, in order."""
    events = container.events
    rows = asyncio.run(events.backend.range_after(user_updates_key(events.key_prefix, user_id), "0-0", 1000))
    return [json.loads(r[1]["d"]) for r in rows]


def _set_bell(test_client, kind: str, bell: bool) -> None:
    res = test_client.patch("/api/v1/me/preferences", json={"notifications": {kind: {"bell": bell, "browser": True}}})
    assert res.status_code == 200


def _wait_for_muted(container, user_id: int, type_: str, timeout: float = 10.0) -> dict:
    """The first ``notification.muted`` event for ``type_`` on the user's stream, waiting for it to arrive."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for event in _stream_events(container, user_id):
            if event.get("kind") == "notification.muted" and event.get("type") == type_:
                return event
        time.sleep(0.05)
    raise AssertionError(f"no notification.muted event for {type_} arrived")


# -- the mapping itself ------------------------------------------------------


def test_the_mapping_covers_every_preference_kind_and_nothing_else():
    from typing import get_args

    from occiplab_api.api.v1.me import NotificationKind
    from occiplab_api.services.notification_service import _preference_kind

    kinds = set(get_args(NotificationKind))
    # Every preference kind has at least one notification type in the test's map, and every type the test
    # uses follows the kind it is named for.
    assert set(_KIND_TYPES) == kinds
    for kind, types in _KIND_TYPES.items():
        for type_ in types:
            assert _preference_kind(type_) == kind


# -- a kind follows its bell choice -------------------------------------------


@pytest.mark.parametrize("kind", sorted(_KIND_TYPES))
def test_a_kind_follows_its_bell_choice(client, kind):
    test_client, container = client
    uid = _user_id(test_client)
    container.events = EventPublisher(InMemoryStreams())
    types = _KIND_TYPES[kind]
    # Bell on: every type of the kind is stored and pushed.
    _set_bell(test_client, kind, True)
    for type_ in types:
        assert _notify(container, uid, type=type_, title="t") is not None
    assert {n["type"] for n in test_client.get("/api/v1/me/notifications").json()["items"]} == set(types)
    assert [e["kind"] for e in _stream_events(container, uid)] == ["notification"] * len(types)
    # Bell off: nothing new is stored, a refresh event is pushed for each, and None is returned.
    _set_bell(test_client, kind, False)
    for type_ in types:
        assert _notify(container, uid, type=type_, title="t") is None
    assert {n["type"] for n in test_client.get("/api/v1/me/notifications").json()["items"]} == set(types)
    pushed = _stream_events(container, uid)
    assert [e["kind"] for e in pushed[len(types):]] == ["notification.muted"] * len(types)
    assert {e["type"] for e in pushed[len(types):]} == set(types)


def test_an_error_level_is_stored_even_with_the_bell_off(client):
    test_client, container = client
    uid = _user_id(test_client)
    _set_bell(test_client, "tracking", False)
    note = _notify(container, uid, type="tracking.failed", level="error", title="t")
    assert note is not None
    assert [n["type"] for n in test_client.get("/api/v1/me/notifications").json()["items"]] == ["tracking.failed"]


def test_a_kind_without_a_saved_choice_is_stored(client):
    test_client, container = client
    uid = _user_id(test_client)
    # The person turned the bell off for tracking but has no choice for quality.
    _set_bell(test_client, "tracking", False)
    note = _notify(container, uid, type="quality.completed", title="t")
    assert note is not None
    assert [n["type"] for n in test_client.get("/api/v1/me/notifications").json()["items"]] == ["quality.completed"]


def test_a_preference_read_failure_stores_the_notification(client, monkeypatch):
    test_client, container = client
    uid = _user_id(test_client)

    async def boom(user_id):
        raise ConnectionError("the table is down")

    monkeypatch.setattr(container.services["user"], "get_preferences", boom)
    note = _notify(container, uid, type="publish.completed", title="t")
    assert note is not None
    assert [n["type"] for n in test_client.get("/api/v1/me/notifications").json()["items"]] == ["publish.completed"]


def test_reanchor_notifications_are_always_stored(client):
    # ``reanchor`` has no preference kind of its own: whatever the choices, it is stored.
    test_client, container = client
    uid = _user_id(test_client)
    _set_bell(test_client, "tracking", False)
    note = _notify(container, uid, type="reanchor.completed", title="t")
    assert note is not None
    assert [n["type"] for n in test_client.get("/api/v1/me/notifications").json()["items"]] == ["reanchor.completed"]


# -- the publish producer ---------------------------------------------------


def test_a_publish_with_the_bell_off_still_pushes_a_refresh_event_for_its_source(env):
    test_client, container = env
    from occiplab_api.tests.test_versions_api import _publish, _wait_ready

    uid = _user_id(test_client)
    container.events = EventPublisher(InMemoryStreams())
    _set_bell(test_client, "publish", False)
    version = _publish(test_client, name="first").json()
    _wait_ready(test_client, version["versionId"])
    # The notification is not stored (the bell is off), but the refresh event carries its source.
    assert test_client.get("/api/v1/me/notifications").json()["items"] == []
    muted = _wait_for_muted(container, uid, "publish.completed")
    assert muted["source"]["jobId"] == PUB_JOB
    assert muted["source"]["versionId"] == version["versionId"]
    assert muted["source"]["datasetId"]