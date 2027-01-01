"""Per-user interface preferences: saved server-side, merged on PATCH."""

import json

from fastapi.testclient import TestClient

from occiplab_api.tests.test_compute_api_routes import (
    env,  # noqa: F401  (a reader test needs the compute router mounted)
)


def _client(fake_container):
    from occiplab_api.main import app

    return TestClient(app)


def _save_raw(fake_container, test_client, preferences) -> None:
    """Put a raw saved preferences value into the store, the way a newer API would have written it."""
    uid = int(test_client.get("/api/v1/me").json()["userId"])
    fake_container.user_repo.update({"RowKey": str(uid), "preferences": json.dumps(preferences)})


def test_preferences_start_empty_then_merge(fake_container):
    with _client(fake_container) as c:
        assert c.get("/api/v1/me/preferences").json() == {}
        assert c.patch("/api/v1/me/preferences", json={"theme": "dark"}).json() == {"theme": "dark"}
        res = c.patch("/api/v1/me/preferences", json={"terminalDockCollapsed": True,
                                                       "trainingDefaults": {"epochs": 20}})
        assert res.json() == {"theme": "dark", "terminalDockCollapsed": True, "trainingDefaults": {"epochs": 20}}
        assert c.get("/api/v1/me/preferences").json()["theme"] == "dark"


def test_preferences_survive_a_profile_rename(fake_container):
    with _client(fake_container) as c:
        c.patch("/api/v1/me/preferences", json={"theme": "light"})
        assert c.patch("/api/v1/me", json={"displayName": "New Name"}).status_code == 200
        assert c.get("/api/v1/me/preferences").json() == {"theme": "light"}


def test_invalid_preferences_are_rejected(fake_container):
    with _client(fake_container) as c:
        for body in ({"theme": "neon"}, {"classPalette": ["red"]}, {"unknown": 1},
                     {"trainingDefaults": {"epochs": 0}}, {"classPalette": ["#000000"] * 33}):
            assert c.patch("/api/v1/me/preferences", json=body).status_code == 422, body


def test_side_panel_is_saved_read_back_and_kept_by_a_later_patch(fake_container):
    with _client(fake_container) as c:
        assert c.patch("/api/v1/me/preferences", json={"sidePanel": "collapsed"}).json() == {"sidePanel": "collapsed"}
        assert c.get("/api/v1/me/preferences").json() == {"sidePanel": "collapsed"}
        # A later PATCH of another field keeps it.
        assert c.patch("/api/v1/me/preferences", json={"theme": "dark"}).json() == {"sidePanel": "collapsed", "theme": "dark"}
        assert c.patch("/api/v1/me/preferences", json={"sidePanel": "sideways"}).status_code == 422


def test_pinned_tools_replaces_the_saved_list_and_an_empty_one_clears_it(fake_container):
    with _client(fake_container) as c:
        assert c.patch("/api/v1/me/preferences", json={"pinnedTools": ["train", "compare"]}).json() == {"pinnedTools": ["train", "compare"]}
        assert c.get("/api/v1/me/preferences").json() == {"pinnedTools": ["train", "compare"]}
        # A later PATCH of another field keeps the pins; a new list replaces them, it is not appended to.
        assert c.patch("/api/v1/me/preferences", json={"theme": "dark"}).json() == {"pinnedTools": ["train", "compare"], "theme": "dark"}
        assert c.patch("/api/v1/me/preferences", json={"pinnedTools": ["export"]}).json() == {"pinnedTools": ["export"], "theme": "dark"}
        # An empty list is a real value: it clears the pins.
        assert c.patch("/api/v1/me/preferences", json={"pinnedTools": []}).json() == {"pinnedTools": [], "theme": "dark"}
        assert c.get("/api/v1/me/preferences").json() == {"pinnedTools": [], "theme": "dark"}
        for body in ({"pinnedTools": ["train", "train"]}, {"pinnedTools": ["train", "evaluate", "export", "try"]},
                     {"pinnedTools": ["nope"]}):
            assert c.patch("/api/v1/me/preferences", json=body).status_code == 422, body


def test_run_first_is_saved_read_back_and_kept_by_a_later_patch(fake_container):
    with _client(fake_container) as c:
        assert c.patch("/api/v1/me/preferences", json={"runFirst": "machine"}).json() == {"runFirst": "machine"}
        assert c.get("/api/v1/me/preferences").json() == {"runFirst": "machine"}
        # A later PATCH of another field keeps it.
        assert c.patch("/api/v1/me/preferences", json={"sidePanel": "open"}).json() == {"runFirst": "machine", "sidePanel": "open"}
        assert c.patch("/api/v1/me/preferences", json={"runFirst": "sometimes"}).status_code == 422


def test_notifications_merge_by_kind(fake_container):
    with _client(fake_container) as c:
        body = c.patch("/api/v1/me/preferences",
                       json={"notifications": {"tracking": {"bell": True, "browser": False}}}).json()
        assert body == {"notifications": {"tracking": {"bell": True, "browser": False}}}
        # A later PATCH of another kind keeps the first one.
        body = c.patch("/api/v1/me/preferences",
                       json={"notifications": {"training": {"bell": False, "browser": True}}}).json()
        assert body == {"notifications": {"tracking": {"bell": True, "browser": False},
                                          "training": {"bell": False, "browser": True}}}
        # A sent kind replaces that kind's object.
        body = c.patch("/api/v1/me/preferences",
                       json={"notifications": {"tracking": {"bell": False, "browser": True}}}).json()
        assert body["notifications"]["tracking"] == {"bell": False, "browser": True}
        assert body["notifications"]["training"] == {"bell": False, "browser": True}
        for body in ({"notifications": {"nope": {"bell": True, "browser": True}}},
                     {"notifications": {"tracking": {"bell": True, "browser": True, "extra": 1}}},
                     {"notifications": {"tracking": {"bell": "yes", "browser": True}}},
                     {"notifications": {"tracking": {"bell": True}}}):
            assert c.patch("/api/v1/me/preferences", json=body).status_code == 422, body


def test_a_broken_saved_row_is_read_without_an_error(fake_container):
    with _client(fake_container) as c:
        _save_raw(fake_container, c, {
            "activitySeenAt": "2026-01-01T00:00:00+00:00",  # an unknown top-level field (the legacy one)
            "theme": "neon",                                   # a broken value
            "classPalette": ["red"],                              # a broken value
            "trainingDefaults": {"epochs": 0, "batchSize": 8},     # a bad entry beside a good one
            "terminalDockCollapsed": "maybe",                       # a broken value
            "computeTargets": {"nope.run": "cloud", "tracking.run": "cloud"},  # a bad entry beside a good one
            "sidePanel": "sideways",                                # a broken value
            "pinnedTools": ["train", "train"],                       # a broken value (duplicates)
            "runFirst": "sometimes",                                  # a broken value
            "notifications": {"nope": {"bell": True, "browser": True},  # a bad kind beside a good one
                              "tracking": {"bell": True, "browser": False, "extra": 1}},  # an extra key in a good kind
        })
        got = c.get("/api/v1/me/preferences")
        assert got.status_code == 200
        assert got.json() == {"computeTargets": {"tracking.run": "cloud"},
                              "notifications": {"tracking": {"bell": True, "browser": False}},
                              "trainingDefaults": {"batchSize": 8}}
        patched = c.patch("/api/v1/me/preferences", json={"theme": "light"})
        assert patched.status_code == 200
        assert patched.json() == {"theme": "light", "computeTargets": {"tracking.run": "cloud"},
                                  "notifications": {"tracking": {"bell": True, "browser": False}},
                                  "trainingDefaults": {"batchSize": 8}}


def test_a_non_dict_saved_value_is_dropped(fake_container):
    with _client(fake_container) as c:
        _save_raw(fake_container, c, {"computeTargets": "machine", "notifications": "off", "theme": "dark"})
        assert c.get("/api/v1/me/preferences").json() == {"theme": "dark"}


def test_a_reader_tolerates_a_broken_saved_row(env):
    client, container, _ = env
    _save_raw(container, client, {"computeTargets": "machine"})
    res = client.get("/api/v1/compute/targets", params={"kind": "tracking.run"})
    assert res.status_code == 200
    assert res.json()["default"] == "cloud"
