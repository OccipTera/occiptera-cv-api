"""Per-user interface preferences (plan 09): saved server-side, merged on PATCH."""

from fastapi.testclient import TestClient


def _client(fake_container):
    from foundry_api.main import app

    return TestClient(app)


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
