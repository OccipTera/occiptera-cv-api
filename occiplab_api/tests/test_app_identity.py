"""The API names itself OccipLab wherever a person reads its name."""

from fastapi.testclient import TestClient


def test_the_app_title_is_occip_lab_api(fake_container):
    from occiplab_api.main import app

    assert app.title == "OccipLab API"


def test_the_root_message_names_the_api(fake_container):
    from occiplab_api.main import app

    with TestClient(app) as client:
        assert client.get("/").json() == {"message": "OccipLab API"}