"""REALTIME_BACKEND picks where the live streams live: Redis (default) or this process (no Redis needed)."""

from occiplab_api.config import load_settings
from occiplab_api.config.container import build_container
from occiplab_api.realtime.streams import InMemoryStreams


def test_default_backend_is_redis(monkeypatch):
    monkeypatch.delenv("REALTIME_BACKEND", raising=False)
    assert load_settings().realtime_backend == "redis"


def test_memory_backend_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("REALTIME_BACKEND", " Memory ")
    assert load_settings().realtime_backend == "memory"


def test_unknown_value_falls_back_to_redis(monkeypatch):
    monkeypatch.setenv("REALTIME_BACKEND", "nonsense")
    assert load_settings().realtime_backend == "redis"


def test_memory_backend_gives_the_container_live_streams_without_redis(monkeypatch):
    monkeypatch.setenv("REALTIME_ENABLED", "true")
    monkeypatch.setenv("REALTIME_BACKEND", "memory")
    monkeypatch.setenv("CACHE_ENABLED", "false")
    container = build_container(load_settings())
    assert container.events is not None and container.realtime_hub is not None
    assert isinstance(container.events.backend, InMemoryStreams)
