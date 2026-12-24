import asyncio
import time

from occiplab_api.loop_lag import LoopLagProbe


def test_blocking_the_loop_shows_up_as_lag():
    async def go():
        probe = LoopLagProbe(interval=0.01)
        task = asyncio.create_task(probe.run())
        await asyncio.sleep(0.1)
        quiet = probe.summary()["maxMs"]
        time.sleep(0.2)  # blocks the loop, as sync work in a handler would
        await asyncio.sleep(0.05)
        task.cancel()
        return quiet, probe.summary()

    quiet, after = asyncio.run(go())
    assert quiet < 50
    assert after["maxMs"] >= 150


def test_ready_reports_the_lag(fake_container):
    from fastapi.testclient import TestClient

    from occiplab_api.main import app

    with TestClient(app) as client:
        body = client.get("/health/ready").json()
    assert set(body["eventLoopLag"]) == {"p50Ms", "p99Ms", "maxMs"}
