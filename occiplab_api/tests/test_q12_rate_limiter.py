"""Q12 Fix 1: the rate limiter's per-caller hit table must not grow without bound.

The ``_hits`` dict is keyed by (who, bucket) and used to be a plain
``defaultdict`` whose keys were never removed, so a caller (or a NAT/cloud front
with rotating source IPs) sending one request from many distinct ids grew it for
the life of the process. This proves the memory is bounded and that the limiting
behaviour is unchanged.
"""

import time

from occiplab_api.api.hardening import RateLimitMiddleware


def _middleware():
    # app is unused by _check; pass None.
    return RateLimitMiddleware(None, read_per_minute=100, write_per_minute=100)


def test_idle_keys_are_dropped_and_limiting_survives(monkeypatch):
    mw = _middleware()
    clock = {"now": 1000.0}
    monkeypatch.setattr(time, "monotonic", lambda: clock["now"])

    # 5,000 distinct callers, one hit each, all inside the window.
    for i in range(5000):
        assert mw._check(f"ip:{i}", "read", 100) is None
    assert len(mw._hits) == 5000

    # Advance the clock past the window so every hit is now stale.
    clock["now"] += 61.0

    # New callers; the 6000th check is a periodic sweep (every 1000th check).
    for i in range(1, 1001):
        mw._check(f"ip:new-{i}", "read", 100)
    # The 5,000 stale keys are gone; only the fresh callers remain.
    assert len(mw._hits) <= 1000, f"expected a bounded table, got {len(mw._hits)}"
    assert ("ip:0", "read") not in mw._hits  # a stale key was dropped
    assert ("ip:new-1000", "read") in mw._hits

    # Limiting still works for a single caller after the sweep: fill the window,
    # then the next hit is rejected with a positive Retry-After.
    clock["now"] = 2000.0
    for _ in range(100):
        assert mw._check("ip:limited", "read", 100) is None
    retry_after = mw._check("ip:limited", "read", 100)
    assert retry_after is not None and retry_after >= 1


def test_over_10k_keys_triggers_a_sweep(monkeypatch):
    mw = _middleware()
    clock = {"now": 1000.0}
    monkeypatch.setattr(time, "monotonic", lambda: clock["now"])

    # Push the table past the 10,000-key threshold with fresh hits.
    for i in range(10_500):
        mw._check(f"ip:{i}", "read", 100)
    assert len(mw._hits) > 10_000

    clock["now"] += 61.0  # everything is now stale
    mw._check("ip:fresh", "read", 100)  # len > 10k forces a sweep
    # All stale keys are dropped; only the fresh one survives.
    assert len(mw._hits) <= 2, f"expected a small table, got {len(mw._hits)}"
    assert ("ip:fresh", "read") in mw._hits
