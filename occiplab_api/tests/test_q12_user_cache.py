"""Q12 Fix 3: the per-process user cache must be bounded.

``UserService._user_cache`` kept one entry per distinct user for the life of the
process. This proves the sweep drops expired entries (and, if still over the
cap, the oldest) so the size stays bounded and a recent entry survives.
"""

import time

from cvf_core.auth.models import User
from occiplab_api.auth.service import USER_CACHE_MAX_ENTRIES


def _user(user_id):
    return User(user_id=user_id, display_name=f"user-{user_id}")


def test_sweep_bounds_the_cache_and_keeps_recent(fake_container, monkeypatch):
    svc = fake_container.services["user"]
    clock = {"now": 1000.0}
    monkeypatch.setattr(time, "monotonic", lambda: clock["now"])

    # Insert 5,000 old entries (already expired) and 1,000 fresh ones (written
    # now, expiring 60 s from now).
    for i in range(5000):
        key = ("https://login.microsoftonline.com/t/v2.0", f"old-{i}")
        svc._user_cache[key] = (_user(1000 + i), clock["now"] - 1.0)  # already expired
    for i in range(1000):
        key = ("https://login.microsoftonline.com/t/v2.0", f"sub-{i}")
        svc._user_cache[key] = (_user(6000 + i), clock["now"] + 60.0)
    assert len(svc._user_cache) == 6000

    svc._sweep_user_cache()

    # The size is bounded by the cap: the 5,000 expired entries were dropped,
    # leaving the 1,000 fresh ones.
    assert len(svc._user_cache) == 1000
    # A recent entry survives.
    assert ("https://login.microsoftonline.com/t/v2.0", "sub-999") in svc._user_cache
    # An expired entry is gone.
    assert ("https://login.microsoftonline.com/t/v2.0", "old-0") not in svc._user_cache


def test_sweep_drops_oldest_when_all_fresh(fake_container, monkeypatch):
    svc = fake_container.services["user"]
    clock = {"now": 1000.0}
    monkeypatch.setattr(time, "monotonic", lambda: clock["now"])

    # 6,000 entries, all fresh (none expired).
    for i in range(6000):
        key = ("https://login.microsoftonline.com/t/v2.0", f"sub-{i}")
        svc._user_cache[key] = (_user(1000 + i), clock["now"] + 60.0)

    svc._sweep_user_cache()

    # Nothing expired, so the sweep drops the oldest until at the cap.
    assert len(svc._user_cache) == USER_CACHE_MAX_ENTRIES
    # The most recent entry survives; the oldest is dropped.
    assert ("https://login.microsoftonline.com/t/v2.0", "sub-5999") in svc._user_cache
    assert ("https://login.microsoftonline.com/t/v2.0", "sub-0") not in svc._user_cache
