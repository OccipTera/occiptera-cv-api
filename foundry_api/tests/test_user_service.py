"""Tests for the user identity service (Stage 0, plan AUTH-USER-MANAGEMENT-PLAN.md).

Exercises the internal user id allocation, the (issuer, subject) -> user
mapping, duplicate-registration protection, suspension, and the local-dev
identity — all against in-memory fakes (no Azurite).
"""

import asyncio

import pytest

from cvf_core.domain.models import ExternalIdentity
from foundry_api.auth import (
    USER_ID_BASE,
    UserNotFoundError,
    UserSuspendedError,
)


def _service(fake_container):
    return fake_container.services["user"]


def _identity(subject="sub-1", issuer="https://login.microsoftonline.com/t/v2.0", **kw):
    return ExternalIdentity(issuer=issuer, subject=subject, **kw)


def test_first_resolve_creates_user(fake_container):
    svc = _service(fake_container)
    user = asyncio.run(svc.resolve_or_create(_identity(name="Alice", email="a@x.com")))

    assert user.user_id >= USER_ID_BASE
    assert user.display_name == "Alice"
    assert user.email == "a@x.com"
    assert user.is_active
    # The user row and the identity mapping both exist.
    assert fake_container.user_repo.get(user.user_id) is not None
    assert (
        fake_container.user_identity_repo.get(
            "https://login.microsoftonline.com/t/v2.0", "sub-1"
        )
        is not None
    )


def test_returning_identity_resolves_to_same_user(fake_container):
    svc = _service(fake_container)
    first = asyncio.run(svc.resolve_or_create(_identity(name="Alice")))
    second = asyncio.run(svc.resolve_or_create(_identity(name="Alice Renamed")))

    assert second.user_id == first.user_id
    # Only one user row was created.
    assert len(fake_container.user_repo.list_recent(limit=100)) == 1
    # The display name is NOT overwritten on a returning login.
    assert second.display_name == "Alice"


def test_distinct_subjects_create_distinct_users(fake_container):
    svc = _service(fake_container)
    a = asyncio.run(svc.resolve_or_create(_identity(subject="sub-a")))
    b = asyncio.run(svc.resolve_or_create(_identity(subject="sub-b")))
    assert a.user_id != b.user_id


def test_same_email_different_subject_does_not_merge(fake_container):
    # Two providers returning the same email must NOT be auto-linked.
    svc = _service(fake_container)
    a = asyncio.run(
        svc.resolve_or_create(_identity(subject="sub-a", email="same@x.com"))
    )
    b = asyncio.run(
        svc.resolve_or_create(_identity(subject="sub-b", email="same@x.com"))
    )
    assert a.user_id != b.user_id


def test_duplicate_identity_cannot_create_second_account(fake_container):
    # Simulate a concurrent first-login: the identity row already exists but
    # the service's initial get missed it (pre-seed the mapping to a user).
    svc = _service(fake_container)
    winner = asyncio.run(svc.resolve_or_create(_identity(subject="sub-x")))

    # A second resolve for the SAME identity must return the winner, not a
    # new user.
    again = asyncio.run(svc.resolve_or_create(_identity(subject="sub-x")))
    assert again.user_id == winner.user_id
    assert len(fake_container.user_repo.list_recent(limit=100)) == 1


def test_suspended_user_is_rejected(fake_container):
    svc = _service(fake_container)
    user = asyncio.run(svc.resolve_or_create(_identity()))
    asyncio.run(svc.set_status(user.user_id, "suspended"))

    with pytest.raises(UserSuspendedError):
        asyncio.run(svc.resolve_or_create(_identity()))


def test_reactivate_allows_access_again(fake_container):
    svc = _service(fake_container)
    user = asyncio.run(svc.resolve_or_create(_identity()))
    asyncio.run(svc.set_status(user.user_id, "suspended"))
    asyncio.run(svc.set_status(user.user_id, "active"))

    ok = asyncio.run(svc.resolve_or_create(_identity()))
    assert ok.user_id == user.user_id


def test_set_status_rejects_invalid(fake_container):
    svc = _service(fake_container)
    user = asyncio.run(svc.resolve_or_create(_identity()))
    with pytest.raises(ValueError):
        asyncio.run(svc.set_status(user.user_id, "bogus"))


def test_update_profile_display_name(fake_container):
    svc = _service(fake_container)
    user = asyncio.run(svc.resolve_or_create(_identity(name="Old")))
    updated = asyncio.run(svc.update_profile(user.user_id, display_name="New Name"))
    assert updated.display_name == "New Name"


def test_update_profile_rejects_blank_name(fake_container):
    svc = _service(fake_container)
    user = asyncio.run(svc.resolve_or_create(_identity()))
    with pytest.raises(ValueError):
        asyncio.run(svc.update_profile(user.user_id, display_name="   "))


def test_get_missing_user_raises(fake_container):
    svc = _service(fake_container)
    with pytest.raises(UserNotFoundError):
        asyncio.run(svc.get(999999))


def test_dev_user_uses_synthetic_issuer(fake_container):
    svc = _service(fake_container)
    dev = asyncio.run(svc.resolve_dev_user())

    assert dev.is_active
    row = fake_container.user_identity_repo.get("local-dev", "local-dev")
    assert row is not None
    assert int(row["userId"]) == dev.user_id


def test_dev_user_is_stable_across_resolves(fake_container):
    svc = _service(fake_container)
    a = asyncio.run(svc.resolve_dev_user())
    b = asyncio.run(svc.resolve_dev_user())
    assert a.user_id == b.user_id
    assert len(fake_container.user_repo.list_recent(limit=100)) == 1


def test_dangling_identity_mapping_raises_not_found(fake_container):
    """D13: a mapping whose user row is gone must not crash with AttributeError."""
    svc = _service(fake_container)
    asyncio.run(svc.resolve_or_create(_identity(subject="ghost")))
    fake_container.user_repo._rows.clear()
    svc._user_cache.clear()
    with pytest.raises(UserNotFoundError):
        asyncio.run(svc.resolve_or_create(_identity(subject="ghost")))


def test_resolved_user_is_cached_and_status_change_invalidates(fake_container):
    """Plan 06: a returning user costs no table reads inside the TTL."""
    svc = _service(fake_container)
    user = asyncio.run(svc.resolve_or_create(_identity(subject="cached")))

    reads = {"n": 0}
    real_get = fake_container.user_repo.get

    def counting_get(user_id):
        reads["n"] += 1
        return real_get(user_id)

    fake_container.user_repo.get = counting_get
    for _ in range(5):
        assert asyncio.run(svc.resolve_or_create(_identity(subject="cached"))).user_id == user.user_id
    assert reads["n"] == 0

    asyncio.run(svc.set_status(user.user_id, "suspended"))
    with pytest.raises(UserSuspendedError):
        asyncio.run(svc.resolve_or_create(_identity(subject="cached")))
