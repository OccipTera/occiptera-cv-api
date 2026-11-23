"""User identity service (plan AUTH-USER-MANAGEMENT-PLAN.md §2.4/§2.5).

Resolves a verified external identity to an internal ``User``, creating the
account on first sight (open registration). All table I/O goes through the
repositories and runs in a worker thread (the azure SDK is synchronous).

Duplicate-registration safety: Table Storage has no unique constraints, so
the ``(issuer, subject)`` mapping is created with a plain create and the
409-conflict path re-reads the winner's row (the loser's just-allocated user
id is discarded, leaving at most one harmless orphaned ``Users`` row).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

from azure.core.exceptions import HttpResponseError, ResourceExistsError

from cvf_core.auth.pipeline import UserSuspendedError as _SharedUserSuspendedError
from cvf_core.domain.models import (
    USER_STATUS_ACTIVE,
    USER_STATUS_SUSPENDED,
    ExternalIdentity,
    User,
    _now_iso,
)
from cvf_core.settings.tunables import get_tunables
from foundry_api.audit import audit
from foundry_api.storage import entities

logger = logging.getLogger(__name__)

# Counter name + base for internal user ids (1000+ keeps them distinct from
# the job-id space, which starts at 1001 by convention).
USER_COUNTER_NAME = "user"
USER_ID_BASE = 1000


class UserNotFoundError(LookupError):
    """An internal user id does not exist."""


class UserSuspendedError(_SharedUserSuspendedError):
    """The resolved user is suspended and may not access protected features.

    Subclasses the shared ``cvf_core.auth`` exception so the shared auth
    pipeline's 403 path (and the Log Gateway's) recognize it.
    """


LAST_LOGIN_WRITE_INTERVAL_SECONDS = 3600
# The per-process identity cache is bounded: once it grows past this many
# entries a sweep drops expired ones (and, if still over, the oldest).
USER_CACHE_MAX_ENTRIES = 5_000


def _last_login_is_stale(value: str | None) -> bool:
    """True when the stored last-login stamp is missing or older than the
    throttle window (a write on every request made every GET a table write)."""
    if not value:
        return True
    try:
        previous = datetime.fromisoformat(value)
    except ValueError:
        return True
    if previous.tzinfo is None:
        previous = previous.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - previous).total_seconds() >= LAST_LOGIN_WRITE_INTERVAL_SECONDS


class UserService:
    def __init__(self, container: Any) -> None:
        self._container = container
        self._user_repo = container.user_repo
        self._identity_repo = container.user_identity_repo
        self._counter_repo = container.counter_repo
        self._settings = container.settings
        # (issuer, subject) -> (user, monotonic expiry). Resolving a user is
        # three table operations; doing it on every request (every video
        # Range chunk and thumbnail included) dominated request cost.
        self._user_cache: dict[tuple[str, str], tuple[User, float]] = {}

    # -- resolve / register ------------------------------------------------

    async def resolve_or_create(self, identity: ExternalIdentity) -> User:
        """Return the internal user for ``identity``, creating it on first use.

        Raises ``UserSuspendedError`` when the resolved account is suspended.
        """
        ttl = get_tunables().user_cache_ttl_seconds
        key = (identity.issuer, identity.subject)
        cached = self._user_cache.get(key) if ttl > 0 else None
        if cached is not None and cached[1] > time.monotonic():
            user = replace(cached[0])
        else:
            user = await asyncio.to_thread(self._resolve_or_create_sync, identity)
            if ttl > 0:
                self._user_cache[key] = (replace(user), time.monotonic() + ttl)
                if len(self._user_cache) > USER_CACHE_MAX_ENTRIES:
                    self._sweep_user_cache()
        if not user.is_active:
            audit("auth.suspended", user=user.user_id)
            raise UserSuspendedError(
                f"User {user.user_id} is suspended"
            )
        return user

    def _resolve_or_create_sync(self, identity: ExternalIdentity) -> User:
        # 1. Existing mapping? (the common returning-user path)
        row = self._identity_repo.get(identity.issuer, identity.subject)
        if row is not None:
            user = self._require_user(int(row.get("userId", 0) or 0))
            self._touch_last_login(user)
            return user

        # 2. First sight: allocate an id, create the user, then the mapping.
        user_id = self._counter_repo.allocate(USER_COUNTER_NAME, USER_ID_BASE)
        stamp = _now_iso()
        user = User(
            user_id=user_id,
            display_name=identity.name or identity.email or f"user-{user_id}",
            email=identity.email,
            status=USER_STATUS_ACTIVE,
            created_at=stamp,
            updated_at=stamp,
            last_login_at=stamp,
        )
        self._user_repo.create(entities.user_to_entity(user))

        try:
            self._identity_repo.create(
                entities.identity_to_entity(identity, user_id)
            )
        except (ResourceExistsError, HttpResponseError) as exc:
            # A concurrent first-login won the mapping race. Use the winner's
            # user; ours is orphaned (harmless, see module docstring).
            if getattr(exc, "status_code", None) == 409 or isinstance(
                exc, ResourceExistsError
            ):
                logger.warning(
                    "Identity create conflict for %s/%s — adopting the "
                    "concurrent winner (orphaned user id %d)",
                    identity.issuer,
                    identity.subject,
                    user_id,
                )
                row = self._identity_repo.get(identity.issuer, identity.subject)
                if row is not None:
                    return self._require_user(int(row.get("userId", 0) or 0))
            raise

        logger.info("Created user %d for identity %s/%s", user_id, identity.issuer, identity.subject)
        audit("auth.signup", user=user_id)
        return user

    # -- queries -----------------------------------------------------------

    async def get(self, user_id: int) -> User:
        user = await asyncio.to_thread(self._get_user, user_id)
        if user is None:
            raise UserNotFoundError(f"User {user_id} does not exist")
        return user

    def _get_user(self, user_id: int) -> User | None:
        row = self._user_repo.get(user_id)
        if row is None:
            return None
        return entities.user_from_entity(row)

    def _require_user(self, user_id: int) -> User:
        """Like ``_get_user`` but a dangling identity mapping is an error,
        not a ``None`` that crashes the caller."""
        user = self._get_user(user_id)
        if user is None:
            raise UserNotFoundError(f"User {user_id} does not exist")
        return user

    # -- profile / status --------------------------------------------------

    def _invalidate_cached_user(self, user_id: int) -> None:
        for key in [k for k, (u, _) in self._user_cache.items() if u.user_id == user_id]:
            self._user_cache.pop(key, None)

    def _sweep_user_cache(self) -> None:
        """Bound the cache: drop expired entries, then the oldest if still over."""
        now = time.monotonic()
        expired = [k for k, (_, expiry) in self._user_cache.items() if expiry <= now]
        for key in expired:
            del self._user_cache[key]
        while len(self._user_cache) > USER_CACHE_MAX_ENTRIES:
            oldest = min(self._user_cache, key=lambda k: self._user_cache[k][1])
            del self._user_cache[oldest]

    async def update_profile(
        self, user_id: int, display_name: str | None = None
    ) -> User:
        """Update the permitted profile fields (display name)."""
        self._invalidate_cached_user(user_id)
        return await asyncio.to_thread(
            self._update_profile_sync, user_id, display_name
        )

    async def get_preferences(self, user_id: int) -> dict[str, Any]:
        """The user's saved interface preferences (empty when none were saved)."""
        row = await asyncio.to_thread(self._user_repo.get, user_id)
        if row is None:
            raise UserNotFoundError(f"User {user_id} does not exist")
        try:
            value = json.loads(row.get("preferences") or "{}")
        except (TypeError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}

    async def set_preferences(self, user_id: int, preferences: dict[str, Any]) -> dict[str, Any]:
        """Replace the user's preferences with ``preferences`` (the caller merges)."""
        text = json.dumps(preferences, separators=(",", ":"), sort_keys=True)
        if len(text) > 16_000:
            raise ValueError("preferences are too large")
        row = await asyncio.to_thread(self._user_repo.get, user_id)
        if row is None:
            raise UserNotFoundError(f"User {user_id} does not exist")
        entity = {"PartitionKey": row["PartitionKey"], "RowKey": row["RowKey"], "preferences": text}
        await asyncio.to_thread(self._user_repo.update, entity)
        return preferences

    def _update_profile_sync(
        self, user_id: int, display_name: str | None
    ) -> User:
        row = self._user_repo.get(user_id)
        if row is None:
            raise UserNotFoundError(f"User {user_id} does not exist")
        user = entities.user_from_entity(row)
        if display_name is not None:
            name = display_name.strip()
            if not name:
                raise ValueError("display_name must not be empty")
            user.display_name = name
        user.updated_at = _now_iso()
        self._user_repo.update(entities.user_to_entity(user))
        return user

    async def set_status(self, user_id: int, status: str) -> User:
        """Set the account status (``active`` / ``suspended``)."""
        if status not in (USER_STATUS_ACTIVE, USER_STATUS_SUSPENDED):
            raise ValueError(f"Invalid status: {status}")
        self._invalidate_cached_user(user_id)
        return await asyncio.to_thread(self._set_status_sync, user_id, status)

    def _set_status_sync(self, user_id: int, status: str) -> User:
        row = self._user_repo.get(user_id)
        if row is None:
            raise UserNotFoundError(f"User {user_id} does not exist")
        user = entities.user_from_entity(row)
        user.status = status
        user.updated_at = _now_iso()
        self._user_repo.update(entities.user_to_entity(user))
        return user

    # -- local dev ---------------------------------------------------------

    async def resolve_dev_user(self) -> User:
        """Resolve (creating on first use) the fixed local-dev identity.

        Used only when ``AUTH_MODE=disabled`` (plan §2.3 Mode A). The dev
        identity uses the synthetic issuer ``local-dev`` so its rows are
        distinguishable from real users.
        """
        dev = self._settings.auth.dev_user
        identity = ExternalIdentity(
            issuer="local-dev",
            subject=dev,
            provider="local",
            email=f"{dev}@local",
            name="Local Dev",
        )
        return await self.resolve_or_create(identity)

    # -- internals ---------------------------------------------------------

    def _touch_last_login(self, user: User) -> None:
        if not _last_login_is_stale(user.last_login_at):
            return
        user.last_login_at = _now_iso()
        audit("auth.signin", user=user.user_id)
        try:
            self._user_repo.update(entities.user_to_entity(user))
        except Exception:  # noqa: BLE001 - last-login is best-effort
            logger.debug("Could not update last_login_at for user %d", user.user_id)


__all__ = [
    "UserService",
    "UserNotFoundError",
    "UserSuspendedError",
    "USER_COUNTER_NAME",
    "USER_ID_BASE",
]
