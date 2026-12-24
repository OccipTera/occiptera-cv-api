"""Authentication package: user identity service (and, in later stages,
claim validation and the auth routes)."""

from occiplab_api.auth.service import (
    USER_COUNTER_NAME,
    USER_ID_BASE,
    UserNotFoundError,
    UserService,
    UserSuspendedError,
)

__all__ = [
    "UserService",
    "UserNotFoundError",
    "UserSuspendedError",
    "USER_COUNTER_NAME",
    "USER_ID_BASE",
]
