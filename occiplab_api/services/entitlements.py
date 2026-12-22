"""Whether an account may start a model of a tier.

Issue #212 (entitlements and billing) replaces this: until then every account
holds the ``free`` tier, so only free models may start.
"""

from __future__ import annotations

from cvf_core.domain.models import User


def allows(user: User, tier: str) -> bool:
    """True when the account may start a model of ``tier``. Issue #212 (entitlements and billing) replaces this."""
    return tier == "free"
