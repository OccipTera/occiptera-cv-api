"""Q12 Fix 6: the repository's active-state list must match the state machine.

``run_repository.ACTIVE_STATES`` used to be a hand-maintained tuple that
duplicated (and could silently desync from) the state machine's notion of
non-terminal states. This proves it is derived from the state machine and stays
in lockstep: a new state added to the state machine is picked up automatically.
"""

from foundry_api.dispatch.state_machine import TERMINAL, RunState
from foundry_api.storage.repositories.run_repository import ACTIVE_STATES


def test_active_states_match_the_state_machine():
    """The repository's active states are exactly the non-terminal, non-DRAFT
    states the state machine knows about."""
    expected = frozenset(s.value for s in RunState if s not in TERMINAL and s is not RunState.DRAFT)
    assert set(ACTIVE_STATES) == expected
    # No duplicates, and the tuple is non-empty.
    assert len(ACTIVE_STATES) == len(set(ACTIVE_STATES))
    assert len(ACTIVE_STATES) > 0


def test_active_states_include_the_leased_and_waiting_states():
    """The states the reconciler and queue care about are all present."""
    for state in ("QUEUED", "STARTING", "RUNNING", "FINALIZING", "RETRYING", "CANCELLING"):
        assert state in ACTIVE_STATES, f"{state} missing from ACTIVE_STATES"
    # Terminal states and DRAFT are excluded.
    for state in ("COMPLETED", "FAILED", "CANCELLED", "DRAFT"):
        assert state not in ACTIVE_STATES, f"{state} should not be in ACTIVE_STATES"
