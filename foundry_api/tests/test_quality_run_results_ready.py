"""A quality-check run is reported done only once its results can be read.

The worker's completion marks the run COMPLETED, and only afterwards does the API store the
results. A client that saw COMPLETED and listed the flagged frames straight away could get an
empty list (this made one endpoint test fail about one run in six).
"""

import asyncio
from datetime import timedelta
from types import SimpleNamespace

from foundry_api.api.v1 import quality
from foundry_api.dispatch.messages import JobKind
from foundry_api.dispatch.runs import RunState, utcnow

ATTEMPT = "q-123"


class _Runs:
    def __init__(self, finished_ago: float = 1.0) -> None:
        self.run = SimpleNamespace(
            kind=JobKind.QUALITY_RUN, state=RunState.COMPLETED, attempt_id=ATTEMPT, progress=100.0,
            finished_at=utcnow() - timedelta(seconds=finished_ago),
        )

    async def get(self, job_id, check_id):
        return self.run


class _Quality:
    def __init__(self, entry) -> None:
        self.entry = entry

    async def get_reannotation(self, job_id):
        return self.entry


def _view(entry, finished_ago: float = 1.0):
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(
        container=SimpleNamespace(services={"runs": _Runs(finished_ago)}))))
    original = quality.get_quality_service
    quality.get_quality_service = lambda _request: _Quality(entry)
    try:
        return asyncio.run(quality.get_quality_check("1001", ATTEMPT, request, user=None))
    finally:
        quality.get_quality_service = original


STORED = {"runId": ATTEMPT, "summary": {"flaggedFrames": 1}, "issues": [{"frameId": "000001"}]}


def test_a_completed_run_whose_results_are_not_stored_yet_is_still_running():
    view = _view(None)
    assert view.state == "RUNNING" and view.issue_count is None


def test_results_left_by_an_earlier_check_do_not_count_as_this_runs():
    view = _view({**STORED, "runId": "q-older"})
    assert view.state == "RUNNING"


def test_a_completed_run_with_its_results_stored_is_done():
    view = _view(STORED)
    assert view.state == "COMPLETED" and view.issue_count == 1 and view.summary == {"flaggedFrames": 1}


def test_results_that_never_arrive_end_in_failure_instead_of_waiting_forever():
    view = _view(None, finished_ago=quality.RESULT_WAIT_SECONDS + 5)
    assert view.state == "FAILED" and view.error
