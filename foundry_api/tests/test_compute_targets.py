"""Resolving a start request's ``target`` to a placement (design 01 §4.1, rules 1 to 5)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from cvf_core.queue.messages import JobKind
from foundry_api.compute.placement import CLOUD, MACHINE, Placement
from foundry_api.compute.targets import (
    ComputeTarget,
    MachineNotFound,
    NoMachines,
    TargetNotAllowed,
    resolve_placement,
    to_http,
)


def machine(machine_id="AG1", pool="PL1", revoked=False, kinds=("tracking.run", "reanchor.run", "training.run")):
    return SimpleNamespace(connector_id=machine_id, pool_id=pool, revoked=revoked, kinds=list(kinds))


class FakeCompute:
    def __init__(self, machines):
        self._machines = machines

    async def list_machines(self, user_id):
        return self._machines

    def allowed_kinds_for(self, m):
        return m.kinds


def run(kind, target, machines=(), saved=None):
    return asyncio.run(resolve_placement(kind, target, 1, compute=FakeCompute(list(machines)), saved=saved))


def test_with_no_target_and_no_saved_choice_the_run_goes_to_the_cloud():
    assert run(JobKind.TRACKING_RUN, None, [machine()]) == Placement()


def test_a_saved_machine_choice_is_used_when_the_request_names_none():
    placed = run(JobKind.TRACKING_RUN, None, [machine()], saved="machine")
    assert placed == Placement(MACHINE, "PL1", "")


def test_an_explicit_cloud_beats_a_saved_machine_choice():
    assert run(JobKind.TRACKING_RUN, ComputeTarget(type="cloud"), [machine()], saved="machine") == Placement()


def test_a_machine_for_a_kind_that_never_runs_on_one_is_refused():
    with pytest.raises(TargetNotAllowed):
        run(JobKind.MEDIA_PROBE, ComputeTarget(type="machine"), [machine()])


def test_a_machine_id_that_is_not_the_users_or_was_removed_is_not_found():
    with pytest.raises(MachineNotFound):
        run(JobKind.TRACKING_RUN, ComputeTarget(type="machine", machine_id="AGX"), [machine()])
    with pytest.raises(MachineNotFound):
        run(JobKind.TRACKING_RUN, ComputeTarget(type="machine", machine_id="AG1"), [machine(revoked=True), machine("AG2")])


def test_a_machine_with_none_paired_is_a_conflict():
    with pytest.raises(NoMachines):
        run(JobKind.TRACKING_RUN, ComputeTarget(type="machine"), [])
    with pytest.raises(MachineNotFound):  # an id is looked up first: someone else's id is not found, with machines or without
        run(JobKind.TRACKING_RUN, ComputeTarget(type="machine", machine_id="AGX"), [])
    with pytest.raises(NoMachines):
        run(JobKind.TRACKING_RUN, ComputeTarget(type="machine"), [machine(revoked=True)])


def test_an_offline_machine_is_still_accepted_the_run_waits():
    placed = run(JobKind.TRACKING_RUN, ComputeTarget(type="machine", machine_id="AG1"), [machine()])
    assert placed == Placement(MACHINE, "PL1", "AG1")


def test_a_machine_that_switched_the_kind_off_is_refused_by_id_and_skipped_for_any():
    off = machine("AG1", kinds=("tracking.run",))
    on = machine("AG2", pool="PL1")
    with pytest.raises(TargetNotAllowed):
        run(JobKind.TRAINING_RUN, ComputeTarget(type="machine", machine_id="AG1"), [off])
    with pytest.raises(TargetNotAllowed):
        run(JobKind.TRAINING_RUN, ComputeTarget(type="machine"), [off])
    assert run(JobKind.TRAINING_RUN, ComputeTarget(type="machine"), [off, on]).type == MACHINE


def test_a_saved_choice_that_no_longer_works_falls_back_to_the_cloud_instead_of_failing():
    assert run(JobKind.TRACKING_RUN, None, [], saved="machine") == Placement(CLOUD)
    assert run(JobKind.TRACKING_RUN, None, [machine(revoked=True)], saved="machine") == Placement()


def test_machines_being_off_is_no_machines_not_a_crash():
    with pytest.raises(NoMachines):
        asyncio.run(resolve_placement(JobKind.TRACKING_RUN, ComputeTarget(type="machine"), 1, compute=None))


def test_the_http_answers_are_the_ones_the_code_table_maps():
    from foundry_api.api.problem import code_for

    cases = [(TargetNotAllowed(), 422, "compute.target_not_allowed"), (MachineNotFound(), 404, "compute.machine_not_found"),
             (NoMachines(), 409, "compute.no_machines")]
    for exc, status, code in cases:
        http = to_http(exc)
        assert http.status_code == status and code_for(status, http.detail) == code


def test_a_saved_machine_id_places_the_run_on_that_machine():
    machines = [machine(), machine("AG2", "PL2")]
    assert run(JobKind.TRACKING_RUN, None, machines, saved="machine:AG2") == Placement(MACHINE, "PL2", "AG2")


def test_a_saved_machine_id_that_was_removed_falls_back_to_any_machine():
    assert run(JobKind.TRACKING_RUN, None, [machine()], saved="machine:GONE") == Placement(MACHINE, "PL1", "")


def test_a_saved_machine_id_with_no_machines_left_falls_back_to_the_cloud():
    assert run(JobKind.TRACKING_RUN, None, [], saved="machine:GONE") == Placement()


def test_a_saved_value_that_is_not_understood_reads_as_the_cloud():
    assert run(JobKind.TRACKING_RUN, None, [machine()], saved="machine:") == Placement()
    assert run(JobKind.TRACKING_RUN, None, [machine()], saved="gpu") == Placement()
