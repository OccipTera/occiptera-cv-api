"""Resolving a start request's ``target`` to a placement (design 01 §4.1, rules 1 to 5)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from cvf_core.queue.messages import JobKind
from occiplab_api.compute.placement import CLOUD, MACHINE, Placement
from occiplab_api.compute.targets import (
    ComputeTarget,
    DeviceNotFound,
    DeviceUnavailable,
    MachineNotFound,
    NoMachines,
    TargetNotAllowed,
    parse_saved,
    resolve_placement,
    to_http,
)


def machine(machine_id="AG1", pool="PL1", revoked=False, kinds=("tracking.run", "reanchor.run", "training.run"),
            capabilities=None, online=True):
    return SimpleNamespace(connector_id=machine_id, pool_id=pool, revoked=revoked, kinds=list(kinds),
                           capabilities=capabilities or {}, online=lambda: online)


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
    from occiplab_api.api.problem import code_for

    cases = [(TargetNotAllowed(), 422, "compute.target_not_allowed"), (MachineNotFound(), 404, "compute.machine_not_found"),
             (NoMachines(), 409, "compute.no_machines"),
             (DeviceNotFound(), 404, "compute.device_not_found"),
             (DeviceUnavailable("disabled"), 409, "compute.device_disabled"),
             (DeviceUnavailable("busy"), 409, "compute.device_busy"),
             (DeviceUnavailable("too_small"), 422, "compute.device_too_small")]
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


# -- the device pin ----------------------------------------------------------------


def test_an_explicit_device_pin_places_the_run_on_that_device():
    placed = run(JobKind.TRACKING_RUN, ComputeTarget(type="machine", machine_id="AG1", device_id="GPU-0"),
                 [machine(capabilities={"gpus": [{"uuid": "GPU-0", "vramMb": 24576, "freeVramMb": 21000}]})])
    assert placed == Placement(MACHINE, "PL1", "AG1", "GPU-0")


def test_a_device_the_chosen_machine_does_not_report_is_not_found():
    with pytest.raises(DeviceNotFound):
        run(JobKind.TRACKING_RUN, ComputeTarget(type="machine", machine_id="AG1", device_id="GPU-X"),
            [machine(capabilities={"gpus": [{"uuid": "GPU-0"}]})])


def test_a_device_of_another_machine_is_not_found_even_when_both_machines_are_paired():
    # The pin is looked up in the chosen machine's own GPUs only: machine B's id with a device of machine A.
    with pytest.raises(DeviceNotFound):
        run(JobKind.TRACKING_RUN, ComputeTarget(type="machine", machine_id="AG2", device_id="GPU-A"),
            [machine("AG1", capabilities={"gpus": [{"uuid": "GPU-A"}]}),
             machine("AG2", pool="PL2", capabilities={"gpus": [{"uuid": "GPU-B"}]})])


def test_a_disabled_pinned_device_is_refused_with_its_own_reason():
    with pytest.raises(DeviceUnavailable) as refused:
        run(JobKind.TRACKING_RUN, ComputeTarget(type="machine", machine_id="AG1", device_id="GPU-0"),
            [machine(capabilities={"gpus": [{"uuid": "GPU-0", "vramMb": 24576, "freeVramMb": 21000, "disabled": True}]})])
    assert refused.value.reason == "disabled"


def test_a_too_small_pinned_device_is_refused():
    with pytest.raises(DeviceUnavailable) as refused:
        run(JobKind.TRACKING_RUN, ComputeTarget(type="machine", machine_id="AG1", device_id="GPU-0"),
            [machine(capabilities={"gpus": [{"uuid": "GPU-0", "vramMb": 4096, "freeVramMb": 21000}]})])
    assert refused.value.reason == "too_small"


def test_a_busy_pinned_device_is_refused_only_while_the_machine_is_online():
    caps = {"gpus": [{"uuid": "GPU-0", "vramMb": 24576, "freeVramMb": 4096}]}
    with pytest.raises(DeviceUnavailable) as refused:
        run(JobKind.TRACKING_RUN, ComputeTarget(type="machine", machine_id="AG1", device_id="GPU-0"),
            [machine(capabilities=caps)])
    assert refused.value.reason == "busy"
    # An offline machine's free memory is stale: the pin is accepted and the run waits.
    placed = run(JobKind.TRACKING_RUN, ComputeTarget(type="machine", machine_id="AG1", device_id="GPU-0"),
                 [machine(capabilities=caps, online=False)])
    assert placed == Placement(MACHINE, "PL1", "AG1", "GPU-0")


def test_a_device_id_without_a_machine_id_is_a_validation_error():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ComputeTarget(type="machine", device_id="GPU-0")
    with pytest.raises(ValidationError):
        ComputeTarget(type="cloud", device_id="GPU-0")


def test_a_device_id_that_does_not_match_the_pattern_is_a_validation_error():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ComputeTarget(type="machine", machine_id="AG1", device_id="GPU 0")
    with pytest.raises(ValidationError):
        ComputeTarget(type="machine", machine_id="AG1", device_id="-GPU")


def test_parse_saved_reads_the_cloud_machine_and_machine_id_forms():
    assert parse_saved(None) == (CLOUD, None, None)
    assert parse_saved("cloud") == (CLOUD, None, None)
    assert parse_saved("machine") == (MACHINE, None, None)
    assert parse_saved("machine:AG1") == (MACHINE, "AG1", None)
    assert parse_saved("machine:") == (CLOUD, None, None)
    assert parse_saved("gpu") == (CLOUD, None, None)


def test_parse_saved_reads_a_device_pin_and_keeps_colons_inside_the_device_id():
    assert parse_saved("machine:AG1:GPU-0") == (MACHINE, "AG1", "GPU-0")
    assert parse_saved("machine:AG1:GPU-0:extra") == (MACHINE, "AG1", "GPU-0:extra")


def test_a_saved_device_that_is_gone_starts_on_the_machine_with_no_device():
    placed = run(JobKind.TRACKING_RUN, None, [machine(capabilities={"gpus": [{"uuid": "GPU-0"}]})],
                 saved="machine:AG1:GPU-X")
    assert placed == Placement(MACHINE, "PL1", "AG1", "")


def test_a_saved_device_that_is_unavailable_starts_on_the_machine_with_no_device():
    placed = run(JobKind.TRACKING_RUN, None,
                 [machine(capabilities={"gpus": [{"uuid": "GPU-0", "vramMb": 24576, "freeVramMb": 21000, "disabled": True}]})],
                 saved="machine:AG1:GPU-0")
    assert placed == Placement(MACHINE, "PL1", "AG1", "")


def test_a_saved_good_device_is_used():
    placed = run(JobKind.TRACKING_RUN, None,
                 [machine(capabilities={"gpus": [{"uuid": "GPU-0", "vramMb": 24576, "freeVramMb": 21000}]})],
                 saved="machine:AG1:GPU-0")
    assert placed == Placement(MACHINE, "PL1", "AG1", "GPU-0")
