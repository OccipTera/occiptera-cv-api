"""Queue operation ids carry the attempt and the job."""

from occiplab_api.services.tracking_service import _QUEUE_OPERATION


def test_queue_reanchor_operation_ids_carry_attempt_and_job():
    match = _QUEUE_OPERATION.fullmatch("reanchor-01M7BGCQG565395R08RG1F2XVF-job-with-dashes-1001")
    assert match.group(1) == "01M7BGCQG565395R08RG1F2XVF"
    assert match.group(2) == "job-with-dashes-1001"
    assert _QUEUE_OPERATION.fullmatch("reanchor-" + "a" * 32) is None
