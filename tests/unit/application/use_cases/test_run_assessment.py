"""The RunAssessment use case -- the worker's half of the queue [M5-05]."""

from __future__ import annotations

import pytest

from application.assessment_job import AssessmentJob, JobStatus
from application.assessment_record import AssessmentRecord, AssessmentStatus
from application.errors import PermanentAssessmentError, TransientAssessmentError
from application.use_cases.run_assessment import (
    RunAssessment,
    sanitize_failure_message,
)
from tests.unit.application.fakes import (
    FakeClaimAssessmentOrchestrator,
    FixedClock,
    abstain_result,
    make_job,
    make_orchestrator_result,
    make_uow_factory,
)


class _RateLimitError(Exception):
    """Stand-in for a provider 429 -- the classifier keys off this type."""


def _build(
    *,
    job: AssessmentJob,
    orchestrator: FakeClaimAssessmentOrchestrator | None = None,
    max_attempts: int = 3,
) -> tuple[RunAssessment, dict[str, AssessmentJob], dict[str, AssessmentRecord]]:
    job_store = {job.assessment_id: job}
    record_store: dict[str, AssessmentRecord] = {}
    use_case = RunAssessment(
        clock=FixedClock(),
        orchestrator=orchestrator or FakeClaimAssessmentOrchestrator(),
        uow_factory=make_uow_factory(record_store, None, job_store),
        is_transient=lambda exc: isinstance(exc, _RateLimitError),
        max_attempts=max_attempts,
    )
    return use_case, job_store, record_store


@pytest.mark.unit
def test_happy_path_writes_the_record_and_succeeds_the_job() -> None:
    run, jobs, records = _build(job=make_job(assessment_id="a1"))

    run("a1")

    assert jobs["a1"].status is JobStatus.SUCCEEDED
    assert jobs["a1"].attempts == 1
    assert jobs["a1"].failure is None
    record = records["a1"]
    assert isinstance(record, AssessmentRecord)
    assert record.status is AssessmentStatus.AWAITING_REVIEW


@pytest.mark.unit
def test_abstain_run_still_succeeds_with_a_zero_citation_record() -> None:
    orch = FakeClaimAssessmentOrchestrator(
        start_result=abstain_result(awaiting_review=True)
    )
    run, jobs, records = _build(job=make_job(assessment_id="a1"), orchestrator=orch)

    run("a1")

    assert jobs["a1"].status is JobStatus.SUCCEEDED
    assert records["a1"].citations == ()


@pytest.mark.unit
def test_transient_failure_with_attempts_left_returns_to_pending_and_raises() -> None:
    orch = FakeClaimAssessmentOrchestrator(raise_on_start=_RateLimitError("429"))
    run, jobs, records = _build(job=make_job(assessment_id="a1"), orchestrator=orch)

    with pytest.raises(TransientAssessmentError):
        run("a1")

    job = jobs["a1"]
    assert job.status is JobStatus.PENDING
    assert job.attempts == 1
    assert job.failure is not None
    assert job.failure.kind == "transient"
    assert job.failure.error_type == "_RateLimitError"
    assert records == {}


@pytest.mark.unit
def test_transient_failure_on_the_last_attempt_dead_letters() -> None:
    orch = FakeClaimAssessmentOrchestrator(raise_on_start=_RateLimitError("429"))
    run, jobs, _ = _build(
        job=make_job(assessment_id="a1", attempts=2),
        orchestrator=orch,
        max_attempts=3,
    )

    with pytest.raises(TransientAssessmentError):
        run("a1")

    assert jobs["a1"].status is JobStatus.FAILED
    assert jobs["a1"].attempts == 3


@pytest.mark.unit
def test_real_failure_dead_letters_immediately_as_permanent() -> None:
    orch = FakeClaimAssessmentOrchestrator(raise_on_start=ValueError("bad claim"))
    run, jobs, _ = _build(job=make_job(assessment_id="a1"), orchestrator=orch)

    with pytest.raises(PermanentAssessmentError):
        run("a1")

    job = jobs["a1"]
    assert job.status is JobStatus.FAILED
    assert job.failure is not None and job.failure.kind == "permanent"
    assert "bad claim" in job.failure.message


@pytest.mark.unit
def test_a_run_that_does_not_pause_is_a_permanent_failure() -> None:
    orch = FakeClaimAssessmentOrchestrator(
        start_result=make_orchestrator_result(awaiting_review=False)
    )
    run, jobs, records = _build(job=make_job(assessment_id="a1"), orchestrator=orch)

    with pytest.raises(PermanentAssessmentError, match="did not pause"):
        run("a1")

    assert jobs["a1"].status is JobStatus.FAILED
    assert records == {}


@pytest.mark.unit
@pytest.mark.parametrize("status", [JobStatus.SUCCEEDED, JobStatus.FAILED])
def test_a_redelivered_terminal_job_is_a_no_op(status: JobStatus) -> None:
    orch = FakeClaimAssessmentOrchestrator(raise_on_start=RuntimeError("must not run"))
    run, jobs, _ = _build(
        job=make_job(assessment_id="a1", status=status, attempts=1),
        orchestrator=orch,
    )

    run("a1")  # does not raise -- the orchestrator is never called

    assert jobs["a1"].status is status
    assert orch.started == []


@pytest.mark.unit
def test_an_unknown_job_is_a_permanent_failure() -> None:
    run, _, _ = _build(job=make_job(assessment_id="a1"))

    with pytest.raises(PermanentAssessmentError, match="no assessment job"):
        run("ghost")


@pytest.mark.unit
def test_persisted_failure_strips_provider_user_id_from_http_error_payload() -> None:
    raw = (
        "Error code: 402 - "
        "{'error': {'message': 'Insufficient credits.', 'code': 402}, "
        "'user_id': 'user_2secret123'}"
    )
    orch = FakeClaimAssessmentOrchestrator(raise_on_start=RuntimeError(raw))
    run, jobs, _ = _build(job=make_job(assessment_id="a1"), orchestrator=orch)

    with pytest.raises(PermanentAssessmentError) as exc_info:
        run("a1")

    job = jobs["a1"]
    assert job.status is JobStatus.FAILED
    assert job.failure is not None
    assert job.failure.message == "Error code: 402 - Insufficient credits."
    assert "user_id" not in job.failure.message
    assert "user_2secret123" not in job.failure.message
    assert "user_2secret123" not in str(exc_info.value)


@pytest.mark.unit
def test_custom_format_error_is_applied_and_still_sanitized() -> None:
    orch = FakeClaimAssessmentOrchestrator(raise_on_start=RuntimeError("boom"))
    job = make_job(assessment_id="a1")
    job_store = {job.assessment_id: job}
    record_store: dict[str, AssessmentRecord] = {}
    run = RunAssessment(
        clock=FixedClock(),
        orchestrator=orch,
        uow_factory=make_uow_factory(record_store, None, job_store),
        is_transient=lambda _exc: False,
        max_attempts=3,
        format_error=lambda _exc: (
            "Error code: 401 - {'error': {'message': 'Invalid key'}, "
            "'user_id': 'user_leaked'}"
        ),
    )

    with pytest.raises(PermanentAssessmentError):
        run("a1")

    assert job_store["a1"].failure is not None
    assert job_store["a1"].failure.message == "Error code: 401 - Invalid key"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "Error code: 402 - "
            "{'error': {'message': 'Insufficient credits.', 'code': 402}, "
            "'user_id': 'user_abc'}",
            "Error code: 402 - Insufficient credits.",
        ),
        (
            'Error code: 403 - {"error": {"message": "Forbidden", '
            '"metadata": {"user_id": "u1"}}, "user_id": "u1"}',
            "Error code: 403 - Forbidden",
        ),
        (
            "intake failed: Error code: 401 - "
            "{'error': {'message': 'Bad key sk-or-v1-1234567890abcdef'}, "
            "'user_id': 'u1'}",
            "intake failed: Error code: 401 - Bad key [REDACTED]",
        ),
        (
            "Error code: 502 - <html><body>502 Bad Gateway</body></html>",
            "Error code: 502",
        ),
        (
            "Error code: 402 - {'code': 402, 'user_id': 'user_abc'}",
            "Error code: 402",
        ),
        (
            "truncated {'error': 'denied', 'user_id': 'user_abc'",
            "truncated {'error': 'denied'",
        ),
        (
            "auth failed with Bearer eyJhbGciOiJIUzI1NiJ9 and user_id=user_abc",
            "auth failed with Bearer [REDACTED] and user_id=[REDACTED]",
        ),
        (
            "bad claim",
            "bad claim",
        ),
    ],
)
def test_sanitize_failure_message_cases(raw: str, expected: str) -> None:
    assert sanitize_failure_message(raw) == expected
