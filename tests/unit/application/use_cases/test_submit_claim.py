"""The SubmitClaim use case [M5-02, M5-05].

Since M5-05, ``SubmitClaim`` does not run the graph -- it persists an
``AssessmentJob`` in ``PENDING`` and hands the id to the queue. The run itself is
``RunAssessment``'s (see ``test_run_assessment.py``).
"""

import pytest

from application.assessment_job import AssessmentJob, JobStatus
from application.assessment_record import AssessmentRecord
from application.errors import IdempotencyKeyConflictError
from application.use_cases.submit_claim import MAX_IDEMPOTENCY_KEY_LENGTH, SubmitClaim
from domain.susep_process import SusepProcess
from tests.unit.application.fakes import (
    FIXED_NOW,
    SUSEP,
    FakeAssessmentQueue,
    FixedClock,
    InMemoryUnitOfWork,
    NaiveClock,
    SequentialIds,
    make_uow_factory,
)

_NARRATIVE = "Bati o carro em uma colisao na avenida no dia 05/01/2026."


def _build(
    *,
    clock: object | None = None,
    ids: SequentialIds | None = None,
) -> tuple[SubmitClaim, dict[str, AssessmentJob], FakeAssessmentQueue]:
    job_store: dict[str, AssessmentJob] = {}
    queue = FakeAssessmentQueue()
    record_store: dict[str, AssessmentRecord] = {}
    use_case = SubmitClaim(
        clock=clock or FixedClock(),  # type: ignore[arg-type]
        queue=queue,
        uow_factory=make_uow_factory(record_store, None, job_store),
        new_id=ids or SequentialIds("id"),
    )
    return use_case, job_store, queue


@pytest.mark.unit
def test_happy_path_persists_a_pending_job_and_enqueues_it() -> None:
    submit_claim, job_store, queue = _build()

    job = submit_claim(raw_text=_NARRATIVE)

    assert isinstance(job, AssessmentJob)
    assert job.status is JobStatus.PENDING
    assert job.attempts == 0
    assert job.raw_text == _NARRATIVE
    assert job.submitted_at == FIXED_NOW == job.created_at == job.updated_at
    assert job_store[job.assessment_id] == job
    assert queue.enqueued == [job.assessment_id]


@pytest.mark.unit
def test_mints_distinct_claim_and_assessment_ids_from_new_id() -> None:
    ids = SequentialIds("id")
    submit_claim, _, _ = _build(ids=ids)

    job = submit_claim(raw_text=_NARRATIVE)

    assert ids.issued == ["id-1", "id-2"]
    assert job.claim_id == "id-1"
    assert job.assessment_id == "id-2"


@pytest.mark.unit
def test_honours_an_explicit_claim_id() -> None:
    ids = SequentialIds("id")
    submit_claim, _, _ = _build(ids=ids)

    job = submit_claim(raw_text=_NARRATIVE, claim_id="claim-external-7")

    assert job.claim_id == "claim-external-7"
    assert job.assessment_id == "id-1"
    assert ids.issued == ["id-1"]


@pytest.mark.unit
def test_policy_ref_is_stored_on_the_job_in_canonical_form() -> None:
    submit_claim, job_store, _ = _build()

    job = submit_claim(raw_text=_NARRATIVE, policy_ref=SUSEP)

    assert job.policy_ref == SUSEP.value
    assert job_store[job.assessment_id].policy_ref == SUSEP.value


@pytest.mark.unit
def test_empty_narrative_is_rejected_and_nothing_is_persisted_or_enqueued() -> None:
    submit_claim, job_store, queue = _build()

    with pytest.raises(ValueError, match="raw_text must not be empty"):
        submit_claim(raw_text="")

    assert job_store == {}
    assert queue.enqueued == []


@pytest.mark.unit
def test_a_naive_clock_is_rejected_before_persisting() -> None:
    submit_claim, job_store, queue = _build(clock=NaiveClock())

    with pytest.raises(ValueError, match="timezone-aware"):
        submit_claim(raw_text=_NARRATIVE)

    assert job_store == {}
    assert queue.enqueued == []


@pytest.mark.unit
def test_the_job_is_committed_before_it_is_enqueued() -> None:
    """A caller polling GET must always find the row the 202 promised."""
    job_store: dict[str, AssessmentJob] = {}
    record_store: dict[str, AssessmentRecord] = {}
    seen: list[bool] = []

    class _RecordingQueue:
        def enqueue(self, assessment_id: str) -> None:
            seen.append(assessment_id in job_store)

    submit_claim = SubmitClaim(
        clock=FixedClock(),
        queue=_RecordingQueue(),
        uow_factory=make_uow_factory(record_store, None, job_store),
        new_id=SequentialIds("id"),
    )
    submit_claim(raw_text=_NARRATIVE)

    assert seen == [True]


@pytest.mark.unit
def test_resubmitting_same_claim_id_without_key_creates_new_assessment_run() -> None:
    """Duplicate claim_id without a key is intentional re-assessment history."""
    submit_claim, job_store, queue = _build()

    first = submit_claim(raw_text=_NARRATIVE, claim_id="CLAIM-2026-0007")
    second = submit_claim(raw_text=_NARRATIVE, claim_id="CLAIM-2026-0007")

    assert first.claim_id == second.claim_id == "CLAIM-2026-0007"
    assert first.assessment_id != second.assessment_id
    assert set(job_store) == {first.assessment_id, second.assessment_id}
    assert queue.enqueued == [first.assessment_id, second.assessment_id]


@pytest.mark.unit
def test_idempotency_key_replays_existing_job_without_reenqueueing() -> None:
    ids = SequentialIds("id")
    submit_claim, job_store, queue = _build(ids=ids)

    first = submit_claim(
        raw_text=_NARRATIVE,
        policy_ref=SUSEP,
        claim_id="CLAIM-2026-0007",
        idempotency_key="req-abc-123",
    )
    replay = submit_claim(
        raw_text=_NARRATIVE,
        policy_ref=SusepProcess.parse("15414610650202459"),
        claim_id="CLAIM-2026-0007",
        idempotency_key="  req-abc-123  ",  # trimmed
    )

    assert replay == first
    assert first.idempotency_key == "req-abc-123"
    assert first.request_hash is not None
    assert len(job_store) == 1
    assert queue.enqueued == [first.assessment_id]
    assert ids.issued == ["id-1"]


@pytest.mark.unit
def test_idempotency_key_replay_works_when_claim_id_is_omitted() -> None:
    ids = SequentialIds("id")
    submit_claim, job_store, queue = _build(ids=ids)

    first = submit_claim(raw_text=_NARRATIVE, idempotency_key="req-no-claim-id")
    replay = submit_claim(raw_text=_NARRATIVE, idempotency_key="req-no-claim-id")

    assert replay == first
    assert len(job_store) == 1
    assert queue.enqueued == [first.assessment_id]
    assert ids.issued == ["id-1", "id-2"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "second_kwargs",
    [
        {"raw_text": "Outro sinistro.", "policy_ref": SUSEP, "claim_id": "CLAIM-1"},
        {"raw_text": _NARRATIVE, "policy_ref": None, "claim_id": "CLAIM-1"},
        {"raw_text": _NARRATIVE, "policy_ref": SUSEP, "claim_id": "CLAIM-2"},
        {"raw_text": _NARRATIVE, "policy_ref": SUSEP, "claim_id": None},
    ],
)
def test_idempotency_key_conflict_on_mismatched_payload(
    second_kwargs: dict[str, object],
) -> None:
    submit_claim, job_store, queue = _build()
    first = submit_claim(
        raw_text=_NARRATIVE,
        policy_ref=SUSEP,
        claim_id="CLAIM-1",
        idempotency_key="req-conflict",
    )

    with pytest.raises(IdempotencyKeyConflictError) as exc_info:
        submit_claim(idempotency_key="req-conflict", **second_kwargs)  # type: ignore[arg-type]

    assert exc_info.value.idempotency_key == "req-conflict"
    assert list(job_store) == [first.assessment_id]
    assert queue.enqueued == [first.assessment_id]


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_key",
    ["", "   ", "k" * (MAX_IDEMPOTENCY_KEY_LENGTH + 1)],
)
def test_invalid_idempotency_key_is_rejected_before_persisting(bad_key: str) -> None:
    submit_claim, job_store, queue = _build()

    with pytest.raises(ValueError, match="Idempotency-Key"):
        submit_claim(raw_text=_NARRATIVE, idempotency_key=bad_key)

    assert job_store == {}
    assert queue.enqueued == []


@pytest.mark.unit
def test_distinct_idempotency_keys_for_same_claim_id_create_distinct_runs() -> None:
    submit_claim, job_store, queue = _build()

    first = submit_claim(
        raw_text=_NARRATIVE, claim_id="CLAIM-2026-0007", idempotency_key="run-1"
    )
    second = submit_claim(
        raw_text=_NARRATIVE, claim_id="CLAIM-2026-0007", idempotency_key="run-2"
    )

    assert first.assessment_id != second.assessment_id
    assert len(job_store) == 2
    assert queue.enqueued == [first.assessment_id, second.assessment_id]


@pytest.mark.unit
def test_concurrent_race_on_idempotency_key_returns_winner_without_enqueue() -> None:
    """Simulate a concurrent insert landing between lookup and add_if_absent."""
    job_store: dict[str, AssessmentJob] = {}
    record_store: dict[str, AssessmentRecord] = {}
    queue = FakeAssessmentQueue()

    first_submit = SubmitClaim(
        clock=FixedClock(),
        queue=queue,
        uow_factory=make_uow_factory(record_store, None, job_store),
        new_id=SequentialIds("winner"),
    )
    winner = first_submit(
        raw_text=_NARRATIVE, claim_id="CLAIM-RACE", idempotency_key="race-key"
    )
    assert queue.enqueued == [winner.assessment_id]

    class _RacingUoW(InMemoryUnitOfWork):
        def __enter__(self) -> InMemoryUnitOfWork:
            super().__enter__()
            real_jobs = self.jobs

            class _RacingJobs:
                def add(self, job: AssessmentJob) -> None:
                    real_jobs.add(job)

                def add_if_absent(
                    self, job: AssessmentJob
                ) -> tuple[AssessmentJob, bool]:
                    return real_jobs.add_if_absent(job)

                def update(self, job: AssessmentJob) -> None:
                    real_jobs.update(job)

                def get(self, assessment_id: str) -> AssessmentJob | None:
                    return real_jobs.get(assessment_id)

                def get_by_idempotency_key(
                    self, idempotency_key: str
                ) -> AssessmentJob | None:
                    return None  # stale pre-check before concurrent commit

            self.jobs = _RacingJobs()
            return self

    racing_submit = SubmitClaim(
        clock=FixedClock(),
        queue=queue,
        uow_factory=lambda: _RacingUoW(record_store, None, job_store),
        new_id=SequentialIds("loser"),
    )

    replayed = racing_submit(
        raw_text=_NARRATIVE, claim_id="CLAIM-RACE", idempotency_key="race-key"
    )
    assert replayed == winner
    assert queue.enqueued == [winner.assessment_id]

    with pytest.raises(IdempotencyKeyConflictError):
        racing_submit(
            raw_text="Different narrative.",
            claim_id="CLAIM-RACE",
            idempotency_key="race-key",
        )
    assert queue.enqueued == [winner.assessment_id]


@pytest.mark.unit
@pytest.mark.parametrize(
    "overrides",
    [
        {"idempotency_key": "k1", "request_hash": None},
        {"idempotency_key": None, "request_hash": "a" * 64},
        {"idempotency_key": "   ", "request_hash": "a" * 64},
        {"idempotency_key": "k1", "request_hash": "   "},
    ],
)
def test_assessment_job_rejects_unpaired_or_blank_idempotency_fields(
    overrides: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        AssessmentJob(
            assessment_id="a1",
            claim_id="c1",
            raw_text=_NARRATIVE,
            policy_ref=None,
            submitted_at=FIXED_NOW,
            status=JobStatus.PENDING,
            attempts=0,
            created_at=FIXED_NOW,
            updated_at=FIXED_NOW,
            **overrides,  # type: ignore[arg-type]
        )
