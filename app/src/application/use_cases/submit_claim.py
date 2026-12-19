"""Use case: submit a claim for assessment [M5-02, M5-05].

Behind ``POST /v1/assessments``. It mints the identifiers, builds the domain
``Claim`` (whose construction validates the narrative and the timestamp),
persists an ``AssessmentJob`` in ``PENDING``, and hands it to the queue -- then
returns. The graph runs later, on a worker (``RunAssessment``), behind the 202.

Two identifiers, minted separately: a ``claim_id`` (the narrative) and an
``assessment_id`` (this run of it). Re-submitting the same ``claim_id`` is
intentional re-assessment history: it mints a fresh ``assessment_id`` (a second
run, a second job), so failed runs can be resubmitted and multiple runs of the
same claim stay queryable via ``GET /v1/assessments?claim_id=...``.

To protect client retries and accidental double-clicks from spawning duplicate
LLM runs, callers may supply an optional ``idempotency_key`` (``Idempotency-Key``
header on the HTTP edge). Repeating a submission with the same key and the same
normalized payload returns the existing job without inserting or enqueueing a
second run; reusing a key with a different payload raises
``IdempotencyKeyConflictError`` (HTTP 409).

[M5-05] changed the shape: M5-04's version ran ``orchestrator.start`` inline
before responding (a multi-minute call held in the request handler). Now the only
synchronous work is a single-row insert. ``submitted_at`` is stamped here, once,
and stored on the job so a retry re-runs the graph against the *same* loss-date
baseline the consistency checks compare against.

The job is committed *before* it is enqueued: a consumer polling
``GET /v1/assessments/{id}`` must always find the row. The reverse would leave a
window where the id is queued but unreadable. The residual window -- committed but
never enqueued, e.g. Redis is down between the commit and the ``enqueue`` call --
leaves the job ``PENDING`` forever; a reconciler that re-enqueues stale
``PENDING`` jobs is left to operations (noted in ``docs/ASYNC_PROCESSING.md``).
"""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass

from application.assessment_job import AssessmentJob, JobStatus
from application.errors import IdempotencyKeyConflictError
from application.ports.assessment_queue import AssessmentQueue
from application.ports.clock import Clock
from application.ports.unit_of_work import UnitOfWorkFactory
from domain.claim import Claim
from domain.susep_process import SusepProcess

MAX_IDEMPOTENCY_KEY_LENGTH = 255


def _normalize_idempotency_key(raw: str | None) -> str | None:
    """Trim and validate an optional idempotency key."""
    if raw is None:
        return None
    key = raw.strip()
    if not key:
        raise ValueError("Idempotency-Key must not be empty")
    if len(key) > MAX_IDEMPOTENCY_KEY_LENGTH:
        raise ValueError(
            f"Idempotency-Key must be at most {MAX_IDEMPOTENCY_KEY_LENGTH} characters"
        )
    return key


def _compute_request_hash(
    *,
    raw_text: str,
    policy_ref: SusepProcess | None,
    claim_id: str | None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint of the submission inputs.

    Uses the canonical ``policy_ref`` value and the caller-provided ``claim_id``
    (before server-side UUID minting) so retries of requests that omitted
    ``claim_id`` or used bare-digit SUSEP numbers produce the same digest.
    """
    payload = json.dumps(
        {
            "raw_text": raw_text,
            "policy_ref": policy_ref.value if policy_ref is not None else None,
            "claim_id": claim_id,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _verify_idempotent_match(
    existing: AssessmentJob, *, key: str, request_hash: str
) -> None:
    """Raise ``IdempotencyKeyConflictError`` when payloads diverge."""
    if existing.request_hash != request_hash:
        raise IdempotencyKeyConflictError(key)


@dataclass(frozen=True)
class SubmitClaim:
    """Accept a submitted claim, persist it as a pending job, and queue it."""

    clock: Clock
    queue: AssessmentQueue
    uow_factory: UnitOfWorkFactory
    new_id: Callable[[], str]

    def __call__(
        self,
        *,
        raw_text: str,
        policy_ref: SusepProcess | None = None,
        claim_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> AssessmentJob:
        """Store a ``PENDING`` job for the claim and enqueue it for a worker.

        When ``idempotency_key`` is provided and already stored with the same
        normalized request payload, returns the existing job without creating or
        enqueueing a duplicate run.

        Raises:
            ValueError: the narrative is empty, the clock returned a naive
                datetime, or ``idempotency_key`` is blank / too long.
            IdempotencyKeyConflictError: ``idempotency_key`` was previously used
                with a different submission payload.
        """
        normalized_key = _normalize_idempotency_key(idempotency_key)
        input_claim_id = claim_id or None
        submitted_at = self.clock.now()

        # Constructed for its validation side effects (empty narrative, naive
        # timestamp) before touching persistence or minting ids; the worker
        # rebuilds it from the persisted fields.
        Claim(
            claim_id=input_claim_id or "pending",
            raw_text=raw_text,
            submitted_at=submitted_at,
            policy_ref=policy_ref,
        )

        if normalized_key is None:
            resolved_claim_id = input_claim_id or self.new_id()
            assessment_id = self.new_id()
            job = AssessmentJob(
                assessment_id=assessment_id,
                claim_id=resolved_claim_id,
                raw_text=raw_text,
                policy_ref=policy_ref.value if policy_ref is not None else None,
                submitted_at=submitted_at,
                status=JobStatus.PENDING,
                attempts=0,
                created_at=submitted_at,
                updated_at=submitted_at,
            )
            with self.uow_factory() as uow:
                uow.jobs.add(job)
                uow.commit()
            self.queue.enqueue(assessment_id)
            return job

        request_hash = _compute_request_hash(
            raw_text=raw_text,
            policy_ref=policy_ref,
            claim_id=input_claim_id,
        )

        with self.uow_factory() as uow:
            existing = uow.jobs.get_by_idempotency_key(normalized_key)
            if existing is not None:
                _verify_idempotent_match(
                    existing, key=normalized_key, request_hash=request_hash
                )
                return existing

            resolved_claim_id = input_claim_id or self.new_id()
            assessment_id = self.new_id()
            job = AssessmentJob(
                assessment_id=assessment_id,
                claim_id=resolved_claim_id,
                raw_text=raw_text,
                policy_ref=policy_ref.value if policy_ref is not None else None,
                submitted_at=submitted_at,
                status=JobStatus.PENDING,
                attempts=0,
                created_at=submitted_at,
                updated_at=submitted_at,
                idempotency_key=normalized_key,
                request_hash=request_hash,
            )
            stored, created = uow.jobs.add_if_absent(job)
            if not created:
                _verify_idempotent_match(
                    stored, key=normalized_key, request_hash=request_hash
                )
                return stored
            uow.commit()

        self.queue.enqueue(stored.assessment_id)
        return stored
