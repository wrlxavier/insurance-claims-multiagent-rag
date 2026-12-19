"""Use case: run one queued assessment on a worker [M5-05].

The background half of ``POST /v1/assessments``. A Redis worker calls this with
an ``assessment_id``; it loads the ``AssessmentJob``, runs the graph to the human
checkpoint through the orchestrator port, and -- on success -- writes the
``AssessmentRecord`` the read endpoints serve, flipping the job to ``SUCCEEDED``
in the *same* transaction.

Failure handling is the DoD's "distinguish transient from real":

- a transient provider fault (rate limit, 5xx, dropped connection -- decided by
  the injected ``is_transient`` predicate) with attempts left: the job goes back
  to ``PENDING`` and a ``TransientAssessmentError`` is raised so the queue
  reschedules it with backoff;
- the same fault with no attempts left, or any real error / contract breach: the
  job is marked ``FAILED`` with the cause preserved on ``JobFailure`` and a
  ``PermanentAssessmentError`` (or ``TransientAssessmentError`` when the budget
  simply ran out) is raised -- the queue dead-letters it.

Idempotent: a redelivered job whose row already reads ``SUCCEEDED`` / ``FAILED``
is a no-op. A job stuck at ``RUNNING`` (the worker died mid-run) is re-run -- the
LangGraph checkpoint means that resumes from the last completed node, not from
scratch.
"""

import ast
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

from application.assessment_job import AssessmentJob, JobFailure, JobStatus
from application.assessment_record import AssessmentRecord, AssessmentStatus
from application.errors import (
    AssessmentRunError,
    PermanentAssessmentError,
    TransientAssessmentError,
)
from application.ports.claim_assessment_orchestrator import ClaimAssessmentOrchestrator
from application.ports.clock import Clock
from application.ports.unit_of_work import UnitOfWorkFactory
from domain.claim import Claim
from domain.susep_process import SusepProcess

_MAX_CAUSE_CHARS = 2000

_SENSITIVE_KEY_NAMES = (
    "user_id",
    "account_id",
    "org_id",
    "organization_id",
    "api_key",
    "access_token",
    "refresh_token",
    "client_secret",
    "authorization",
    "password",
    "secret",
)
_SENSITIVE_KEY_PATTERN = "|".join(_SENSITIVE_KEY_NAMES)

_HTTP_ERROR_PAYLOAD_RE = re.compile(
    r"(Error code:\s*\d{3})\s*-\s*(\{.*\}|<[^>]+>.*)",
    re.DOTALL,
)
_DICT_SENSITIVE_PAIR_RE = re.compile(
    rf"(?i)(?:,\s*(['\"])(?:{_SENSITIVE_KEY_PATTERN})\1\s*:\s*"
    rf"(?:'[^']*'|\"[^\"]*\"|[^,}}\]\s]+)"
    rf"|(['\"])(?:{_SENSITIVE_KEY_PATTERN})\2\s*:\s*"
    rf"(?:'[^']*'|\"[^\"]*\"|[^,}}\]\s]+)(?:\s*,\s*)?)"
)
_KV_SENSITIVE_PAIR_RE = re.compile(
    rf"(?i)\b({_SENSITIVE_KEY_PATTERN})(\s*=\s*)"
    rf"(?:'[^']*'|\"[^\"]*\"|[^\s,;}}\]]+)"
)
_BEARER_TOKEN_RE = re.compile(r"(?i)\b(Bearer)\s+[A-Za-z0-9._~+/=-]+")
_API_KEY_TOKEN_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{10,}\b")


def _parse_mapping(text: str) -> Mapping[str, object] | None:
    """Parse a JSON or Python-literal dict payload safely; ``None`` otherwise."""
    candidate = text.strip()
    if not (candidate.startswith("{") and candidate.endswith("}")):
        return None
    for parser in (ast.literal_eval, json.loads):
        try:
            parsed = parser(candidate)
        except (ValueError, SyntaxError):
            continue
        if isinstance(parsed, Mapping):
            return parsed
    return None


def _extract_payload_message(payload: Mapping[str, object]) -> str | None:
    """Pull a human-readable error message out of a provider error payload dict."""
    error = payload.get("error")
    if isinstance(error, Mapping):
        for key in ("message", "detail"):
            value = error.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    elif isinstance(error, str) and error.strip():
        return error.strip()

    for key in ("message", "detail"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _replace_http_error_payload(match: re.Match[str]) -> str:
    prefix, raw_payload = match.group(1), match.group(2).strip()
    if raw_payload.startswith("<"):
        return prefix
    parsed = _parse_mapping(raw_payload)
    if parsed is None:
        return match.group(0)
    message = _extract_payload_message(parsed)
    return f"{prefix} - {message}" if message else prefix


def _redact_sensitive_text(text: str) -> str:
    """Strip sensitive dict fields and redact credentials/tokens in free text."""
    cleaned = _DICT_SENSITIVE_PAIR_RE.sub("", text)
    cleaned = re.sub(r"\{\s*,", "{", cleaned)
    cleaned = re.sub(r",\s*\}", "}", cleaned)
    cleaned = _KV_SENSITIVE_PAIR_RE.sub(r"\1\2[REDACTED]", cleaned)
    cleaned = _BEARER_TOKEN_RE.sub(r"\1 [REDACTED]", cleaned)
    cleaned = _API_KEY_TOKEN_RE.sub("[REDACTED]", cleaned)
    return cleaned.strip()


def sanitize_failure_message(raw: str) -> str:
    """Sanitize third-party HTTP error payloads before persisting ``JobFailure``.

    Replaces raw provider response bodies (such as OpenRouter/OpenAI dicts
    carrying account metadata like ``user_id`` or nested ``metadata``) with a
    concise status + message summary, and redacts sensitive fields or tokens
    that might appear in unparsed or free-form error text.
    """
    text = raw.strip()
    if not text:
        return ""
    if text.startswith("{") and text.endswith("}"):
        parsed = _parse_mapping(text)
        if parsed is not None:
            extracted = _extract_payload_message(parsed)
            if extracted:
                text = extracted
    text = _HTTP_ERROR_PAYLOAD_RE.sub(_replace_http_error_payload, text)
    return _redact_sensitive_text(text)


@dataclass(frozen=True)
class RunAssessment:
    """Process one queued assessment run to the human checkpoint, or fail it."""

    clock: Clock
    orchestrator: ClaimAssessmentOrchestrator
    uow_factory: UnitOfWorkFactory
    is_transient: Callable[[BaseException], bool]
    max_attempts: int
    format_error: Callable[[BaseException], str] | None = None

    def __call__(self, assessment_id: str) -> None:
        """Run the job ``assessment_id``; persist the record or the failure.

        Raises:
            PermanentAssessmentError: the job is unknown, the run hit a real
                error, or the orchestrator broke its contract.
            TransientAssessmentError: the run hit a transient provider fault --
                the queue reschedules (attempts left) or dead-letters it.
        """
        job = self._load(assessment_id)
        if job is None:
            raise PermanentAssessmentError(
                f"no assessment job found for id {assessment_id!r}"
            )
        if job.is_terminal:
            return

        running = self._mark_running(job)
        claim = self._rebuild_claim(running)

        try:
            result = self.orchestrator.start(assessment_id=assessment_id, claim=claim)
        except Exception as exc:  # noqa: BLE001 - re-raised as a typed run error below
            raise self._record_failure(running, exc) from exc

        if not result.awaiting_review:
            breach = _ContractBreachError(
                f"start did not pause at the human checkpoint for "
                f"assessment {assessment_id!r}"
            )
            raise self._record_failure(running, breach) from breach

        record = AssessmentRecord.from_orchestrator_result(
            result,
            assessment_id=assessment_id,
            claim_id=running.claim_id,
            created_at=running.created_at,
            status=AssessmentStatus.AWAITING_REVIEW,
        )
        succeeded = replace(
            running,
            status=JobStatus.SUCCEEDED,
            failure=None,
            updated_at=self.clock.now(),
        )
        with self.uow_factory() as uow:
            uow.assessments.add(record)
            uow.jobs.update(succeeded)
            uow.commit()

    def _load(self, assessment_id: str) -> AssessmentJob | None:
        with self.uow_factory() as uow:
            return uow.jobs.get(assessment_id)

    def _mark_running(self, job: AssessmentJob) -> AssessmentJob:
        running = replace(
            job,
            status=JobStatus.RUNNING,
            attempts=job.attempts + 1,
            failure=None,
            updated_at=self.clock.now(),
        )
        with self.uow_factory() as uow:
            uow.jobs.update(running)
            uow.commit()
        return running

    def _rebuild_claim(self, job: AssessmentJob) -> Claim:
        return Claim(
            claim_id=job.claim_id,
            raw_text=job.raw_text,
            submitted_at=job.submitted_at,
            policy_ref=(
                SusepProcess.parse(job.policy_ref)
                if job.policy_ref is not None
                else None
            ),
        )

    def _record_failure(
        self, running: AssessmentJob, exc: BaseException
    ) -> AssessmentRunError:
        """Persist the job's failure state and return the typed error to raise."""
        transient = not isinstance(exc, _ContractBreachError) and self.is_transient(exc)
        retryable = transient and running.attempts < self.max_attempts
        now = self.clock.now()
        raw_message = (
            self.format_error(exc) if self.format_error is not None else str(exc)
        )
        safe_message = (
            sanitize_failure_message(raw_message)[:_MAX_CAUSE_CHARS]
            or type(exc).__name__
        )
        failure = JobFailure(
            kind="transient" if transient else "permanent",
            error_type=type(exc).__name__,
            message=safe_message,
            failed_at=now,
        )
        failed = replace(
            running,
            status=JobStatus.PENDING if retryable else JobStatus.FAILED,
            failure=failure,
            updated_at=now,
        )
        with self.uow_factory() as uow:
            uow.jobs.update(failed)
            uow.commit()

        error: AssessmentRunError = (
            TransientAssessmentError(safe_message)
            if transient
            else PermanentAssessmentError(safe_message)
        )
        error.__cause__ = exc
        return error


class _ContractBreachError(Exception):
    """``start`` returned a non-paused result -- a permanent failure."""
