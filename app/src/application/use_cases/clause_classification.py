"""Use case for classifying clauses and attaching provenance."""

import re
import threading
import time
import unicodedata
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor, as_completed

# tqdm is a pragmatic UI concern in an otherwise UI-agnostic use case --
# accepted per M1-08b for build_corpus.py's long-running CLI progress needs.
from tqdm import tqdm

from application.ports.clause_classifier import ClauseClassifierPort
from application.use_cases.llm_retry_defaults import (
    DEFAULT_LLM_RETRY_DELAY_SECONDS as CLASSIFICATION_RETRY_DELAY_SECONDS,
)
from application.use_cases.llm_retry_defaults import (
    DEFAULT_LLM_RETRY_MAX_ATTEMPTS as CLASSIFICATION_MAX_ATTEMPTS,
)
from domain.clause_classification import (
    ClauseProvenance,
    ClauseType,
    MissingProvenanceError,
    TypedClause,
    TypeSource,
)
from domain.clause_tree import Clause, ClauseTree


def normalize_heading(text: str) -> str:
    """Normalize heading for rule matching (lowercase, no accents, stripped)."""
    if not text:
        return ""
    text = text.lower().strip()
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("utf-8")
    return text


def build_provenance(
    document_id: str, manifest_records: list[dict[str, str]]
) -> ClauseProvenance:
    """Build provenance from manifest records using CNPJ logic."""
    for record in manifest_records:
        if record["id"] == document_id:
            return ClauseProvenance(
                document_id=document_id,
                susep_process=record.get("susep_process", ""),
                insurer=record.get("insurer", ""),
                cnpj=record.get("cnpj", ""),
                product_line=record.get("product_line", ""),
                indemnity_regime=record.get("indemnity_regime", ""),
                process_year=record.get("process_year", ""),
            )
    raise MissingProvenanceError(document_id)


class _ClassificationAbortedError(RuntimeError):
    """Sentinel raised by siblings once another worker fails fatally."""


def _never_transient(_exc: BaseException) -> bool:
    return False


def _classify_with_fallback(
    clause: Clause,
    classifier: ClauseClassifierPort,
    *,
    max_attempts: int = CLASSIFICATION_MAX_ATTEMPTS,
    retry_delay_seconds: float = CLASSIFICATION_RETRY_DELAY_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
    is_transient: Callable[[BaseException], bool] = _never_transient,
    allow_fallback: bool = False,
    stop_event: threading.Event | None = None,
) -> tuple[ClauseType, float]:
    """Call the LLM port, failing fast on permanent errors.

    Non-transient errors (as decided by ``is_transient``) are never retried and
    always propagate immediately, even when ``allow_fallback`` is True.
    Transient errors are retried up to ``max_attempts`` times, sleeping
    ``retry_delay_seconds`` between attempts. Once retries are exhausted, the
    last error propagates unless ``allow_fallback`` is True, in which case
    ``(ClauseType.OTHER, 0.0)`` is returned.
    """
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")
    full_text = "\n".join(clause.content_lines)
    attempt = 1
    while True:
        if stop_event is not None and stop_event.is_set():
            raise _ClassificationAbortedError()
        try:
            return classifier.classify(clause.title, full_text)
        except Exception as exc:
            if not is_transient(exc):
                if stop_event is not None:
                    stop_event.set()
                raise
            if attempt < max_attempts:
                if stop_event is not None and stop_event.is_set():
                    raise _ClassificationAbortedError() from exc
                if sleep is time.sleep and stop_event is not None:
                    stop_event.wait(retry_delay_seconds)
                else:
                    sleep(retry_delay_seconds)
                attempt += 1
                continue
            if allow_fallback:
                return ClauseType.OTHER, 0.0
            if stop_event is not None:
                stop_event.set()
            raise


def classify_and_enrich_clauses(
    tree: ClauseTree,
    manifest_records: list[dict[str, str]],
    rules: list[tuple[re.Pattern[str], ClauseType]],
    classifier: ClauseClassifierPort,
    max_workers: int = 1,
    *,
    sleep: Callable[[float], None] = time.sleep,
    is_transient: Callable[[BaseException], bool] = _never_transient,
    allow_fallback: bool = False,
    preclassified: Mapping[str, tuple[ClauseType, float]] | None = None,
) -> list[TypedClause]:
    """Process the clause tree to classify each clause and attach provenance.

    Args:
        tree: The ClauseTree segment output from M1-04.
        manifest_records: The parsed manifest.csv rows.
        rules: Ordered list of (compiled_regex, ClauseType) for deterministic pass.
        classifier: The LLM port for fallback classification.
        max_workers: Thread-pool size for the LLM fallback pass. The rule
            pass is always sequential (no I/O). ``1`` (the default) runs the
            LLM pass sequentially too -- callers that pass a classifier
            backed by a real network call should raise this to shorten the
            LLM pass's wall-clock time.
        sleep: Sleep function used between retry attempts in the LLM pass --
            overridable in tests to avoid real delays.
        is_transient: Predicate deciding whether an exception from
            ``classifier`` is retryable. Defaults to treating all errors as
            permanent (fail fast, no retry).
        allow_fallback: When True, transient errors that exhaust retries fall
            back to ``(ClauseType.OTHER, 0.0)`` instead of raising. Permanent
            errors always raise regardless of this flag.
        preclassified: Optional ``clause_id -> (clause_type, confidence)`` map
            of already-computed LLM classifications to reuse after the rule
            pass without invoking ``classifier``.

    Returns:
        List of TypedClause.
    """
    provenance = build_provenance(tree.document_id, manifest_records)

    # First pass: deterministic rules -- always sequential, no I/O.
    rule_matches: dict[str, ClauseType] = {}
    llm_results: dict[str, tuple[ClauseType, float]] = {}
    pending: list[Clause] = []
    for clause in tree.all_clauses:
        normalized_title = normalize_heading(clause.title)
        for pattern, mapped_type in rules:
            if pattern.search(normalized_title):
                rule_matches[clause.clause_id] = mapped_type
                break
        else:
            if preclassified is not None and clause.clause_id in preclassified:
                llm_results[clause.clause_id] = preclassified[clause.clause_id]
            else:
                pending.append(clause)

    # Second pass: LLM fallback for whatever the rules/preclassified map missed.
    if pending:
        if max_workers > 1:
            pool = ThreadPoolExecutor(max_workers=max_workers)
            stop_event = threading.Event()
            futures: list[Future[tuple[ClauseType, float]]] = []
            future_to_clause: dict[Future[tuple[ClauseType, float]], Clause] = {}
            try:
                for clause in pending:
                    future = pool.submit(
                        _classify_with_fallback,
                        clause,
                        classifier,
                        sleep=sleep,
                        is_transient=is_transient,
                        allow_fallback=allow_fallback,
                        stop_event=stop_event,
                    )
                    futures.append(future)
                    future_to_clause[future] = clause
                first_abort: _ClassificationAbortedError | None = None
                for future in tqdm(
                    as_completed(futures),
                    total=len(pending),
                    desc="Clauses (LLM)",
                    unit="clause",
                    leave=False,
                ):
                    try:
                        outcome = future.result()
                    except _ClassificationAbortedError as aborted:
                        first_abort = first_abort or aborted
                        continue
                    clause = future_to_clause[future]
                    llm_results[clause.clause_id] = outcome
                if first_abort is not None:
                    raise first_abort
            except BaseException:
                stop_event.set()
                pool.shutdown(wait=True, cancel_futures=True)
                raise
            else:
                pool.shutdown(wait=True)
        else:
            for clause in tqdm(
                pending, desc="Clauses (LLM)", unit="clause", leave=False
            ):
                llm_results[clause.clause_id] = _classify_with_fallback(
                    clause,
                    classifier,
                    sleep=sleep,
                    is_transient=is_transient,
                    allow_fallback=allow_fallback,
                )

    typed_clauses = []
    for clause in tree.all_clauses:
        if clause.clause_id in rule_matches:
            clause_type = rule_matches[clause.clause_id]
            type_source = TypeSource.RULE
            confidence = 1.0
        else:
            clause_type, confidence = llm_results[clause.clause_id]
            type_source = TypeSource.LLM

        typed_clauses.append(
            TypedClause(
                clause=clause,
                clause_type=clause_type,
                type_source=type_source,
                confidence=confidence,
                provenance=provenance,
            )
        )

    return typed_clauses
