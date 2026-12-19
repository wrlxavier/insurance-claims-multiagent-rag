"""Shared retry helper for LangGraph node LLM invocations.

All five LLM-backed nodes (``intake``, ``clarification``, ``compatibility``,
``consistency``, ``recommendation``) share the same retry policy: retry
transient provider faults (429, 5xx, timeouts, dropped connections -- classified
by ``infrastructure.llm_errors.is_transient_llm_error``) up to
``DEFAULT_LLM_RETRY_MAX_ATTEMPTS`` times with a
``DEFAULT_LLM_RETRY_DELAY_SECONDS`` pause between attempts, and abort
immediately on permanent errors (such as HTTP 401/402/403 or malformed requests)
so retries never waste latency or quota on failures that cannot succeed.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, cast

from langchain_core.runnables import Runnable

from application.use_cases.llm_retry_defaults import (
    DEFAULT_LLM_RETRY_DELAY_SECONDS,
    DEFAULT_LLM_RETRY_MAX_ATTEMPTS,
)
from infrastructure.llm_errors import is_transient_llm_error


def invoke_with_retry(
    chain: Runnable[Any, Any],
    messages: list[Any],
    *,
    max_attempts: int = DEFAULT_LLM_RETRY_MAX_ATTEMPTS,
    delay_seconds: float = DEFAULT_LLM_RETRY_DELAY_SECONDS,
    sleep: Callable[[float], None] | None = None,
    is_transient: Callable[[BaseException], bool] = is_transient_llm_error,
) -> dict[str, object]:
    """Invoke ``chain``, retrying only transient LLM failures before re-raising.

    Permanent errors (anything ``is_transient`` rejects, such as HTTP 401, 402,
    403, 400, or programming errors) are re-raised immediately on the first
    failed attempt without sleeping.
    """
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")

    sleep_fn = time.sleep if sleep is None else sleep
    for attempt in range(1, max_attempts + 1):
        try:
            return cast(dict[str, object], chain.invoke(messages))
        except Exception as exc:  # noqa: BLE001 - classified by is_transient below
            if not is_transient(exc) or attempt >= max_attempts:
                raise
            sleep_fn(delay_seconds)
    raise AssertionError("unreachable")  # pragma: no cover
