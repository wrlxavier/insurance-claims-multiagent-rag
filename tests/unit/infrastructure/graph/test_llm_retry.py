"""Unit tests for the shared LangGraph node LLM retry helper."""

from __future__ import annotations

import httpx2
import openai
import pytest
from langchain_core.runnables import RunnableLambda

from infrastructure.graph.llm_retry import invoke_with_retry

_REQUEST = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions")


def _api_status_error(
    status: int, message: str = "provider error"
) -> openai.APIStatusError:
    response = httpx2.Response(status, request=_REQUEST)
    return openai.APIStatusError(message, response=response, body=None)


def _wrapped_transient() -> RuntimeError:
    outer = RuntimeError("wrapped rate limit")
    outer.__cause__ = openai.RateLimitError(
        "429", response=httpx2.Response(429, request=_REQUEST), body=None
    )
    return outer


@pytest.mark.unit
def test_returns_immediately_on_first_success() -> None:
    calls = 0
    sleeps: list[float] = []

    def ok(_: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        return {"parsed": "ok"}

    result = invoke_with_retry(RunnableLambda(ok), [], sleep=sleeps.append)

    assert result == {"parsed": "ok"}
    assert calls == 1
    assert sleeps == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "exc",
    [
        openai.RateLimitError(
            "429", response=httpx2.Response(429, request=_REQUEST), body=None
        ),
        _api_status_error(503),
        openai.InternalServerError(
            "500", response=httpx2.Response(500, request=_REQUEST), body=None
        ),
        openai.APITimeoutError(request=_REQUEST),
        openai.APIConnectionError(message="refused", request=_REQUEST),
        _wrapped_transient(),
    ],
)
def test_retries_transient_llm_errors_then_succeeds(exc: Exception) -> None:
    calls = 0
    sleeps: list[float] = []

    def flaky(_: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise exc
        return {"parsed": "recovered"}

    result = invoke_with_retry(RunnableLambda(flaky), [], sleep=sleeps.append)

    assert result == {"parsed": "recovered"}
    assert calls == 2
    assert sleeps == [5.0]


@pytest.mark.unit
def test_exhausts_max_attempts_on_persistent_transient_error() -> None:
    calls = 0
    sleeps: list[float] = []

    def always_429(_: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        raise openai.RateLimitError(
            "429", response=httpx2.Response(429, request=_REQUEST), body=None
        )

    with pytest.raises(openai.RateLimitError):
        invoke_with_retry(RunnableLambda(always_429), [], sleep=sleeps.append)

    assert calls == 3
    assert sleeps == [5.0, 5.0]


@pytest.mark.unit
@pytest.mark.parametrize(
    "exc",
    [
        _api_status_error(402, "Payment Required"),
        openai.AuthenticationError(
            "401", response=httpx2.Response(401, request=_REQUEST), body=None
        ),
        openai.PermissionDeniedError(
            "403", response=httpx2.Response(403, request=_REQUEST), body=None
        ),
        _api_status_error(400),
        _api_status_error(404),
        ValueError("invalid input"),
        RuntimeError("bug"),
    ],
)
def test_aborts_immediately_without_sleeping_on_permanent_errors(
    exc: Exception,
) -> None:
    calls = 0
    sleeps: list[float] = []

    def always_permanent(_: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        raise exc

    with pytest.raises(type(exc)) as exc_info:
        invoke_with_retry(RunnableLambda(always_permanent), [], sleep=sleeps.append)

    assert exc_info.value is exc
    assert calls == 1
    assert sleeps == []


@pytest.mark.unit
def test_aborts_when_a_transient_retry_hits_a_permanent_error() -> None:
    calls = 0
    sleeps: list[float] = []
    permanent = _api_status_error(402, "Insufficient credits")

    def transient_then_permanent(_: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _api_status_error(503, "Service Unavailable")
        raise permanent

    with pytest.raises(openai.APIStatusError) as exc_info:
        invoke_with_retry(
            RunnableLambda(transient_then_permanent), [], sleep=sleeps.append
        )

    assert exc_info.value is permanent
    assert calls == 2
    assert sleeps == [5.0]


@pytest.mark.unit
def test_rejects_non_positive_max_attempts() -> None:
    with pytest.raises(ValueError, match="max_attempts"):
        invoke_with_retry(RunnableLambda(lambda _: {}), [], max_attempts=0)
