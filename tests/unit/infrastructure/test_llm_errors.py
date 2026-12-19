"""The transient-vs-real classifier [M5-05]."""

from __future__ import annotations

import httpx2
import openai
import pytest

from infrastructure.llm_errors import is_transient_llm_error, sanitize_llm_error

_REQUEST = httpx2.Request("POST", "https://example/api")


def _api_status_error(status: int) -> openai.APIStatusError:
    response = httpx2.Response(status, request=_REQUEST)
    return openai.APIStatusError("boom", response=response, body=None)


@pytest.mark.unit
@pytest.mark.parametrize(
    "exc",
    [
        openai.APITimeoutError(request=_REQUEST),
        openai.APIConnectionError(message="refused", request=_REQUEST),
        _api_status_error(429),
        _api_status_error(503),
    ],
)
def test_transient_faults_are_recognised(exc: BaseException) -> None:
    assert is_transient_llm_error(exc) is True


@pytest.mark.unit
@pytest.mark.parametrize(
    "exc",
    [
        ValueError("schema mismatch"),
        _api_status_error(400),
        _api_status_error(401),
        _api_status_error(402),
        _api_status_error(403),
        _api_status_error(404),
        RuntimeError("bug"),
    ],
)
def test_real_errors_are_not_transient(exc: BaseException) -> None:
    assert is_transient_llm_error(exc) is False


@pytest.mark.unit
def test_a_wrapped_transient_cause_is_found_through_the_chain() -> None:
    try:
        try:
            raise _api_status_error(429)
        except openai.APIStatusError as inner:
            raise RuntimeError("node failed") from inner
    except RuntimeError as outer:
        assert is_transient_llm_error(outer) is True


@pytest.mark.unit
def test_a_cycle_in_the_cause_chain_terminates() -> None:
    first = RuntimeError("a")
    second = RuntimeError("b")
    first.__cause__ = second
    second.__cause__ = first
    assert is_transient_llm_error(first) is False


@pytest.mark.unit
def test_sanitize_llm_error_strips_openrouter_user_id_from_402_payload() -> None:
    body = {
        "error": {
            "message": "Insufficient credits. This account never purchased credits.",
            "code": 402,
        },
        "user_id": "user_2secretAccountId999",
    }
    response = httpx2.Response(402, request=_REQUEST, json=body)
    exc = openai.APIStatusError(
        f"Error code: 402 - {body}", response=response, body=body
    )

    sanitized = sanitize_llm_error(exc)

    assert sanitized == (
        "Error code: 402 - Insufficient credits. This account never purchased credits."
    )
    assert "user_id" not in sanitized
    assert "user_2secretAccountId999" not in sanitized


@pytest.mark.unit
def test_sanitize_llm_error_handles_sdk_unwrapped_body_and_redacts_keys() -> None:
    body = {
        "error": {
            "message": "Incorrect API key provided: sk-or-v1-secret1234567890.",
            "code": 401,
            "metadata": {"user_id": "user_hidden", "raw": "sensitive"},
        },
        "user_id": "user_hidden",
    }
    response = httpx2.Response(401, request=_REQUEST, json=body)
    client = openai.OpenAI(api_key="test")
    exc = client._make_status_error_from_response(response)

    sanitized = sanitize_llm_error(exc)

    assert sanitized == "Error code: 401 - Incorrect API key provided: [REDACTED]."
    assert "user_id" not in sanitized
    assert "user_hidden" not in sanitized
    assert "sk-or-v1-secret1234567890" not in sanitized


@pytest.mark.unit
def test_sanitize_llm_error_strips_raw_html_and_metadata_only_bodies() -> None:
    html_resp = httpx2.Response(502, request=_REQUEST)
    html_exc = openai.APIStatusError(
        "Error code: 502 - <html><body>Bad Gateway</body></html>",
        response=html_resp,
        body="<html><body>Bad Gateway</body></html>",
    )
    assert sanitize_llm_error(html_exc) == "Error code: 502"

    meta_body = {"code": 403, "user_id": "user_secret"}
    meta_resp = httpx2.Response(403, request=_REQUEST, json=meta_body)
    meta_exc = openai.APIStatusError(
        f"Error code: 403 - {meta_body}", response=meta_resp, body=meta_body
    )
    assert sanitize_llm_error(meta_exc) == "Error code: 403"


@pytest.mark.unit
def test_sanitize_llm_error_preserves_plain_messages_and_handles_empty() -> None:
    assert sanitize_llm_error(ValueError("bad claim")) == "bad claim"
    assert sanitize_llm_error(RuntimeError()) == "RuntimeError"
