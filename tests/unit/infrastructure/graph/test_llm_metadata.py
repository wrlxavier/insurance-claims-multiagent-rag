"""Unit tests for ``infrastructure.graph.llm_metadata``."""

import pytest

from infrastructure.graph.llm_metadata import model_version, token_usage


class _FakeRaw:
    def __init__(
        self,
        *,
        usage_metadata: object = None,
        response_metadata: object = None,
    ) -> None:
        self.usage_metadata = usage_metadata
        self.response_metadata = response_metadata


@pytest.mark.unit
def test_token_usage_builds_model_from_usage_metadata() -> None:
    usage = token_usage(
        _FakeRaw(
            usage_metadata={
                "input_tokens": 120,
                "output_tokens": 30,
                "total_tokens": 150,
            }
        )
    )

    assert usage is not None
    assert usage.input_tokens == 120
    assert usage.output_tokens == 30
    assert usage.total_tokens == 150


@pytest.mark.unit
def test_token_usage_computes_total_when_omitted() -> None:
    usage = token_usage(
        _FakeRaw(usage_metadata={"input_tokens": 100, "output_tokens": 25})
    )

    assert usage is not None
    assert usage.total_tokens == 125


@pytest.mark.unit
def test_token_usage_returns_none_when_missing_or_non_dict() -> None:
    assert token_usage(None) is None
    assert token_usage(_FakeRaw(usage_metadata=None)) is None
    assert token_usage(_FakeRaw(usage_metadata="not-a-dict")) is None


@pytest.mark.unit
def test_model_version_reads_langchain_openai_model_name() -> None:
    raw = _FakeRaw(
        response_metadata={
            "model_name": "openai/gpt-4o-mini-2024-07-18",
            "system_fingerprint": "",
        }
    )

    assert model_version(raw) == "openai/gpt-4o-mini-2024-07-18"


@pytest.mark.unit
def test_model_version_prefers_explicit_model_version_key() -> None:
    raw = _FakeRaw(
        response_metadata={
            "model_version": "2025-05-01",
            "model_name": "fallback-name",
        }
    )

    assert model_version(raw) == "2025-05-01"


@pytest.mark.unit
def test_model_version_falls_back_to_model_and_system_fingerprint() -> None:
    assert (
        model_version(_FakeRaw(response_metadata={"model": "claude-sonnet-4-20250514"}))
        == "claude-sonnet-4-20250514"
    )
    assert (
        model_version(
            _FakeRaw(
                response_metadata={
                    "model_name": "   ",
                    "system_fingerprint": "fp_abc123",
                }
            )
        )
        == "fp_abc123"
    )


@pytest.mark.unit
def test_model_version_returns_none_when_absent_or_blank() -> None:
    assert model_version(None) is None
    assert model_version(object()) is None
    assert model_version(_FakeRaw(response_metadata=None)) is None
    assert model_version(_FakeRaw(response_metadata={})) is None
    assert (
        model_version(
            _FakeRaw(response_metadata={"model_name": "", "system_fingerprint": "  "})
        )
        is None
    )
