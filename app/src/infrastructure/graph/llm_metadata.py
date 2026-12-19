"""Extract observability metadata from raw LangChain chat model responses.

Every LLM-calling graph node requests ``with_structured_output(..., include_raw=True)``
and records an ``AuditEvent``. Reading ``usage_metadata`` and ``response_metadata``
in one place keeps ``token_usage`` and ``model_version`` consistent across nodes
without repeating the same defensive dict unpacking five times.
"""

from __future__ import annotations

from infrastructure.graph.state import TokenUsage

# Keys checked in ``AIMessage.response_metadata`` to identify the provider-side
# model version/snapshot that actually served the call:
# - ``model_version``: explicit version field if a gateway/provider supplies it;
# - ``model_name``: what ``langchain-openai`` (OpenAI and OpenRouter) populates
#   from the response's ``model`` field (e.g. ``openai/gpt-4o-mini-2024-07-18``);
# - ``model``: fallback key used by other LangChain chat integrations;
# - ``system_fingerprint``: backend configuration fingerprint when no resolved
#   model identifier is present (``langchain-openai`` defaults it to ``""``).
_MODEL_VERSION_KEYS = (
    "model_version",
    "model_name",
    "model",
    "system_fingerprint",
)


def token_usage(raw_message: object) -> TokenUsage | None:
    """Build ``TokenUsage`` from a raw AI message's ``usage_metadata``, if present."""
    usage = getattr(raw_message, "usage_metadata", None)
    if not isinstance(usage, dict):
        return None
    input_tokens = _as_int(usage.get("input_tokens"))
    output_tokens = _as_int(usage.get("output_tokens"))
    total_tokens = _as_int(usage.get("total_tokens")) or input_tokens + output_tokens
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )


def model_version(raw_message: object) -> str | None:
    """Extract the provider-reported model version from ``response_metadata``.

    Returns ``None`` when ``raw_message`` has no ``response_metadata`` mapping
    or none of the recognized version keys carries a non-empty string.
    """
    metadata = getattr(raw_message, "response_metadata", None)
    if not isinstance(metadata, dict):
        return None
    for key in _MODEL_VERSION_KEYS:
        value = metadata.get(key)
        if isinstance(value, str):
            stripped = value.strip()
            if stripped:
                return stripped
    return None


def _as_int(value: object) -> int:
    return value if isinstance(value, int) else 0
