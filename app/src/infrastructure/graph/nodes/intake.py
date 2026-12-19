"""The intake node: free-text claim narrative -> structured entities ([M4-02]).

One LLM call on the fast model, structured output into
``infrastructure.graph.schemas.IntakeOutput``, mapped onto
``state.ExtractedEntities`` plus the ``missing_information`` channel the
clarification loop ([M4-03]) consumes. The node never invents a value it did
not read: an absent fact stays null and, when it is load-bearing, becomes a
``missing_information`` tag.

On a re-entry from the clarification loop ([M4-03]) the node keeps what it
already learned: it feeds the questions already put to the claimant into the
prompt, and merges this pass's extraction over the previous ``entities`` --
a new non-null value wins, a previous non-null value fills any gap this pass
left null. ``missing_information`` is recomputed fresh each pass (an answered
gap must drop off), which is the last-write-wins the state schema intends.

A response that fails schema validation raises ``SchemaValidationError``
([M5-08]) rather than being coerced or silently defaulted -- structured
extraction has no sane fallback value, so a malformed response is a rejection,
not a partial success.
"""

from typing import Any, cast

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.runtime import Runtime

from infrastructure.graph.context import GraphContext
from infrastructure.graph.errors import SchemaValidationError
from infrastructure.graph.llm_metadata import model_version, token_usage
from infrastructure.graph.llm_retry import invoke_with_retry
from infrastructure.graph.prompts.intake import build_intake_prompt
from infrastructure.graph.prompts.untrusted_content import wrap_untrusted
from infrastructure.graph.schemas import IntakeOutput
from infrastructure.graph.state import (
    AuditEvent,
    ClaimState,
    ExtractedEntities,
)

_NODE_INPUT_PREVIEW_CHARS = 200


def intake(state: ClaimState, runtime: Runtime[GraphContext]) -> dict[str, object]:
    """Extract structured entities from ``raw_claim_text`` and flag what is missing."""
    context = runtime.context
    raw_claim_text = state["raw_claim_text"]
    prior_entities = state.get("entities")
    asked_questions = list(state.get("clarification_questions") or [])

    structured: Runnable[Any, Any] = context.fast_model.with_structured_output(
        IntakeOutput, include_raw=True
    )
    messages = [
        SystemMessage(build_intake_prompt(asked_questions)),
        HumanMessage(wrap_untrusted("claim_narrative", raw_claim_text)),
    ]
    result = invoke_with_retry(structured, messages)
    if (parsed := cast("IntakeOutput | None", result.get("parsed"))) is None:
        raise SchemaValidationError(
            "intake: structured output did not validate against IntakeOutput "
            f"(parsing_error={result.get('parsing_error')!r})"
        )

    entities = _merge_entities(
        prior_entities,
        ExtractedEntities(
            event_type=parsed.event_type,
            event_date=parsed.event_date,
            description=parsed.description,
            estimated_amount=parsed.estimated_amount,
            vehicle_info=parsed.vehicle_info,
            susep_process=parsed.susep_process,
            product_line=parsed.product_line,
        ),
    )
    missing_information = list(dict.fromkeys(parsed.missing_information))

    raw_message = result.get("raw")
    audit_event = AuditEvent(
        node="intake",
        action="extract_entities",
        model=context.llm_settings.llm_model_fast,
        model_version=model_version(raw_message),
        token_usage=token_usage(raw_message),
        node_input=raw_claim_text[:_NODE_INPUT_PREVIEW_CHARS],
    )
    return {
        "entities": entities,
        "missing_information": missing_information,
        "audit_trail": [audit_event],
    }


def _merge_entities(
    prior: ExtractedEntities | None, fresh: ExtractedEntities
) -> ExtractedEntities:
    """Combine a re-entry's extraction with the previous pass's ``entities``.

    First pass (``prior is None``): ``fresh`` unchanged. Otherwise, per field:
    the fresh non-null value wins, and a prior non-null value fills any field
    the fresh pass left null -- an already-extracted fact is never lost when
    the loop restarts extraction from the same narrative.
    """
    if prior is None:
        return fresh
    merged = {
        name: getattr(fresh, name)
        if getattr(fresh, name) is not None
        else getattr(prior, name)
        for name in ExtractedEntities.model_fields
    }
    return ExtractedEntities(**merged)
