"""Unit tests for the retrieval node ([M4-04]).

A fake ``RetrievalPort`` -- no DB, no models, no compiled graph except the one
test that proves the ``Runtime[GraphContext]`` injection path. Retrieval quality
against the golden set is a separate ``eval``-marked measurement
(``scripts/eval_retrieval_node.py`` / ``tests/eval``).
"""

from collections.abc import Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from typing import Any, cast

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from domain.citation import RetrievalSource
from domain.clause_classification import ClauseType
from infrastructure.config.enums import LlmProvider
from infrastructure.config.settings import LlmSettings
from infrastructure.graph.context import (
    NO_TRACING,
    GraphContext,
    RetrievalPort,
    TracePort,
)
from infrastructure.graph.nodes.retrieval import (
    RETRIEVAL_K,
    _build_filter,
    _build_query,
    retrieval,
)
from infrastructure.graph.state import Citation, ClaimState, ExtractedEntities
from infrastructure.rag.retrieval_filter import RetrievalFilter
from infrastructure.rag.retrieved_clause import RetrievedClause


class _RecordingRetriever:
    """A ``RetrievalPort`` that records its call args and returns canned hits."""

    def __init__(self, hits: list[RetrievedClause]) -> None:
        self._hits = hits
        self.question: str | None = None
        self.k: int | None = None
        self.metadata_filter: RetrievalFilter | None = None

    def retrieve(
        self,
        question: str,
        *,
        k: int,
        metadata_filter: RetrievalFilter | None = None,
    ) -> list[RetrievedClause]:
        self.question = question
        self.k = k
        self.metadata_filter = metadata_filter
        return list(self._hits)


def _hit(
    clause_id: str,
    score: float | None,
    *,
    clause_type: ClauseType = ClauseType.COVERAGE,
    retrieval_source: RetrievalSource = "rerank",
) -> RetrievedClause:
    return RetrievedClause(
        clause_id=clause_id,
        document_id="doc-1",
        susep_process="15414.900000/2013-00",
        clause_type=clause_type,
        excerpt=f"Texto da {clause_id}.",
        score=score,
        retrieval_source=retrieval_source,
    )


def _llm_settings() -> LlmSettings:
    return LlmSettings(
        LLM_PROVIDER=LlmProvider.OPENAI,
        LLM_API_KEY="test-key",
        LLM_MODEL_FAST="fake-fast-model",
        LLM_MODEL_REASONING="fake-reasoning-model",
        EMBEDDING_MODEL="embed-model",
        RERANKER_MODEL="rerank-model",
        _env_file=None,
    )


class _RecordingTracer:
    """A ``TracePort`` that keeps each span's name, input and finished output."""

    def __init__(self) -> None:
        self.spans: list[tuple[str, dict[str, object], dict[str, object]]] = []

    @contextmanager
    def span(
        self,
        name: str,
        *,
        input: Mapping[str, object],
        metadata: Mapping[str, object] | None = None,
    ) -> Iterator[MutableMapping[str, object]]:
        output: dict[str, object] = {}
        yield output
        self.spans.append((name, dict(input), output))


def _context(
    retriever: RetrievalPort, *, tracer: TracePort = NO_TRACING
) -> GraphContext:
    unused = cast(BaseChatModel, object())
    return GraphContext(
        fast_model=unused,
        reasoning_model=unused,
        retriever=retriever,
        llm_settings=_llm_settings(),
        tracer=tracer,
    )


def _run(
    retriever: _RecordingRetriever,
    *,
    entities: ExtractedEntities | None,
    raw_claim_text: str = "bati o carro no portao ontem",
    tracer: TracePort = NO_TRACING,
) -> dict[str, object]:
    state: dict[str, object] = {"claim_id": "c1", "raw_claim_text": raw_claim_text}
    if entities is not None:
        state["entities"] = entities
    return retrieval(
        cast(ClaimState, state),
        Runtime(context=_context(cast(RetrievalPort, retriever), tracer=tracer)),
    )


# --- query building -------------------------------------------------


@pytest.mark.unit
def test_build_query_joins_entity_fields_not_the_raw_text() -> None:
    entities = ExtractedEntities(
        event_type="colisão",
        description="bateu contra uma mureta",
        vehicle_info="carro de passeio",
        estimated_amount=15000.0,
    )
    query = _build_query(entities, fallback="RAW TEXT")
    assert query == "colisão bateu contra uma mureta carro de passeio"
    assert "RAW TEXT" not in query


@pytest.mark.unit
def test_build_query_falls_back_only_when_entities_carry_no_text() -> None:
    assert _build_query(None, fallback="raw") == "raw"
    assert _build_query(ExtractedEntities(), fallback="raw") == "raw"
    assert (
        _build_query(ExtractedEntities(estimated_amount=1.0), fallback="raw") == "raw"
    )


# --- filter building -----------------------------------------------


@pytest.mark.unit
def test_a_stated_process_filters_alone_not_anded_with_the_product_line() -> None:
    # [M4-10]: the process names the product the claim was FILED AGAINST; the
    # product line classifies the EVENT the claimant described. On a
    # product/claim mismatch the two disagree by construction, and ANDing them
    # selected zero chunks -- turning a knowable `incompatible` into
    # `insufficient_information`. See `_build_filter`'s docstring.
    entities = ExtractedEntities(
        susep_process="15414.900000/2013-00", product_line="CASCO"
    )
    assert _build_filter(entities) == RetrievalFilter(
        susep_process="15414.900000/2013-00"
    )


@pytest.mark.unit
def test_the_product_line_filters_only_when_no_process_was_stated() -> None:
    assert _build_filter(ExtractedEntities(product_line="RCF-A")) == RetrievalFilter(
        product_line="RCF-A"
    )


@pytest.mark.unit
def test_a_mismatched_product_line_cannot_empty_the_search_space() -> None:
    # The regression this fix exists to prevent: an RCF-A policy with a
    # CASCO-looking narrative must still search the RCF-A document.
    filter_ = _build_filter(
        ExtractedEntities(susep_process="15414.900000/2013-00", product_line="CASCO")
    )
    assert filter_ is not None
    assert filter_.product_line is None


@pytest.mark.unit
def test_build_filter_is_none_when_nothing_is_known() -> None:
    assert _build_filter(None) is None
    assert _build_filter(ExtractedEntities(event_type="colisão")) is None


# --- the node ----------------------------------------------------


@pytest.mark.unit
def test_retrieval_passes_the_built_query_and_filter_to_the_port() -> None:
    retriever = _RecordingRetriever([_hit("doc-1:1.1", 0.9)])
    _run(
        retriever,
        entities=ExtractedEntities(
            description="colisão com mureta",
            susep_process="15414.900000/2013-00",
            product_line="CASCO",
        ),
    )
    assert retriever.question == "colisão com mureta"
    assert retriever.k == RETRIEVAL_K
    assert retriever.metadata_filter == RetrievalFilter(
        susep_process="15414.900000/2013-00"
    )


@pytest.mark.unit
def test_retrieval_hydrates_citations_from_the_port_hits() -> None:
    retriever = _RecordingRetriever(
        [
            _hit("doc-1:1.1", 0.91),
            _hit("doc-1:2.4", 0.55, clause_type=ClauseType.EXCLUSION),
        ]
    )
    out = _run(retriever, entities=ExtractedEntities(description="colisão"))

    citations = cast(list[Citation], out["citations"])
    assert [c.clause_id for c in citations] == ["doc-1:1.1", "doc-1:2.4"]
    assert citations[0].relevance_score == pytest.approx(0.91)
    assert citations[0].retrieval_source == "rerank"
    assert citations[0].excerpt == "Texto da doc-1:1.1."
    assert citations[0].document_id == "doc-1"
    assert citations[1].clause_type is ClauseType.EXCLUSION
    assert citations[1].retrieval_source == "rerank"


@pytest.mark.unit
def test_retrieval_distinguishes_co_retrieved_exclusions_from_clamped_scores() -> None:
    retriever = _RecordingRetriever(
        [
            _hit("doc-1:1.1", 0.91),
            _hit("doc-1:1.2", -0.35),
            _hit(
                "doc-1:11",
                None,
                clause_type=ClauseType.EXCLUSION,
                retrieval_source="exclusion_co_retrieval",
            ),
        ]
    )
    out = _run(retriever, entities=ExtractedEntities(description="colisão"))

    citations = cast(list[Citation], out["citations"])
    assert citations[0].relevance_score == pytest.approx(0.91)
    assert citations[0].retrieval_source == "rerank"
    # Negative CrossEncoder logit clamps to 0.0 and stays marked as reranked.
    assert citations[1].relevance_score == 0.0
    assert citations[1].retrieval_source == "rerank"
    # Co-retrieved exclusion never passed through the CrossEncoder -> None.
    assert citations[2].relevance_score is None
    assert citations[2].retrieval_source == "exclusion_co_retrieval"
    assert out["context_sufficient"] is True


@pytest.mark.unit
def test_retrieval_flags_context_sufficient_when_the_top_score_is_high() -> None:
    retriever = _RecordingRetriever([_hit("doc-1:1.1", 0.92)])
    out = _run(retriever, entities=ExtractedEntities(description="colisão"))
    assert out["context_sufficient"] is True


@pytest.mark.unit
def test_retrieval_abstains_when_nothing_is_retrieved() -> None:
    retriever = _RecordingRetriever([])
    out = _run(retriever, entities=ExtractedEntities(description="colisão"))
    assert out["context_sufficient"] is False
    assert out["citations"] == []


@pytest.mark.unit
def test_retrieval_abstains_when_the_top_score_is_below_the_floor() -> None:
    retriever = _RecordingRetriever([_hit("doc-1:1.1", 0.20)])
    out = _run(retriever, entities=ExtractedEntities(description="colisão"))
    assert out["context_sufficient"] is False


@pytest.mark.unit
def test_retrieval_records_a_model_free_audit_event() -> None:
    retriever = _RecordingRetriever([_hit("doc-1:1.1", 0.92)])
    out = _run(retriever, entities=ExtractedEntities(description="colisão"))

    trail = cast(list[Any], out["audit_trail"])
    assert len(trail) == 1
    assert trail[0].node == "retrieval"
    assert trail[0].action == "retrieve_clauses"
    assert trail[0].model is None
    assert trail[0].token_usage is None
    assert trail[0].confidence is None


@pytest.mark.unit
def test_retrieval_runs_as_a_node_in_a_compiled_state_graph() -> None:
    retriever = _RecordingRetriever([_hit("doc-1:1.1", 0.92)])
    builder: Any = StateGraph(ClaimState, context_schema=GraphContext)
    builder.add_node("retrieval", retrieval)
    builder.add_edge(START, "retrieval")
    builder.add_edge("retrieval", END)
    compiled = builder.compile()

    out = compiled.invoke(
        {
            "claim_id": "c1",
            "raw_claim_text": "bati o carro",
            "entities": ExtractedEntities(description="colisão com mureta"),
        },
        context=_context(cast(RetrievalPort, retriever)),
    )
    assert [c.clause_id for c in out["citations"]] == ["doc-1:1.1"]
    assert out["context_sufficient"] is True


# --- tracing ([M5-07]) ----------------------------------------------


@pytest.mark.unit
def test_retrieval_records_a_span_with_its_candidates_and_scores() -> None:
    """The [M5-07] DoD's retrieval span: what was retrieved, ranked and scored.

    Retrieval makes no LLM call, so the trace's callback handler sees the node
    as a black box; this span is the only place the candidate list appears.
    """
    retriever = _RecordingRetriever(
        [
            _hit("doc-1:1.1", 0.91),
            _hit(
                "doc-1:2.4",
                None,
                clause_type=ClauseType.EXCLUSION,
                retrieval_source="exclusion_co_retrieval",
            ),
        ]
    )
    tracer = _RecordingTracer()

    _run(
        retriever,
        entities=ExtractedEntities(event_type="colisão", product_line="CASCO"),
        tracer=tracer,
    )

    assert [name for name, _, _ in tracer.spans] == ["retrieval"]
    _, recorded_input, output = tracer.spans[0]
    assert recorded_input["query"] == "colisão"
    assert recorded_input["k"] == RETRIEVAL_K
    assert recorded_input["filter"] == {"susep_process": None, "product_line": "CASCO"}
    assert output["n_returned"] == 2
    assert output["candidates"] == [
        {
            "rank": 1,
            "clause_id": "doc-1:1.1",
            "document_id": "doc-1",
            "susep_process": "15414.900000/2013-00",
            "clause_type": "coverage",
            "score": 0.91,
            "retrieval_source": "rerank",
        },
        {
            "rank": 2,
            "clause_id": "doc-1:2.4",
            "document_id": "doc-1",
            "susep_process": "15414.900000/2013-00",
            "clause_type": "exclusion",
            "score": None,
            "retrieval_source": "exclusion_co_retrieval",
        },
    ]


@pytest.mark.unit
def test_the_retrieval_span_records_why_the_gate_abstained() -> None:
    """The gate's reasoning fields, which reach no other record.

    The node's audit event keeps only ``sufficient`` and the trigger name, and
    state keeps only the flag -- so without the span, the reason a run abstained
    is not recoverable after the fact.
    """
    retriever = _RecordingRetriever([_hit("doc-1:9.9", 0.01)])
    tracer = _RecordingTracer()

    _run(retriever, entities=ExtractedEntities(event_type="colisão"), tracer=tracer)

    gate = cast(dict[str, Any], tracer.spans[0][2]["gate"])
    assert gate["sufficient"] is False
    assert gate["trigger"]
    assert gate["threshold"] > 0
    assert gate["explanation"]


@pytest.mark.unit
def test_retrieval_runs_untraced_by_default() -> None:
    """``NO_TRACING`` is the default, so nothing above has to opt out of tracing."""
    retriever = _RecordingRetriever([_hit("doc-1:1.1", 0.91)])

    result = _run(retriever, entities=ExtractedEntities(event_type="colisão"))

    assert result["context_sufficient"] is True
