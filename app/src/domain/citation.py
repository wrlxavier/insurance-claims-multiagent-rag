"""The citation value object [M5-01].

The stdlib-dataclass twin of ``infrastructure.graph.state.Citation``: one
clause an assertion is traceable to. The graph produces the Pydantic
version inside a run; this is the shape the domain entities
([domain.assessment.Assessment]) and the application ports ([M5-02]) speak
in, with the mapper between the two owned by [M5-03].

``excerpt`` is a quoted span of the clause as a human reads it.
``relevance_score`` is the ranker's score for this clause against the
query, or ``None`` when the clause was injected without passing through
the cross-encoder (``retrieval_source == "exclusion_co_retrieval"``,
``docs/ARCHITECTURE.md``, M3-06 / #162).

Standard library only -- enforced by
tests/architecture/test_layer_boundaries.py.
"""

from dataclasses import dataclass
from typing import Literal

from domain.clause_classification import ClauseType
from domain.susep_process import SusepProcess

RetrievalSource = Literal["rerank", "exclusion_co_retrieval"]
_VALID_RETRIEVAL_SOURCES = ("rerank", "exclusion_co_retrieval")


@dataclass(frozen=True)
class Citation:
    """One clause an assessment's reasoning is grounded in."""

    clause_id: str
    document_id: str
    susep_process: SusepProcess
    clause_type: ClauseType
    excerpt: str
    relevance_score: float | None = None
    retrieval_source: RetrievalSource = "rerank"

    def __post_init__(self) -> None:
        """Reject empty identifiers/excerpt, negative scores, or invalid source."""
        for name in ("clause_id", "document_id", "excerpt"):
            if not getattr(self, name):
                raise ValueError(f"Citation.{name} must not be empty")
        if self.relevance_score is not None and self.relevance_score < 0.0:
            raise ValueError(
                f"Citation.relevance_score must be >= 0, got {self.relevance_score}"
            )
        if not isinstance(self.clause_type, ClauseType):
            raise ValueError(
                f"Citation.clause_type must be a ClauseType, got {self.clause_type!r}"
            )
        if self.retrieval_source not in _VALID_RETRIEVAL_SOURCES:
            raise ValueError(
                "Citation.retrieval_source must be 'rerank' or "
                f"'exclusion_co_retrieval', got {self.retrieval_source!r}"
            )
        if (
            self.retrieval_source == "exclusion_co_retrieval"
            and self.relevance_score is not None
        ):
            raise ValueError(
                "Citation with retrieval_source='exclusion_co_retrieval' must "
                f"have relevance_score=None, got {self.relevance_score}"
            )
